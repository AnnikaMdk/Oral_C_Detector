# Runbook — every script, where it lives, how to run it

**None of this needs Claude Code.** Everything is plain Python that runs from
your own terminal. Claude was only ever editing text files.

---

## 0. Setup, once

```bat
cd E:\IISC\Oral_C_Detector
pip install -r requirements.txt
python pipeline\run_pipeline.py --check
```

`--check` prints your Python version, every library, every dataset folder with
its image count, and which pipeline stages are already cached. **Run it first
whenever something misbehaves** — it is the fastest way to see what is missing.

Two things it verifies that bite people:

* **scikit-learn must be exactly 1.7.1.** The saved `.joblib` models were
  pickled with it and other versions may refuse to load them.
* **Dataset identity.** It checks `muhammadatef` = 1235 files and `zaidpy` =
  1700. Those two local folder names are swapped relative to their contents,
  and getting them the wrong way round silently inverts train and test.

### Where things live

| | |
|---|---|
| Code | `E:\IISC\Oral_C_Detector` (git repo) |
| Datasets | `E:\IISC\` (`SMART-OM`, `ORAL CANCER DATASET`, `Oral Cancer Images for Classification`, `mhjyrn35p4-2`, `CelebAMask-HQ`, `skinlesion`) |
| All outputs | `E:\IISC\Progress\v2_work` — **not in the repo** |
| Shipped models | `model\oral_gatekeeper_v3.joblib` + `model\app_config.json` |

Override paths with environment variables rather than editing files:

```bat
set ORAL_WORK=E:\IISC\Progress\v2_work
set ORAL_GENERATED=E:\IISC\Generated-images
set ORAL_THREADS=10
```

`ORAL_THREADS` should be your **physical** core count. Hyper-threads make
DINOv2 slower, not faster.

---

## 1. The main pipeline — `pipeline\run_pipeline.py`

Builds everything: duplicates, face crops, splits, features, model selection,
final evaluation.

```bat
python pipeline\run_pipeline.py                   :: run whatever is outstanding
python pipeline\run_pipeline.py --stage cv        :: one stage only
python pipeline\run_pipeline.py --force dedup     :: re-run a cached stage
python pipeline\run_pipeline.py --variant mouthpos
```

Stages run in order: `dedup → crops → skin → manifest → encode → features → cv → eval`

| stage | what it does | rough time |
|---|---|---|
| `dedup` | clusters near-duplicates, assigns train/test | 15–30 min *(was a few minutes; now hashes 8 orientations)* |
| `crops` | MediaPipe face crops as negatives | 10–20 min |
| `skin` | PAD-UFES lesions as negatives | seconds |
| `manifest` | roles and groups for every image | seconds |
| `encode` | one identical resize + JPEG for every image | 5–10 min |
| `features` | DINOv2-small over 9,073 images | 5–15 min CPU |
| `cv` | grouped 5-fold grid search | 20–60 min |
| `eval` | fit the selected config, score the test set once | minutes |

**Caching.** Each stage writes a signature to `v2_work\stage_signatures.json`.
Change a setting it depends on and it re-runs automatically, and everything
downstream follows. If a stage says `[skip] ... cached` and you wanted it to
run, use `--force`.

---

## 2. Reports and analysis — `analysis\`

| script | what it produces | command |
|---|---|---|
| `run_degradations.py` | DINOv2 features for every test image under every degradation | `python analysis\run_degradations.py` (~45 min, once) |
| `build_report.py` | the big failure + robustness HTML report | `python analysis\build_report.py` (2–3 min) |
| `build_comparison_report.py` | yours vs Sankirthan's ConvNeXt, and the "both must agree" combination | `python analysis\build_comparison_report.py [--recompute]` |
| `compare_convnext_lr.py` | the fair head-to-head, including leave-one-type-out | `python analysis\compare_convnext_lr.py` |
| `calibrate_app.py` | the app's thresholds and quality limits → `model\app_config.json` | `python analysis\calibrate_app.py [--accept-far 0.01] [--quality-pct 1]` |
| `model_card.py` | shared HTML section; not run directly | — |

`extract_v3.py` / `experiments_v3.py` are the v3 variant comparison:

```bat
python analysis\extract_v3.py --phase manifest aug degraded cvdeg
python analysis\experiments_v3.py cv
python analysis\experiments_v3.py test
python analysis\experiments_v3.py summary
```

Variants: **A** cls · **B** cls+aug · **C** cls+patch · **D** cls+patch+aug
(shipped) · **E** D with the new simulated-capture augmentation.

---

## 3. Low light — the new work

See `LOWLIGHT.md` for why. Commands:

```bat
:: evidence figure + measurements table
python analysis\validate_lowlight.py

:: features for the 5 realistic conditions on the test set   (~20 min)
python analysis\extract_v3.py --phase degraded

:: and on the CV images, if you want model selection to use them  (~40 min)
python analysis\extract_v3.py --phase cvdeg --cvdeg realistic

:: realistic training augmentation, then variant E
python analysis\extract_v3.py --phase aug --aug v3
python analysis\experiments_v3.py cv
python analysis\experiments_v3.py test
```

### Calibrating against your real photos

This is the step that replaces guessed severities with measured ones.

**Shooting instructions** — about ten minutes:

1. Rest the phone on something solid. It must not move between the two shots.
2. Take **two shots of the same scene without touching the phone.** Two frames
   of a static scene differ only by noise, which is what makes the fit exact.
3. Do that for ~8 scenes in **normal light** → `shots\bright\`
4. Do it again for ~8 scenes in **the dim conditions you care about** (one
   lamp, evening, no torch) → `shots\dim\`
5. Keep each pair adjacent in filename order. Shoot through the app's camera
   if you can, and **do not** edit, crop or re-save them — EXIF carries the
   ISO and shutter speed the fit reads.

Intraoral shots are ideal; ordinary dim-room photos still work for the sensor
fit.

```bat
python analysis\calibrate_lowlight.py --bright shots\bright --dim shots\dim --pairs
python analysis\calibrate_lowlight.py --bright shots\bright --dim shots\dim --pairs --write
```

`--write` puts the fitted constants into `lowlight.py`. **Re-extract the
degraded features afterwards** — the conditions have changed.

---

## 4. The apps

```bat
:: desktop web app
python app\app.py                      :: then http://127.0.0.1:5000
set HOST=0.0.0.0 && python app\app.py  :: reachable from a phone on the same Wi-Fi

:: Android
python mobile\tools\export_onnx.py         :: fp32 + int8, checked on the test set
python mobile\tools\make_parity_cases.py   :: reference cases for the Kotlin test
cd mobile\android && gradlew assembleDebug
```

---

## 5. Supporting experiments — `pipeline\`

| script | what it answers |
|---|---|
| `experiments.py` | which backbone? `python pipeline\experiments.py all` (or `augment` / `features` / `cv` / `test`) |
| `heads_experiment.py` | trained one-class heads vs the SVM — gives you real training curves, epochs, dropout |
| `repeat_splits.py` | how much do the numbers move with the random split? seed 42 must reproduce the reported numbers |
| `robustness_check.py` | degradation check on the experiments winner |
| `report.py` | the V2 pipeline HTML report |
| `presentation_figures.py` | charts for the deck; reads saved results, trains nothing |

---

## 6. Troubleshooting

### It won't load the model

> `InconsistentVersionWarning` / `AttributeError` unpickling a `.joblib`

Wrong scikit-learn. `pip install scikit-learn==1.7.1`.

> `FileNotFoundError: ...oral_gatekeeper_v2.joblib`

`analysis\common.py` has `BUNDLE` pointing at **v2**. The app reads
`model\app_config.json` and uses **v3**. If an analysis script seems to report
the wrong model, that is why — check which one it loaded.

### A stage won't run, or runs when it shouldn't

Delete the relevant line from `v2_work\stage_signatures.json`, or use
`--force <stage>`. To start a stage completely fresh, delete its output file
(`positives.csv`, `negatives.csv`, `manifest.csv`, `features.npy`,
`cv_results.csv`, `train_val_test.csv`).

> `manifest (9073) and features (8891) disagree`

`python pipeline\run_pipeline.py --force features`

### MediaPipe

> `MediaPipe unavailable` / no `mp.solutions`

`pip install --upgrade mediapipe`. Current versions dropped the old API; the
pipeline uses the Tasks API and downloads a 3.8 MB model on first use.
`--check` verifies this before you commit to a long run.

> `probe: no faces detected`

`CONFIG["FACE_DIR"]` is wrong or empty.

### Everything is crawling

Windows 11 puts background processes in efficiency mode, and that made DINOv2
run about **8x slower** (3 images/s instead of 27). `common.no_power_throttling()`
opts out, but only for scripts that call it. If extraction is crawling, keep
the terminal window in the foreground and check `ORAL_THREADS` matches your
physical core count.

### Out of disk

`v2_work` holds ~9,000 encoded JPEGs and 40-odd `.npy` feature files. The
source zips in `E:\IISC` are another ~8 GB and can be deleted once extracted.
Safe to delete and regenerate: `v2_work\encoded\`, `v2_work\experiments\v3\deg_*.npy`.

### Low-light specific

> `ModuleNotFoundError: scipy`

`pip install scipy`. It normally arrives with scikit-learn.

> Output looks softer than the examples

OpenCV is missing, so a plain blur replaces the edge-preserving filter.
`pip install opencv-python`.

> `--pairs needs an even number of files`

Each scene needs exactly two shots, kept adjacent in filename order.

> Calibration reports a deficit of only 1–2 stops when the room was much darker

No EXIF — it fell back to inferring from noise, which understates the deficit
because the ISP denoises dim frames harder. Shoot unedited files, or pass
`--ev` yourself.

### Dedup is much slower than it used to be

Expected: it now hashes all 8 flips and rotations. Turn it off with
`CONFIG["DUP_DIHEDRAL"] = False` in `run_pipeline.py`, accepting that mirrored
copies of test images can then train.

### The crops stage warns about grouping by file

`identity_CelebA.txt` or the CelebA-HQ mapping is missing. Check
`E:\IISC\celeba_identity\identity_CelebA.txt` exists and
`CONFIG["CELEBA_HQ_MAPPING"]` points at `celebamask.zip`. The stage still runs;
it just cannot claim the split holds people apart.

---

## 7. Order to run things in, from scratch

```bat
python pipeline\run_pipeline.py --check
python pipeline\run_pipeline.py
python analysis\run_degradations.py
python analysis\extract_v3.py
python analysis\experiments_v3.py cv
python analysis\experiments_v3.py test
python analysis\calibrate_app.py
python analysis\build_report.py
```

Roughly 3–4 hours end to end on CPU, most of it `cv` and feature extraction.
Everything caches, so you can stop and resume.

---

## 8. Keep your work

```bat
git add -A
git commit -m "realistic low-light simulation; identity and flip-aware splits"
git push
```

`v2_work` is gitignored and not backed up. The irreplaceable things are the
repo, `model\*.joblib`, `model\app_config.json`, and any real photographs you
shoot for calibration.
