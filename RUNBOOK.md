# Runbook — one pipeline, every script, how to run it

**None of this needs Claude Code.** Everything is plain Python that runs from
your own terminal.

---

## 0. Setup, once

```bat
cd E:\IISC\Oral_C_Detector
pip install -r requirements.txt
python -m gatekeeper check
```

`check` prints your Python and library versions, checks MediaPipe, counts every
dataset folder and lists which stages are cached. **Run it first whenever
something misbehaves.**

Two things it verifies that bite people:

* **scikit-learn must be exactly 1.7.1.** The saved `.joblib` models were
  pickled with it and other versions may refuse to load them.
* **Dataset identity.** `muhammadatef` must be 1235 files and `zaidpy` 1700.
  The two local folder names are swapped relative to their contents, and getting
  them the wrong way round silently inverts train and test.

### Where things live

| | |
|---|---|
| Code | `E:\IISC\Oral_C_Detector` (git repo) |
| Datasets | `E:\IISC\` (`SMART-OM`, `ORAL CANCER DATASET`, `Oral Cancer Images for Classification`, `mhjyrn35p4-2`, `CelebAMask-HQ`, `skinlesion`) |
| Splits, encoded images | `E:\IISC\Progress\v2_work` — **not in the repo** |
| Feature cache (768-number features, every set × condition) | `E:\IISC\V4\unified\cache` |
| Pipeline results (per head) | `E:\IISC\Progress\v2_work\gatekeeper\<head>\` |
| Shipped model | `model\oral_gatekeeper_v3.joblib` + `model\app_config.json` |
| Android assets | `mobile\android\app\src\main\assets\` (`oral_model.onnx`, `oral_config.json`) |

Override paths with environment variables rather than editing files:

```bat
set ORAL_ROOT=E:\IISC
set ORAL_WORK=E:\IISC\Progress\v2_work
set ORAL_THREADS=10
```

`ORAL_THREADS` should be your **physical** core count. Hyper-threads make
DINOv2 slower, not faster.

---

## 1. The pipeline — `python -m gatekeeper`

```bat
python -m gatekeeper run                                  :: everything outstanding, shipped SVM head
python -m gatekeeper run --stage calibrate                :: one stage only
python -m gatekeeper run --head mahalanobis               :: trial of another head (app untouched)
python -m gatekeeper run --head mahalanobis --ship        :: make it the shipped head
python -m gatekeeper run --search-dark                    :: also re-choose the "too dark" limit
python -m gatekeeper run --select                         :: include the slow CV head comparison
python -m gatekeeper export                               :: ONNX + parity check for Android
python -m gatekeeper report                               :: team comparison report (v4 unified evaluation)
```

```
data ──► features ──► select ──► fit ──► calibrate ──► evaluate ──► export
```

| Stage | What it does | Output | Time |
|---|---|---|---|
| `data` | dedup → face crops → skin → manifest → encode. Runs `pipeline\run_pipeline.py`'s own stages | `v2_work\manifest.csv`, `encoded\` | cached; hours if rebuilt |
| `features` | For every image set × test condition (clean, JPEG q60, blur, motion, half-res, dark 50 / 25%, LOL dim, LOL auto-exposed): make the model input, measure quality, extract DINOv2 CLS + mean patch (768). Only missing caches are computed. First checks that clean inputs match the encoded images pixel for pixel | `V4\unified\cache\` | cached; ~1.5 h from empty |
| `select` | Grouped 5-fold CV × 5 fold seeds and the never-seen-type test. **Only with `--select` or `--stage select`** | `v2_work\experiments\heads_cv_768.csv`, `loto_768.csv` | ~30 min |
| `fit` | SVM: uses the shipped `oral_gatekeeper_v3.joblib`. Other heads, or `--force fit`: MI feature ranking, fit on training orals + 2 augmented copies | `model\oral_gatekeeper_<head>.joblib` | seconds to minutes |
| `calibrate` | Accept / reject at 1% / 2% false acceptance on CV non-oral; quality limits = 1st / 99th percentile of training orals; with `--search-dark`, the "too dark" limit chosen on development data | `model\app_config.json` (or `app_config_<head>.json`, see below) | seconds |
| `evaluate` | Test set once: every condition, per non-oral type, bootstrap intervals, ConvNeXt + LR and "both must agree" for comparison | `v2_work\gatekeeper\<head>\` | ~10 min |
| `export` | Pixels-to-score ONNX graph, fp32 + int8, **always with the parity check** on all 3,725 test images | `mobile\...\assets\` | ~10 min |

### Which head is shipped

Only the shipped head touches the app. `run --head mahalanobis` on its own is a
**trial**: it writes `model\app_config_mahalanobis.json` and its results, and
skips the export. The web app, `app_config.json` and the Android assets stay as
they are. Add `--ship` to switch the app over.

### The split is never rebuilt on its own

The shipped model, thresholds and every reported number come from the split of
14 September 2026 (face crops grouped by file). The pipeline's settings changed
in October (crops grouped by person, flip-aware duplicate matching), but **the
data stage keeps an existing split** and prints `[kept]` instead of rebuilding.

Rebuilding changes which photos are test photos, so every cached feature,
threshold and result has to be redone. Only do it deliberately:

```bat
python -m gatekeeper run --force data      :: then delete V4\unified\cache and re-run everything
```

The per-person split was built once on 3 November and kept beside the live files
as `v2_work\*.identity_split_2026-11-03`.

---

## 2. Heads

Every head has the same four methods (`fit`, `score`, `size_bytes`,
`to_torch`), so calibration, evaluation, the web app and the Android export
don't care which one is used.

| Head | | Size |
|---|---|---|
| `svm` (shipped) | One-Class SVM, RBF, nu 0.4, gamma 0.001, 128 features | ~1.6 MB |
| `mahalanobis` | Ledoit-Wolf mean + covariance, 64 features. One matrix multiply in ONNX | ~16 KB |
| `nystrom` | Nyström kernel approximation + linear one-class SVM | ~0.5 MB |
| `knn` | k-nearest neighbours | ~3 MB |

Measured on the shipped setup (test set, app rule): Mahalanobis accepts 89.3% of
clean oral photos against the SVM's 95.6%, and 0.77% (21) of non-oral against
0.95% (26). See `E:\IISC\Progress\V6_Single_Pipeline_Plan.md`.

---

## 3. Checks

```bat
python tests\test_shipped_parity.py
```

| Test | Expects |
|---|---|
| shipped thresholds | accept −160.61, reject −204.00 |
| shipped test, clean | 95.6% oral accepted, 26 / 2,730 (0.95%) non-oral accepted |
| shipped test, LOL auto-exposed | 69.7% oral accepted |
| app bundle | the bundle `app_config.json` names gives the v3 decision on every test image |
| app loads bundles | the web app, started from `app\`, can unpickle every `model\oral_gatekeeper_*.joblib` |
| Mahalanobis 64 | 89.3% oral, 21 non-oral |

`gatekeeper export` adds the Android check: ONNX vs Python decision on all
3,725 test images, recorded in `oral_config.json` under `parity`.

---

## 4. The apps

```bat
:: desktop web app
python app\app.py                      :: then http://127.0.0.1:5000
set HOST=0.0.0.0 && python app\app.py  :: reachable from a phone on the same Wi-Fi

:: Android
python -m gatekeeper export                :: fp32 + int8, checked on the test set
python mobile\tools\make_parity_cases.py   :: reference cases for the Kotlin test
cd mobile\android && gradlew :app:testDebugUnitTest && gradlew :app:assembleDebug
```

Browsers allow the in-page webcam only on `localhost` or HTTPS. Over plain HTTP,
**Take photo** opens the phone's own camera app instead.

---

## 5. Low light

See `LOWLIGHT.md` for why. The LOL-measured conditions (`lol_dim`, `lol_auto`)
are built into the `features` stage. The physics-based simulator and its
calibration stay as separate tools:

```bat
python analysis\validate_lowlight.py      :: evidence figure + measurements table
python analysis\lol_sim.py learn          :: re-measure profiles from LOL (only if LOL changes)
```

### Calibrating against your real photos

This is the step that replaces guessed severities with measured ones.

**Shooting instructions**, about ten minutes:

1. Rest the phone on something solid. It must not move between the two shots.
2. Take **two shots of the same scene without touching the phone.** Two frames
   of a static scene differ only by noise, which is what makes the fit exact.
3. Do that for ~8 scenes in **normal light** → `shots\bright\`
4. Do it again for ~8 scenes in **the dim conditions you care about** (one
   lamp, evening, no torch) → `shots\dim\`
5. Keep each pair adjacent in filename order. Shoot through the app's camera
   if you can, and **do not** edit, crop or re-save them. EXIF carries the
   ISO and shutter speed the fit reads.

```bat
python analysis\calibrate_lowlight.py --bright shots\bright --dim shots\dim --pairs
python analysis\calibrate_lowlight.py --bright shots\bright --dim shots\dim --pairs --write
```

`--write` puts the fitted constants into `lowlight.py`.

---

## 6. Older scripts

`gatekeeper` replaces the day-to-day use of these. They still run, and are the
reference for the numbers in earlier reports.

| Script | What it was for | Now |
|---|---|---|
| `pipeline\run_pipeline.py` | v2 data + model | its data stages are the `data` stage |
| `analysis\extract_v3.py`, `experiments_v3.py` | v3 variant comparison | produced the shipped bundle and the augmented copies `fit` reads |
| `analysis\calibrate_app.py` | app cut-offs | `calibrate` |
| `unified\run_all.py` | v4 unified evaluation | `features` + `evaluate`; `report` runs it with `--report` |
| `analysis\colournorm_experiment.py` | colour normalisation | superseded by the unified evaluation |
| `analysis\run_degradations.py`, `build_report.py` | v3 failure report | superseded by `evaluate` conditions |
| `analysis\compare_convnext_lr.py`, `build_comparison_report.py` | ConvNeXt comparison | inside `evaluate` |
| `mobile\tools\export_onnx.py` | Android export (SVM only) | `gatekeeper export` (any head) |
| `pipeline\experiments.py`, `heads_experiment.py`, `repeat_splits.py` | backbone choice, trained heads, split stability | kept for reference |

The v5 head comparison (`E:\IISC\Progress\experiments.py`) used the older
384-number features; `--select` repeats it on the shipped 768.

---

## 7. Troubleshooting

### It won't load the model

> `InconsistentVersionWarning` / `AttributeError` unpickling a `.joblib`

Wrong scikit-learn. `pip install scikit-learn==1.7.1`.

> `ModuleNotFoundError: No module named 'gatekeeper'`

A non-SVM bundle stores a `gatekeeper` head object. `app\predictor.py` adds the
repo to the path itself; for your own scripts, run them from
`E:\IISC\Oral_C_Detector` or add it to `PYTHONPATH`.

### The data stage says `[kept]`

Expected: see "The split is never rebuilt on its own" above.

### `features` stops with "max pixel difference" not 0

The image path no longer reproduces the encoded pipeline inputs: something
changed in resizing, cropping or JPEG settings. Fix that before extracting, or
every feature will be subtly different from the shipped model's.

### `evaluate` says `app_config_<head>.json not found`

Run the calibrate stage for that head first:
`python -m gatekeeper run --head <head> --stage calibrate`.

### MediaPipe

> `mediapipe: MISSING` / `probe: no faces detected`

`pip install --upgrade mediapipe`. Only the face-crop stages need it.
`no faces detected` means `FACE_DIR` is wrong or empty.

### Everything is crawling

Windows 11 puts background processes in efficiency mode, which made DINOv2 run
about **8x slower** (3 images/s instead of 27). Keep the terminal window in the
foreground and check `ORAL_THREADS` matches your physical core count.

### Out of disk

`v2_work` holds ~9,000 encoded JPEGs and many `.npy` feature files; the source
zips in `E:\IISC` are another ~8 GB and can be deleted once extracted. Safe to
delete and regenerate: `v2_work\experiments\v3\deg_*.npy`. **Not** safe:
`v2_work\encoded\` and `V4\unified\cache\`, which the shipped numbers are
checked against.

### Low-light specific

> `ModuleNotFoundError: scipy` — `pip install scipy`.

> Output looks softer than the examples — OpenCV is missing. `pip install opencv-python`.

> `--pairs needs an even number of files` — each scene needs exactly two shots, adjacent in filename order.

> Calibration reports a deficit of only 1–2 stops when the room was much darker — no EXIF.
> Shoot unedited files, or pass `--ev` yourself.

---

## 8. Keep your work

```bat
git add -A
git commit -m "describe what changed"
git push
```

`v2_work` and `V4` are gitignored and not backed up. The irreplaceable things are
the repo, `model\*.joblib`, `model\app_config.json`, `v2_work\manifest.csv`
(it defines the split) and any real photographs you shoot for calibration.
