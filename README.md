# Oral_C_Detector

Detects whether a photo is an **oral image** (inside of the mouth visible) or not, as a gatekeeper in front of an oral-cancer model. Non-oral inputs such as faces, closed mouths, skin and other body parts are rejected before they reach the downstream model.

## How it works

```
image → shorter side 256, centre crop 224
      → photo-quality check (brightness, noise, sharpness) ── fails → RETAKE
      → DINOv2-small (frozen): CLS token + mean patch token (768 features)
      → standardise → top 128 features by mutual information
      → One-Class SVM (RBF, nu 0.4, gamma 0.001)
      → score > accept threshold → ORAL
        between thresholds       → RETAKE (unsure)
        otherwise                → NOT ORAL
```

The One-Class SVM is fitted on **oral photos only**, plus two lighting-augmented copies of each (random brightness, colour casts, uneven light, noise). Non-oral images are used only to rank features and to set the thresholds: *accept* lets through 1% of the cross-validation non-oral images and *reject* 2%. The quality limits are the 1st/99th percentiles of the training oral photos. All settings live in `model/app_config.json`.

## Results (held-out test set)

Shipped model (v3) against the first model (v2), same 995 oral and 2,730 non-oral test images:

| | v2 | **v3 (shipped)** |
|---|---|---|
| Recall, clean | 97.7% | **98.5%** |
| False acceptance, clean | 2.05% | **1.94%** |
| Recall in low light (30% brightness + noise) | 37.9% | **84.8%** |
| Recall, night (warm, dim, noisy) | 78.7% | **96.7%** |
| Recall, heavy blur (radius 3) | 79.2% | **96.4%** |

With the full app rule (quality check + two thresholds), on clean test images: **95.6%** of oral photos accepted, 2.9% asked to retake, 1.5% rejected; **0.95%** of non-oral images accepted. Under every one of 18 degradations the app accepts at most 1.87% of non-oral images.

v3 was chosen by grouped 5-fold cross-validation on training data, including degraded copies of the validation images, before the test set was scored. See `analysis/experiments_v3.py`. The v2 model and its config (`model/*_v2.*`) are kept for comparison.

Stricter single thresholds for v2, chosen on the CV non-oral images:

| CV false acceptance | Test recall | Test false acceptance |
|---|---|---|
| 2% | 97.7% | 2.05% |
| 1% | 95.7% | 0.99% |
| 0.5% | 93.3% | 0.62% |
| 0.1% | 86.5% | 0.04% |

**Known limitations**
- Face-skin lesions, mostly nose and ear close-ups, are the hardest non-oral images: a nostril or ear canal looks like a mouth opening.
- False rejections are mostly web photos where the face frames the mouth, very small images, or advanced tumours unlike the training photos.
- The quality check is strict: dark photos are sent back for a retake even though v3 now handles many of them.
- Only the centre square is classified, so content near the edge of a wide photo is ignored.
- Never tested on unrelated images (objects, X-rays, scanner renders) or on real phone photos taken for this project.

## Run the web app

```bash
pip install -r requirements.txt
python app/app.py
```

Open http://127.0.0.1:5000. You can upload an image, drag it in, paste it, or use **Take photo**. The first run downloads DINOv2-small (~90 MB) from Hugging Face.

To test from a phone on the same Wi-Fi:

```bash
# Windows:  set HOST=0.0.0.0 && python app/app.py
HOST=0.0.0.0 python app/app.py
```

Then open `http://<laptop-ip>:5000` on the phone. Browsers allow the in-page webcam only on `localhost` or HTTPS. Over plain HTTP, **Take photo** opens the phone's own camera app instead.

`POST /predict` with a form field `image` returns JSON:

```json
{"decision": "oral", "is_oral": true, "reason": "", "quality_issues": [], "score": 12.4,
 "accept_threshold": -160.61, "reject_threshold": -204.0, "model_input": "data:image/png;base64,..."}
```

## Android app (offline)

`mobile/android` is a native Android app that runs the whole model on the phone. Nothing is uploaded, and no permissions are needed: the camera app and the photo picker hand the image over. It has the same three outcomes as the web app, plus "Share to" and "Open with" support from gallery apps.

- **Model:** `oral_model.onnx` (90 MB, fp32) contains everything after the 224×224 input: normalisation, DINOv2-small, CLS + patch pooling, the scaler, feature selection and the One-Class SVM. An int8 version was 4× smaller but agreed with Python on only 99.3% of test decisions, so fp32 ships.
- **Kotlin:** preprocessing is a port of Pillow's bicubic resize, plus the quality check and the decision rule (`app/src/main/java/.../core`).
- **Parity:** on this PC, the Kotlin code gives the same decision as Python on 292/292 test images (`ParityTest`); the ONNX model agrees on 3,725/3,725. On an Android 16 emulator, scores match Python to 2 decimals. Inference takes about 0.4 s per photo on the emulator.

```bash
python mobile/tools/export_onnx.py            # rebuild the model + config from model/app_config.json
cd mobile/android
./gradlew :app:testDebugUnitTest              # Kotlin vs Python parity (needs the dataset cases)
./gradlew :app:assembleDebug                  # → app/build/outputs/apk/debug/app-debug.apk
```

The APK is about 150 MB, so publish it as a GitHub Release rather than committing it.

## Repository layout

```
app/          Flask app: predictor.py (inference), quality.py (photo check), app.py, templates/index.html
analysis/     failure report, degradations, app calibration, v3 experiments
model/        oral_gatekeeper_v3.joblib + app_config.json (shipped); v2 kept for comparison
mobile/       Android app (android/), ONNX export and parity tools (tools/)
pipeline/     training and evaluation scripts
results/      metrics from the final run
```

## Reproducing training

The datasets are **not** included. SMART-OM contains patient photos, and every source has its own licence. Download them yourself and set the paths at the top of `pipeline/run_pipeline.py` (`ROOT` and `CONFIG`):

| Dataset | Role |
|---|---|
| SMART-OM | Oral (clinical), split by patient |
| Kaggle "Oral Cancer Images for Classification" (muhammadatef) | Oral (web style) |
| Kaggle "Oral Cancer Dataset" (zaidpy) | Oral, main test source |
| Mendeley mhjyrn35p4 | Oral lesions |
| CelebAMask-HQ | Non-oral face crops (MediaPipe) |
| PAD-UFES-20 | Non-oral skin lesions |

```bash
cd pipeline
python run_pipeline.py --check    # verify environment and paths
python run_pipeline.py            # audit → dedup → crops → manifest → encode → features → cv → eval
python experiments.py all         # backbone × detector comparison
python robustness_check.py        # blur / JPEG / resolution / darkness
python repeat_splits.py           # stability across random splits
python report.py                  # HTML report
```

### Failure and robustness report

```bash
cd analysis
python run_degradations.py   # once: features for 18 degraded copies of the test set (~50 min on CPU)
python build_report.py       # failure deep dive + degradations + generated images → v2_work/failure_report/
```

Degradations cover capture (JPEG, blur r1–r3, motion blur, half resolution), exposure (dark 50% and 25%, low light with noise, over-exposure), uneven light (side gradient, spotlight, hard shadow) and light colour (2700 K bulb, 4000 K fluorescent, 6500 K LED, daylight control, dim night). Generated test images go in `Generated-images/` with a `labels.csv` (`file,label,note`); new files are added to it automatically. The report embeds dataset images, so it stays out of the repository.

Near-duplicates across the public sets are removed with a 256-bit dHash (Hamming ≤ 10). 3,261 public files contain only 1,220 distinct images.

### Combined degradation grid for review

The next review should stress the full app rule on a blur × darkness grid, not a single degradation at a time. The new helper is:

```bash
cd analysis
python combined_degradation_grid.py
```

This evaluates a grid of blur radii and brightness factors over oral and non-oral images and saves:

- `results/combined_degradation_grid.csv`
- `results/combined_degradation_grid/combined_degradation_heatmap.png`

The full app-level rule is:

- quality fails -> RETAKE
- else if `score > accept_threshold` -> ORAL
- else if `score > reject_threshold` -> RETAKE
- otherwise -> NOT ORAL

The quality metrics used before the score are:

- brightness: `B = p95(L)` where `L` is luminance in [0, 1]
- noise: `N = sigma / max(mean(I_L), eps)` where `sigma` is the Immerkaer estimate
- sharpness: `S = laplacian_var / mean(I_L)^2 * 1e3`

This is the same rule that the app uses before the One-Class SVM score is applied. I kept the test set out of threshold calibration, and the 0.485 value is not a test-set fit: it is the 1st-percentile quality cutoff on the training oral photos only.

## Team

Annika M, Niharika, Sankirthan (NMAMIT Nitte).

*Screening aid for image quality only, not a medical diagnosis.*
