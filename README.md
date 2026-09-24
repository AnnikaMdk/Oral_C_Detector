# Oral_C_Detector

Detects whether a photo is an **oral image** (inside of the mouth visible) or not, as a gatekeeper in front of an oral-cancer model. Non-oral inputs such as faces, closed mouths, skin and other body parts are rejected before they reach the downstream model.

## How it works

```
image → shorter side 256, centre crop 224 → DINOv2-small (frozen, 384 features)
      → standardise → top 256 features by mutual information
      → One-Class SVM (RBF, nu 0.4, gamma 0.01) → accept if score > −6.1331
```

The One-Class SVM is fitted on **oral photos only**. Non-oral images are used only to rank features and to set the threshold, which lets 2% of the cross-validation non-oral images through.

## Results (held-out test set)

| | |
|---|---|
| Oral photos accepted (recall) | **97.7%** (972 / 995) |
| Non-oral images accepted | **2.05%** (56 / 2,730) |
| Recall across 6 random splits | 97.2% – 98.3% |

Rejection by non-oral type: closed mouths 100%, faces (cheek, nose, forehead, chin) 99.3–100%, body skin lesions 99.6%, **face skin lesions 88.2%**, the weakest group.

Stricter thresholds, chosen on the CV non-oral images, trade recall for rejection:

| CV false acceptance | Threshold | Test recall | Test false acceptance |
|---|---|---|---|
| 2% (shipped) | −6.13 | 97.7% | 2.05% |
| 1% | −5.64 | 95.7% | 0.99% |
| 0.5% | −5.19 | 93.3% | 0.62% |
| 0.1% | −3.93 | 86.5% | 0.04% |

Full numbers are in [`results/`](results/).

**Known limitations**
- Face skin lesions are the hardest non-oral images (11.8% accepted).
- Blur costs about 8 points of recall. JPEG compression, half resolution and darkening cost about 2.
- Only the centre square is classified, so content near the edge of a wide photo is ignored.
- Never tested on unrelated images (objects, X-rays, scanner renders) or on phone photos taken for this project.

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
{"is_oral": true, "confidence": "clear", "score": -1.57, "threshold": -6.1331, "margin": 4.56, "model_input": "data:image/png;base64,..."}
```

## Repository layout

```
app/          Flask app: predictor.py (inference), app.py (server), templates/index.html
model/        oral_gatekeeper_v2.joblib (scaler, feature indices, One-Class SVM, threshold)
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

Near-duplicates across the public sets are removed with a 256-bit dHash (Hamming ≤ 10). 3,261 public files contain only 1,220 distinct images.

## Team

Annika M, Niharika, Sankirthan (NMAMIT Nitte).

*Screening aid for image quality only, not a medical diagnosis.*
