# Unified evaluation

One command that evaluates all of the team's work on the same held-out test
images, under the same app decision rule.

```
cd Oral_C_Detector
python -m unified.run_all              # full run, about 1.5-2 h on CPU (cached, resumes)
python -m unified.run_all --quick 150  # quick end-to-end check on a subsample
python -m unified.run_all --report     # rebuild results + report from the caches
```

Outputs go to `E:\IISC\V4\unified\` (outside the repo: built from patient data):
`unified_report.html`, `results/*.csv`, `cache/`.

## What is in it

| Systems | |
|---|---|
| `v3` | shipped DINOv2-small CLS+patch → One-Class SVM, unchanged |
| `convnext_lr` | ConvNeXt-Tiny + logistic regression (Sankirthan's recipe) |
| `both` | accept only if both accept |
| `v3_hist`, `v3_reinhard` | v3 after colour normalization |
| `v3_gain` | v3 after the brightness gain from Niharika's normalization study |
| `v3_dark_limit` | v3 with the "too dark" limit re-chosen on development data |

| Conditions (all before the app's single JPEG q90 step) | |
|---|---|
| `clean` | as uploaded |
| `jpeg_q60_resave` | control for the old degrade.py JPEG step |
| `blur_r2`, `motion_9px`, `half_res` | capture problems |
| `dark_0.5`, `dark_0.25` | uniform darkening |
| `lol_dim`, `lol_auto` | low light measured from real camera pairs (LOL) |

Every system uses the same rule: quality check → accept above the 1% CV
false-acceptance score → reject at or below the 2% one → otherwise retake.
Nothing is fitted or tuned on the test set.

Optional: set `ORAL_USABILITY_LABELS` and `ORAL_USABILITY_INVENTORY` to the
384 notebook's (Sankirthan) `labels.csv` and `inventory.csv` to compare the app's decisions
with its human usability labels (matched by exact pixel hash).

## Files

`config.py` paths and settings · `images.py` model input, conditions, normalizations ·
`features.py` image sets, cached features · `systems.py` models, thresholds, decisions ·
`evaluate.py` outcome rates + group-bootstrap CIs · `usability.py` human-label comparison ·
`report.py` HTML report · `run_all.py` the command.
