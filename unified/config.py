"""
Everything the unified run depends on, in one place.

Data and outputs live outside the repository (they contain patient images).
Override any path with an environment variable of the same name.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

WORK = os.environ.get("ORAL_WORK", r"E:\IISC\Progress\v2_work")          # manifest.csv, encoded/
V4 = os.environ.get("ORAL_V4", r"E:\IISC\V4")
OUT = os.environ.get("ORAL_UNIFIED_OUT", os.path.join(V4, "unified"))      # caches, results, report
GENERATED_DIR = os.environ.get("ORAL_GENERATED", r"E:\IISC\Generated-images")
MODEL_DIR = os.path.join(REPO, "model")
APP_CONFIG = os.path.join(MODEL_DIR, "app_config.json")

SEED = 42
# The app's preprocessing, identical to pipeline/run_pipeline.py stage_encode:
# shorter side 256 (bicubic) -> centre crop 224 -> JPEG q90.
RESIZE_SHORT, SIZE, APP_JPEG_Q = 256, 224, 90

# Every test condition is applied to the 224 crop BEFORE the app's single
# JPEG q90 step, as it would happen on a phone (the photo is dark before it
# is uploaded). The one exception is the JPEG control, which re-saves at q60
# on top: that is the step analysis/degrade.py added to every degradation,
# and Niharika's normalization study showed it alone raises non-oral
# acceptance (49 -> 68 of 2,275).
CONDITIONS = {
    "clean": "As uploaded (the app's normal input)",
    "jpeg_q60_resave": "Control: extra JPEG q60 re-save, nothing else (the old degrade.py final step)",
    "blur_r2": "Gaussian blur, radius 2",
    "motion_9px": "Horizontal motion blur, 9 px",
    "half_res": "Half resolution (112 px, upscaled back)",
    "dark_0.5": "Uniformly darker, 50% (Niharika's study, experiment 3)",
    "dark_0.25": "Uniformly darker, 25% (Niharika's study, experiment 3)",
    "lol_dim": "Low light measured from real camera pairs (LOL), uncorrected",
    "lol_auto": "LOL low light after phone-style auto-exposure",
}

# Normalizations run before the model (v3 only), on these conditions.
NORMS = {
    "none": "No normalization (shipped)",
    "hist": "Histogram matching to the training-oral template",
    "reinhard": "Reinhard colour transfer (Lab mean / s.d.) to the training-oral template",
    "gain": "Brightness gain if the photo is too dark (Niharika's study, experiment 1)",
}
NORM_CONDITIONS = ["clean", "dark_0.5", "lol_dim", "lol_auto"]
GAIN_TARGET = 0.5          # Niharika's study: multiply by target / brightness when below the limit

# Decision rule for every system: accept above the 1% CV false-acceptance
# score, reject at or below the 2% one, retake in between; the quality check
# first. The same rates the shipped app was calibrated with.
ACCEPT_FAR, REJECT_FAR = 0.01, 0.02

# Optional: Sankirthan's 384 notebook's human usability labels (labels.csv + the
# inventory.csv of the same run), matched to our images by exact pixel hash.
USABILITY_LABELS = os.environ.get("ORAL_USABILITY_LABELS", "")
USABILITY_INVENTORY = os.environ.get("ORAL_USABILITY_INVENTORY", "")


def out(*p):
    path = os.path.join(OUT, *p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
