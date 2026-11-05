"""Central configuration for the Gatekeeper pipeline."""

import os
import sys

# Ensure clean transformers environment without TF probing
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.join(os.environ.get("ORAL_WORK", "E:\\IISC\\Progress\\v2_work"), ".keras")
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("ORAL_WORK", "E:\\IISC\\Progress\\v2_work"), ".matplotlib")

# ---- base paths -------------------------------------------------------------------
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.environ.get("ORAL_ROOT", os.path.abspath(os.path.join(REPO, "..")))

WORK = os.environ.get("ORAL_WORK", os.path.join(ROOT, "Progress", "v2_work"))
V4 = os.environ.get("ORAL_V4", os.path.join(ROOT, "V4"))
CACHE_DIR = os.environ.get("ORAL_CACHE", os.path.join(V4, "unified", "cache"))
UNIFIED_RESULTS = os.path.join(V4, "unified", "results")

MODEL_DIR = os.path.join(REPO, "model")
ASSETS_DIR = os.path.join(REPO, "mobile", "android", "app", "src", "main", "assets")
GENERATED_DIR = os.environ.get("ORAL_GENERATED", os.path.join(ROOT, "Generated-images"))
THREADS = int(os.environ.get("ORAL_THREADS", 10))

# ---- datasets ---------------------------------------------------------------------
# Keyed off CONTENT: the two local folder names are swapped relative to
# what they contain. Verified by image count: 1235 (muhammadatef) vs 1700 (zaidpy).
MUHAMMADATEF_DIR = os.environ.get("ORAL_MUHAMMADATEF", os.path.join(ROOT, "ORAL CANCER DATASET"))
ZAIDPY_DIR = os.environ.get("ORAL_ZAIDPY", os.path.join(ROOT, "Oral Cancer Images for Classification"))
MENDELEY_DIR = os.environ.get("ORAL_MENDELEY", os.path.join(ROOT, "mhjyrn35p4-2", "Oral Images Dataset", "original_data"))
SMARTOM_DIR = os.environ.get("ORAL_SMARTOM", os.path.join(ROOT, "SMART-OM", "SMART-OM"))
FACE_DIR = os.environ.get("ORAL_FACES", os.path.join(ROOT, "CelebAMask-HQ", "CelebA-HQ-img"))
CELEBA_HQ_MAPPING = os.path.join(ROOT, "celebamask.zip")
CELEBA_IDENTITY = os.path.join(ROOT, "celeba_identity", "identity_CelebA.txt")
SKIN_DIR = os.environ.get("ORAL_SKIN", os.path.join(ROOT, "skinlesion"))

SMARTOM_FILTER_CANDIDATES = [
    "un-annotated", "unannotated", "un_annotated",
    "without annotation", "no annotation", "raw"
]
SMARTOM_DEDUP_BY_NAME = True
SKIN_EXCLUDE_REGIONS = ["LIP"]
SKIN_TEST_FRACTION = 0.5
ZAIDPY_TEST_FRACTION = 0.5
SMARTOM_TEST_FRACTION = 0.2

# ---- mouth geometry & crop generation --------------------------------------------
CLOSED_MAX = 0.05
UNCLEAR_MAX = 0.15
CROP_MARGIN = 1.8
MIN_CROP_PX = 200
TARGET_FACES = 2000
REGION_MARGIN = 1.2
OTHER_REGIONS = ["cheek_left", "cheek_right", "nose_bridge", "forehead", "chin"]
OTHER_REGIONS_PER_FACE = 2
CROP_FORMAT = "png"
DUP_HAMMING = 10
DUP_DIHEDRAL = True

# ---- image preprocessing & normalization -----------------------------------------
SEED = 42
IMG_SIZE = 224
RESIZE_SHORT = 256
REENCODE_QUALITY = 90
APP_JPEG_Q = 90

# Frozen feature extractor: DINOv2-small CLS + mean patch = 768
BACKBONE = "dinov2_small"
FEATURE_DIM = 768
CONVNEXT_DIM = 768

# ---- calibration & thresholds ----------------------------------------------------
ACCEPT_FAR = 0.01   # 1% false acceptance on CV non-oral
REJECT_FAR = 0.02   # 2% false acceptance on CV non-oral
QUALITY_PCT = 1.0   # 1st percentile of training orals

# Default heads and hyperparameter grids
DEFAULT_HEAD = "svm"
DEFAULT_N_FEATURES = 128

SVM_NU_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
SVM_GAMMA_GRID = ["scale", 1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2]
MAHAL_K_GRID = [8, 16, 32, 48, 64, 96, 128]
N_FOLDS = 5
CV_SEEDS = [42, 123, 456, 789, 1024]


def work_path(*parts):
    return os.path.join(WORK, *parts)


def cache_path(set_name, cond, filename):
    return os.path.join(CACHE_DIR, set_name, cond, filename)

