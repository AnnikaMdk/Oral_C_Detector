"""
Oral-cavity validity classifier - V2 pipeline, local CPU version.

Same design as Oral_Cavity_V2_Pipeline.ipynb, restructured to run as a script
on this machine instead of in Colab. Stages cache to disk, so a re-run picks
up where the last one stopped rather than repeating work.

    python run_pipeline.py --check           verify environment and paths
    python run_pipeline.py                   run everything outstanding
    python run_pipeline.py --stage cv        run one stage
    python run_pipeline.py --force cv        re-run a cached stage
    python run_pipeline.py --variant mouthpos   second model: mouth crops positive

Stage order: dedup -> crops -> manifest -> encode -> features -> cv -> eval

The audit stage still exists (--stage audit) but is informational only: on
mouth close-ups MediaPipe hallucinates a full face, so its flags are not
applied to the positive class.

Current MediaPipe has dropped the mp.solutions API; this uses the Tasks API
(FaceLandmarker), which works on Python 3.13 and downloads a 3.8MB model on
first use. --check verifies it before you commit to a long run.
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import warnings
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "3")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = r"E:\IISC"

CONFIG = {
    # ---- data ---------------------------------------------------------
    # Keyed off CONTENT: the two local folder names are swapped relative to
    # what they contain. Verified by image count, 1235 vs 1700.
    "MUHAMMADATEF_DIR": os.path.join(ROOT, "ORAL CANCER DATASET"),
    "ZAIDPY_DIR": os.path.join(ROOT, "Oral Cancer Images for Classification"),
    "MENDELEY_DIR": os.path.join(
        ROOT, "mhjyrn35p4-2", "Oral Images Dataset", "original_data"
    ),

    # Training positives, alongside the Kaggle/Mendeley images that have no
    # copy in the zaidpy test set. Empty string = skip SMART-OM.
    "SMARTOM_DIR": os.path.join(ROOT, "SMART-OM", "SMART-OM"),
    "SMARTOM_FILTER_CANDIDATES": [
        "un-annotated", "unannotated", "un_annotated",
        "without annotation", "no annotation", "raw",
    ],
    "SMARTOM_DEDUP_BY_NAME": True,

    # Face source for negatives: CelebA-HQ photos from CelebAMask-HQ,
    # 30,000 images at 1024x1024. Only the photo folder is extracted - the
    # archive's 372k mask files are not needed.
    "FACE_DIR": os.path.join(ROOT, "CelebAMask-HQ", "CelebA-HQ-img"),
    # Who is in each face photo. CelebA-HQ is a 30,000-image subset of CelebA,
    # which has only 10,177 people in it, so the average person appears about
    # three times and splitting the crops by filename puts the same face on
    # both sides of the CV/test boundary. These two files identify the person
    # so whole people can be held out instead.
    #   CelebA-HQ-to-CelebA-mapping.txt  ships inside CelebAMask-HQ.zip, and is
    #     read straight out of the zip if it was never extracted.
    #   identity_CelebA.txt              CelebA's own annotation.
    # Missing either one is not fatal: the crops fall back to per-image groups
    # and both the log and the report say so instead of claiming otherwise.
    "CELEBA_HQ_MAPPING": os.path.join(ROOT, "celebamask.zip"),
    "CELEBA_IDENTITY": os.path.join(ROOT, "celeba_identity", "identity_CelebA.txt"),

    # Second negative source: PAD-UFES-20 skin lesion photos, taken on
    # smartphones, so closer to real app input than studio face crops. Split
    # by patient between CV and test. Lip lesions are left out: a lip photo
    # can show lip mucosa, which sits on the oral / non-oral boundary.
    "SKIN_DIR": os.path.join(ROOT, "skinlesion"),
    "SKIN_EXCLUDE_REGIONS": ["LIP"],
    "SKIN_TEST_FRACTION": 0.5,

    # ---- mouth geometry ------------------------------------------------
    "CLOSED_MAX": 0.05,
    "UNCLEAR_MAX": 0.15,

    # ---- crop generation -----------------------------------------------
    # Crop size is mouth-width x margin. Positives here have a median short
    # side of ~460px. CelebA-HQ faces are 1024px, so 1.8 gives ~270-360px
    # crops: above the floor, and tight enough around the mouth to stay
    # hard negatives. Raise the margin only for a smaller face source.
    "CROP_MARGIN": 1.8,
    "MIN_CROP_PX": 200,
    "TARGET_FACES": 2000,
    # Other face regions use a tighter box centred away from the mouth. At the
    # mouth margin, nose and chin boxes contained the whole mouth 91-100% of
    # the time. Every region crop is now also rejected if any mouth landmark
    # falls inside it, so a tier label means what it says.
    "REGION_MARGIN": 1.2,
    "OTHER_REGIONS": ["cheek_left", "cheek_right", "nose_bridge", "forehead", "chin"],
    "OTHER_REGIONS_PER_FACE": 2,
    # Saved lossless, so a crop - like every oral photo - is JPEG-encoded
    # exactly once more after its source, at the re-encode stage. Saving
    # crops as JPEG added a compression generation only negatives had.
    "CROP_FORMAT": "png",

    # ---- pipeline ------------------------------------------------------
    "SEED": 42,
    "IMG_SIZE": 224,
    # Frozen feature extractor: "effb0", "convnext_tiny" or "dinov2_small".
    # DINOv2-small won the grouped-CV comparison in experiments.py (CV recall
    # 0.980 at 2% false acceptance, against 0.865 for EfficientNet-B0).
    "BACKBONE": "dinov2_small",
    "REENCODE_QUALITY": 90,
    # Resize the shorter side to this, then centre-crop IMG_SIZE x IMG_SIZE:
    # torchvision's own EfficientNet-B0 preprocessing. Resizing straight to a
    # square stretched only the oral photos (every face crop is already
    # square), and distance-from-square alone separated the classes, AUC 0.986.
    "RESIZE_SHORT": 256,
    # Near-duplicate threshold on a 256-bit dHash. Copies across the Kaggle
    # and Mendeley sources sit at 0; SMART-OM is >= 75 from all of them.
    "DUP_HAMMING": 10,
    # Also match a photo against the 8 flips and rotations of every other one.
    # A dHash is not orientation-invariant, so a mirrored copy of a test image
    # sits far beyond the threshold from its original and would be free to
    # train. The public oral sets are assembled from overlapping scrapes and
    # augmented uploads, which is exactly where mirrored copies come from.
    # Costs 8x the hashing and 8 passes of the distance matrix.
    "DUP_DIHEDRAL": True,
    # Share of zaidpy's distinct images held out as the test set, stratified
    # by folder. The rest - and every Kaggle/Mendeley image not duplicated in
    # the held-out share - may train, so the model sees everyday-style photos.
    "ZAIDPY_TEST_FRACTION": 0.5,
    # Share of SMART-OM patients held out for testing, stratified by each
    # patient's most severe clinical category. Whole patients move together.
    "SMARTOM_TEST_FRACTION": 0.2,
    # Widened: earlier best settings sat at the grid edges. Counts above the
    # backbone's dimension are skipped.
    "FEATURE_COUNTS": [4, 8, 16, 32, 64, 128, 256],
    "N_FOLDS": 5,
    # Selection and operation both hold false acceptance at this rate on the
    # CV negatives, then keep as many genuine positives as possible.
    "TARGET_FAR": 0.02,
    "NU_GRID": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
    "GAMMA_GRID": ["scale", 1e-5, 1e-4, 1e-3, 1e-2],
    "BATCH_SIZE": 64,

    # "main": closed and parted mouth crops are negatives. "mouthpos": they
    # count as positives. Set with --variant; both share images and features.
    "VARIANT": "main",

    "WORK": os.path.join(ROOT, "Progress", "v2_work"),
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")

UPPER_INNER_LIP, LOWER_INNER_LIP = 13, 14
MOUTH_CORNER_L, MOUTH_CORNER_R = 61, 291
NOSE_TIP, CHIN, CHEEK_L, CHEEK_R = 1, 152, 234, 454
NOSE_BRIDGE, FOREHEAD, CHEEK_APPLE_L, CHEEK_APPLE_R = 6, 151, 50, 280
LIP_TOP, LIP_BOTTOM = 0, 17

STAGES = ["dedup", "crops", "skin", "manifest", "encode", "features", "cv", "eval"]
ALL_STAGES = ["audit"] + STAGES


def work(*parts):
    return os.path.join(CONFIG["WORK"], *parts)


VARIANTS = {
    "main": "closed and parted mouth crops are negatives (Prasad's ruling)",
    "mouthpos": "closed and parted mouth crops count as positives",
}


def variant_suffix():
    return "" if CONFIG["VARIANT"] == "main" else f"_{CONFIG['VARIANT']}"


def variant_file(name):
    """Per-model output name: cv_results.csv -> cv_results_mouthpos.csv."""
    stem, ext = os.path.splitext(name)
    return f"{stem}{variant_suffix()}{ext}"


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70, flush=True)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def collect(directory, subdir_filter=None):
    if not directory or not os.path.isdir(directory):
        return []
    found = []
    for root, _, files in os.walk(directory):
        if subdir_filter and subdir_filter.lower() not in root.lower():
            continue
        for f in files:
            if f.lower().endswith(IMAGE_EXTS):
                found.append(os.path.join(root, f))
    return sorted(found)


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_smartom():
    directory = CONFIG["SMARTOM_DIR"]
    if not directory:
        return []
    if not os.path.isdir(directory):
        print("  SMART-OM path set but not found:", directory)
        return []

    everything = collect(directory)

    for candidate in CONFIG["SMARTOM_FILTER_CANDIDATES"]:
        subset = [p for p in everything if candidate in p.lower()]
        if subset:
            print(f"  SMART-OM: filter '{candidate}' -> "
                  f"{len(subset)} of {len(everything)}")
            return subset

    if CONFIG["SMARTOM_DEDUP_BY_NAME"]:
        seen, subset = set(), []
        for p in everything:
            name = os.path.basename(p).lower()
            if name not in seen:
                seen.add(name)
                subset.append(p)
        print(f"  SMART-OM: de-duplicated by filename -> "
              f"{len(subset)} of {len(everything)}")
        return subset

    return everything


_detect = None


def init_mediapipe():
    """Set up landmark detection against whichever MediaPipe API exists."""
    global _detect
    if _detect is not None:
        return

    try:
        import mediapipe as mp
    except Exception as exc:
        raise SystemExit(
            f"MediaPipe unavailable ({type(exc).__name__}).\n"
            "  pip install mediapipe"
        )

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5,
        )

        def detect(rgb):
            r = mesh.process(rgb)
            return r.multi_face_landmarks[0].landmark if r.multi_face_landmarks else None

        print("  MediaPipe backend: legacy solutions.face_mesh")
    else:
        import urllib.request
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model = work("face_landmarker.task")
        if not os.path.exists(model):
            os.makedirs(CONFIG["WORK"], exist_ok=True)
            print("  downloading face_landmarker.task ...")
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                model,
            )

        landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
            )
        )

        def detect(rgb):
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb, dtype=np.uint8),
            )
            r = landmarker.detect(image)
            return r.face_landmarks[0] if r.face_landmarks else None

        print("  MediaPipe backend: tasks FaceLandmarker")

    _detect = detect


def face_geometry(rgb):
    """(found, landmarks_px, openness) for the largest detected face."""
    h, w = rgb.shape[:2]
    lm = _detect(rgb)
    if lm is None:
        return False, None, None

    pts = np.array([[p.x * w, p.y * h] for p in lm])
    gap = np.linalg.norm(pts[UPPER_INNER_LIP] - pts[LOWER_INNER_LIP])
    span = np.linalg.norm(pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R])
    return True, pts, (None if span < 1e-6 else float(gap / span))


def openness_band(openness):
    if openness is None:
        return "degenerate"
    if openness <= CONFIG["CLOSED_MAX"]:
        return "closed"
    if openness <= CONFIG["UNCLEAR_MAX"]:
        return "unclear"
    return "open"


def scores_to_metrics(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "far": fp / max(fp + tn, 1),
    }


# ---------------------------------------------------------------------------
# Stage: audit
# ---------------------------------------------------------------------------

def stage_audit():
    banner("AUDIT (informational - flags are not applied)")
    init_mediapipe()

    sources = [
        (collect(CONFIG["MUHAMMADATEF_DIR"]), "muhammadatef", "train_positive"),
        (load_smartom(), "smartom", "train_positive"),
        (collect(CONFIG["MENDELEY_DIR"]), "mendeley", "train_positive"),
        (collect(CONFIG["ZAIDPY_DIR"]), "zaidpy", "test_positive"),
    ]

    rows = []
    for paths, source, role in sources:
        if not paths:
            print(f"  {source}: none found, skipping")
            continue

        t0 = time.time()
        for i, path in enumerate(paths):
            if i and i % 500 == 0:
                print(f"    {source} {i}/{len(paths)}", flush=True)

            try:
                rgb = load_rgb(path)
            except Exception:
                rows.append({"path": path, "source": source, "role": role,
                             "verdict": "unreadable", "action": "drop",
                             "openness": np.nan})
                continue

            found, _, openness = face_geometry(rgb)
            if not found:
                verdict, action = "no_face_closeup", "keep"
            else:
                band = openness_band(openness)
                verdict = f"face_mouth_{band}"
                action = {"open": "keep", "degenerate": "review"}.get(band, "flag")

            rows.append({"path": path, "source": source, "role": role,
                         "verdict": verdict, "action": action,
                         "openness": openness if openness is not None else np.nan})

        print(f"  {source}: {len(paths)} in {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(work("positive_audit.csv"), index=False)

    print("\n  contamination (cavity cannot be visible):")
    for source, grp in df.groupby("source"):
        flagged = (grp["action"] == "flag").sum()
        print(f"    {source:14s} {flagged:5d} / {len(grp):5d} = "
              f"{100 * flagged / max(len(grp), 1):5.1f}%")

    print("\n  Informational only: on mouth close-ups MediaPipe hallucinates a")
    print("  full face, so most flags mark genuine oral images.")
    print("   ", work("positive_audit.csv"))
    return df


# ---------------------------------------------------------------------------
# Stage: dedup
# ---------------------------------------------------------------------------

def smartom_patient(path):
    """Patient id from a SMART-OM filename.

    '5 - DT.jpg' -> '5', 'SMITA00001_W_DT.jpeg' -> 'SMITA00001'. Each patient
    has photographs of several sites, which must never straddle CV folds.
    """
    name = os.path.basename(path)
    m = re.match(r"\s*(SMITA\d+)", name, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"\s*(\d+)\s*-", name)
    if m:
        return m.group(1)
    # Oral-cancer cases are named 'Ca 2.jpg', 'Ca3.png': one case, several sites.
    m = re.match(r"\s*Ca\s*(\d+)", name, re.IGNORECASE)
    if m:
        return f"CA{m.group(1)}"
    # A bare number ('6026.jpg') identifies only itself. Prefixed so it cannot
    # collide with the numeric patient ids above.
    m = re.match(r"\s*(\d+)\.\w+$", name)
    return f"IMG{m.group(1)}" if m else None


# The 8 symmetries of a rectangle. Index 0 must stay the identity: it is the
# canonical hash every other image is compared against.
DIHEDRAL = [
    ("as stored", lambda im: im),
    ("mirror", lambda im: im.transpose(Image.FLIP_LEFT_RIGHT)),
    ("flip", lambda im: im.transpose(Image.FLIP_TOP_BOTTOM)),
    ("rot90", lambda im: im.transpose(Image.ROTATE_90)),
    ("rot180", lambda im: im.transpose(Image.ROTATE_180)),
    ("rot270", lambda im: im.transpose(Image.ROTATE_270)),
    ("transpose", lambda im: im.transpose(Image.TRANSPOSE)),
    ("transverse", lambda im: im.transpose(Image.TRANSVERSE)),
]


def _dhash_of(grey):
    a = np.asarray(grey.resize((17, 16), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def dhash_bits(path):
    with Image.open(path) as im:
        return _dhash_of(im.convert("L"))


def dihedral_hashes(path):
    """dHash of all 8 orientations, (8, 255). Row 0 is the image as stored.

    Comparing one image's 8 orientations against another's stored orientation
    covers every pair: the group is closed, so if some rotation of A matches B
    then A matches the inverse rotation of B.
    """
    with Image.open(path) as im:
        grey = im.convert("L")
        return np.stack([_dhash_of(fn(grey)) for _, fn in DIHEDRAL])


def split_positives(df, seed):
    """Train / test roles for de-duplicated positives.

    Holds out ZAIDPY_TEST_FRACTION of zaidpy's distinct images (stratified by
    subset and class folder) and SMARTOM_TEST_FRACTION of SMART-OM's patients
    (stratified by each patient's most severe category). Whole duplicate
    clusters move together, and each side keeps one file per cluster.
    Shared by stage_dedup and repeat_splits.py, so both split identically.
    """
    rng = np.random.default_rng(seed)
    test_clusters = set()

    # zaidpy: hold out a share of distinct images, stratified by subset and
    # class folder so the test keeps both clinical-looking and everyday photos.
    zaid = df[df["source"] == "zaidpy"].drop_duplicates("cluster").copy()
    zaid["stratum"] = [("2.0" if "2.0" in p else "orig") + "/" + c
                       for p, c in zip(zaid["path"], zaid["category"])]
    for _, g in zaid.groupby("stratum"):
        k = int(round(len(g) * CONFIG["ZAIDPY_TEST_FRACTION"]))
        test_clusters.update(
            int(c) for c in rng.choice(g["cluster"].values, size=k, replace=False))

    # SMART-OM: hold out whole patients, stratified by each patient's most
    # severe clinical category ('01. Normal' < ... < '04. Oral Cancer'), so no
    # patient has photos on both sides.
    sm_all = df[df["source"] == "smartom"]
    test_patients = set()
    if len(sm_all):
        worst = sm_all.groupby("group_id")["category"].max()
        for _, pats in worst.groupby(worst):
            ids = sorted(pats.index)
            k = int(round(len(ids) * CONFIG["SMARTOM_TEST_FRACTION"]))
            if k:
                test_patients.update(rng.choice(ids, size=k, replace=False).tolist())
        test_clusters.update(
            int(c) for c in sm_all.loc[sm_all["group_id"].isin(test_patients), "cluster"])

    # Whole clusters move together, so no copy of a test image can train.
    in_test = df["cluster"].isin(test_clusters)
    test = (df[in_test & df["source"].isin(["zaidpy", "smartom"])]
            .drop_duplicates("cluster").assign(role="test"))
    train = df[~in_test].drop_duplicates("cluster").assign(role="train")
    return train, test, test_clusters, test_patients


def stage_dedup():
    banner("STAGE 1/7  de-duplicate positives and assign roles")

    print("  The Kaggle and Mendeley sources share most of their images. A held-out")
    print("  share of zaidpy is the test set, and every copy of those images stays")
    print("  out of training. Near-duplicates are clustered by perceptual hash.")

    rows = []
    for source, paths in [
        ("smartom", load_smartom()),
        ("muhammadatef", collect(CONFIG["MUHAMMADATEF_DIR"])),
        ("mendeley", collect(CONFIG["MENDELEY_DIR"])),
        ("zaidpy", collect(CONFIG["ZAIDPY_DIR"])),
    ]:
        for p in paths:
            parts = p.split(os.sep)
            if source == "smartom":
                category, site = parts[-4], parts[-2]
            else:
                category, site = parts[-2], ""
            rows.append({"path": p, "source": source,
                         "category": category, "site": site})

    df = pd.DataFrame(rows)

    # Hashing ~5,700 images takes minutes. Clusters depend only on the file
    # set and the threshold, so reuse them when neither has changed.
    prev = None
    if os.path.exists(work("positive_files.csv")):
        prev = pd.read_csv(work("positive_files.csv"))

    if (prev is not None and "dup_hamming" in prev.columns
            and (prev["dup_hamming"] == CONFIG["DUP_HAMMING"]).all()
            and "dup_dihedral" in prev.columns
            and (prev["dup_dihedral"] == CONFIG["DUP_DIHEDRAL"]).all()
            and set(prev["path"]) == set(df["path"])):
        df["cluster"] = df["path"].map(prev.set_index("path")["cluster"]).astype(int)
        print(f"  reused clusters for {len(df)} images (same files, same threshold)")
    else:
        t0 = time.time()
        dihedral = bool(CONFIG["DUP_DIHEDRAL"])
        bits, readable = [], []
        for p in df["path"]:
            try:
                bits.append(dihedral_hashes(p) if dihedral
                            else dhash_bits(p)[None, :])
                readable.append(True)
            except Exception:
                readable.append(False)
        readable = np.array(readable)
        df = df[readable].reset_index(drop=True)
        V = np.array(bits, dtype=np.float32)          # (n, 8 or 1, 255)
        B = np.ascontiguousarray(V[:, 0])             # as stored: the canonical
        print(f"  hashed {len(df)} images x {V.shape[1]} orientations in "
              f"{time.time() - t0:.0f}s ({int((~readable).sum())} unreadable)")

        parent = np.arange(len(df))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        t0 = time.time()
        ones = B.sum(1)
        merges = Counter()
        for ti in range(V.shape[1]):
            name = DIHEDRAL[ti][0]
            A = np.ascontiguousarray(V[:, ti])
            for start in range(0, len(df), 1024):
                block = A[start:start + 1024]
                dist = block.sum(1)[:, None] + ones[None, :] - 2 * (block @ B.T)
                for i, j in zip(*np.where(dist <= CONFIG["DUP_HAMMING"])):
                    i += start
                    # Only the identity pass is symmetric, so it can halve its
                    # work; the others must look at every ordered pair.
                    if i == j or (ti == 0 and j < i):
                        continue
                    a, b = find(i), find(j)
                    if a != b:
                        parent[a] = b
                        merges[name] += 1

        df["cluster"] = [int(find(i)) for i in range(len(df))]
        print(f"  clustered in {time.time() - t0:.0f}s; merges that first joined "
              f"two clusters, by orientation:")
        for name, _ in DIHEDRAL[:V.shape[1]]:
            print(f"    {name:11s} {merges.get(name, 0):5d}")
        extra = sum(v for k, v in merges.items() if k != "as stored")
        if dihedral:
            print(f"  {extra} duplicate pairs were only found once flips and "
                  f"rotations were considered.")
            if extra:
                print("  Those copies would otherwise have been free to train on a "
                      "mirrored version of a test image.")

    # SMART-OM groups by patient; everything else by duplicate cluster.
    def group_of(row):
        if row["source"] == "smartom":
            pid = smartom_patient(row["path"])
            if pid:
                return f"smartom:{pid}"
        return f"cluster:{row['cluster']}"

    df["group_id"] = df.apply(group_of, axis=1)

    train, test, test_clusters, test_patients = split_positives(df, CONFIG["SEED"])

    overlap = set(train["cluster"]) & set(test["cluster"])
    if overlap:
        raise SystemExit(f"{len(overlap)} clusters in both train and test - aborting")

    positives = pd.concat([train, test], ignore_index=True)
    df["dup_hamming"] = CONFIG["DUP_HAMMING"]
    df["dup_dihedral"] = CONFIG["DUP_DIHEDRAL"]
    df.to_csv(work("positive_files.csv"), index=False)
    positives.to_csv(work("positives.csv"), index=False)

    print(f"\n  {'source':13s} {'files':>6s} {'distinct':>9s} {'copy in test':>13s} "
          f"{'train':>6s} {'test':>6s}")
    for source, g in df.groupby("source", sort=False):
        distinct = g["cluster"].nunique()
        leaked = g.loc[g["cluster"].isin(test_clusters), "cluster"].nunique()
        mine = positives[positives["source"] == source]
        shown = "-" if source == "zaidpy" else str(leaked)
        print(f"  {source:13s} {len(g):6d} {distinct:9d} {shown:>13s} "
              f"{int((mine['role'] == 'train').sum()):6d} "
              f"{int((mine['role'] == 'test').sum()):6d}")

    sm = df[df["source"] == "smartom"]
    if len(sm):
        unparsed = int(sm["group_id"].str.startswith("cluster:").sum())
        patients = sm.loc[~sm["group_id"].str.startswith("cluster:"), "group_id"].nunique()
        print(f"\n  SMART-OM patients: {patients} "
              f"(filenames without a patient id: {unparsed}); "
              f"{len(test_patients)} held out for testing")

    print(f"\n  train positives {len(train)}, test positives {len(test)}; "
          "no duplicate cluster appears on both sides")
    return positives


# ---------------------------------------------------------------------------
# Stage: crops
# ---------------------------------------------------------------------------

def _read_hq_mapping(path):
    """Lines of `idx orig_idx orig_file`, from a .txt or from inside a .zip."""
    name = "CelebA-HQ-to-CelebA-mapping.txt"
    if path.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            member = next((m for m in z.namelist()
                           if os.path.basename(m) == name), None)
            if member is None:
                return None
            text = z.read(member).decode("utf-8", "replace")
    else:
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()

    out = {}
    for line in text.splitlines()[1:]:          # first line is the header
        parts = line.split()
        if len(parts) >= 3:
            out[parts[0]] = parts[-1]           # HQ index -> original filename
    return out or None


def celeba_identity_map():
    """{CelebA-HQ image stem -> "celeb:<person id>"}, or {} if unavailable.

    Grouping the face crops by person rather than by file is what lets the
    split honestly claim that no person appears on both sides. The effect on
    the headline numbers is small -- the face tiers are already rejected at
    close to 100% -- but the claim is either true or it is not.
    """
    mapping = _read_hq_mapping(CONFIG["CELEBA_HQ_MAPPING"])
    if not mapping:
        print(f"  no CelebA-HQ mapping at {CONFIG['CELEBA_HQ_MAPPING']}")
        return {}
    ident_path = CONFIG["CELEBA_IDENTITY"]
    if not os.path.isfile(ident_path):
        print(f"  no CelebA identity file at {ident_path}")
        return {}

    identity = {}
    with open(ident_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2:
                identity[parts[0]] = parts[1]

    out = {}
    for hq_idx, orig_file in mapping.items():
        who = identity.get(orig_file)
        if who is not None:
            out[hq_idx] = f"celeb:{who}"
    if out:
        print(f"  CelebA identities: {len(out)} photos -> "
              f"{len(set(out.values()))} people")
    return out


def square_box(centre, half, w, h):
    cx, cy = centre
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = int(round(cx + half)), int(round(cy + half))
    return None if (x0 < 0 or y0 < 0 or x1 > w or y1 > h) else (x0, y0, x1, y1)


def region_centre(pts, region):
    # Centres sit away from the mouth; the mouth-landmark check in
    # stage_crops is what actually guarantees exclusion.
    if region == "cheek_left":
        return pts[CHEEK_APPLE_L]
    if region == "cheek_right":
        return pts[CHEEK_APPLE_R]
    if region == "nose_bridge":
        return pts[NOSE_BRIDGE]
    if region == "forehead":
        return pts[FOREHEAD]
    if region == "chin":
        return pts[CHIN]
    raise ValueError(region)


def probe_faces(paths, n=40):
    """Report whether this face source is big enough to crop from."""
    sample = paths[:n]
    crop_px, no_face, sizes = [], 0, []

    for path in sample:
        try:
            rgb = load_rgb(path)
        except Exception:
            continue
        sizes.append(min(rgb.shape[:2]))
        found, pts, _ = face_geometry(rgb)
        if not found:
            no_face += 1
            continue
        width = np.linalg.norm(pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R])
        crop_px.append(width * CONFIG["CROP_MARGIN"])

    if not crop_px:
        print(f"  probe: no faces detected in {len(sample)} images")
        return 0.0

    arr = np.array(crop_px)
    usable = float((arr >= CONFIG["MIN_CROP_PX"]).mean())
    print(f"  probe: median image {int(np.median(sizes))}px, "
          f"no face {no_face}/{len(sample)}")
    print(f"  probe: crop px median {np.median(arr):.0f} "
          f"(p10 {np.percentile(arr, 10):.0f}) -> "
          f"{100 * usable:.0f}% clear {CONFIG['MIN_CROP_PX']}px")

    if usable < 0.2:
        need = CONFIG["MIN_CROP_PX"] / max(np.median(arr), 1) * CONFIG["CROP_MARGIN"]
        print(f"  probe: source is small. Raise CROP_MARGIN to ~{need:.1f}, "
              "or use a higher-resolution face set.")
    return usable


def stage_crops():
    banner("STAGE 2/7  generate negative crops")
    init_mediapipe()

    faces = collect(CONFIG["FACE_DIR"])
    if not faces:
        raise SystemExit(
            "No face images found. Set CONFIG['FACE_DIR'] to the downloaded "
            "face dataset."
        )

    random.Random(CONFIG["SEED"]).shuffle(faces)
    print(f"  {len(faces)} faces available")
    probe_faces(faces)

    faces = faces[: CONFIG["TARGET_FACES"]]
    identity = celeba_identity_map()
    if not identity:
        print("  WARNING: grouping face crops by FILE, not by person. Two photos")
        print("  of the same celebrity can land on opposite sides of the split.")
        print("  Say so in the report, or set CELEBA_HQ_MAPPING / CELEBA_IDENTITY.")
    out_dir = work("negatives")
    # Start clean: crops from an earlier geometry would otherwise linger.
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    rows, skipped = [], Counter()
    t0 = time.time()

    for i, path in enumerate(faces):
        if i and i % 250 == 0:
            print(f"    {i}/{len(faces)}  kept {len(rows)}", flush=True)

        try:
            rgb = load_rgb(path)
        except Exception:
            skipped["unreadable"] += 1
            continue

        h, w = rgb.shape[:2]
        found, pts, openness = face_geometry(rgb)
        if not found:
            skipped["no_face"] += 1
            continue

        band = openness_band(openness)
        if band in ("open", "degenerate"):
            # Cavity might be visible - refuse to label it either way.
            skipped[f"ambiguous_{band}"] += 1
            continue

        # The file names the crop; the person groups it. Before identities
        # were available these were the same string, so keeping the crop
        # filename and the region choice keyed on the file leaves every
        # existing crop byte-identical.
        stem = os.path.splitext(os.path.basename(path))[0]
        group_id = identity.get(stem, f"img:{stem}")
        centre = (pts[MOUTH_CORNER_L] + pts[MOUTH_CORNER_R]) / 2
        mouth_width = np.linalg.norm(pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R])
        half = mouth_width * CONFIG["CROP_MARGIN"] / 2

        if 2 * half < CONFIG["MIN_CROP_PX"]:
            skipped["too_small"] += 1
            continue

        jobs = [("mouth_" + band, centre, half)]
        region_half = mouth_width * CONFIG["REGION_MARGIN"] / 2
        # crc32, not hash(): str hashing is randomised per process, so the
        # region choice used to change between runs.
        picker = random.Random(zlib.crc32(stem.encode("utf-8")))
        for region in picker.sample(CONFIG["OTHER_REGIONS"],
                                    CONFIG["OTHER_REGIONS_PER_FACE"]):
            jobs.append((region, region_centre(pts, region), region_half))

        mouth_pts = [pts[MOUTH_CORNER_L], pts[MOUTH_CORNER_R],
                     pts[LIP_TOP], pts[LIP_BOTTOM]]

        for tier, c, hh in jobs:
            if 2 * hh < CONFIG["MIN_CROP_PX"]:
                skipped["too_small"] += 1
                continue
            box = square_box(c, hh, w, h)
            if box is None:
                skipped["out_of_frame"] += 1
                continue
            x0, y0, x1, y1 = box
            if not tier.startswith("mouth_") and any(
                    x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in mouth_pts):
                skipped[f"{tier}_contains_mouth"] += 1
                continue
            dest = os.path.join(out_dir, f"{stem}__{tier}.{CONFIG['CROP_FORMAT']}")
            Image.fromarray(rgb[y0:y1, x0:x1]).save(dest)
            rows.append({"path": dest, "tier": tier, "group_id": group_id,
                         "face_file": stem, "openness": openness})

    df = pd.DataFrame(rows)
    df.to_csv(work("negatives.csv"), index=False)

    if len(df):
        people = df["group_id"].nunique()
        files = df["face_file"].nunique()
        if identity:
            shared = files - people
            print(f"\n  {files} face photos -> {people} people "
                  f"({shared} photos share a person with another)")
            print("  Crops are grouped by person, so no one appears on both sides.")
        else:
            print(f"\n  {files} face photos, grouped by FILE (identity unavailable)")

    print(f"\n  generated {len(df)} crops in {time.time() - t0:.0f}s")
    if len(df):
        print(df["tier"].value_counts().to_string())
    print("  skipped:", dict(skipped))

    if len(df) == 0:
        print("\n  Nothing produced. 'too_small' dominating means the face "
              "source is too low-resolution - raise CROP_MARGIN.")
    return df


# ---------------------------------------------------------------------------
# Stage: manifest
# ---------------------------------------------------------------------------

def negative_records(neg_df, skin, seed):
    """cv / test roles for negatives, as manifest records.

    CelebA crops are split by face and PAD-UFES lesions by patient, so no
    person appears on both sides. Shared by stage_manifest and
    repeat_splits.py, so both split identically.
    """
    records = []

    groups = sorted(neg_df["group_id"].astype(str).unique())
    random.Random(seed).shuffle(groups)
    cv_groups = set(groups[: len(groups) // 2])
    for _, row in neg_df.iterrows():
        records.append({
            "path": row["path"], "label": 0,
            "role": "cv" if str(row["group_id"]) in cv_groups else "test",
            "tier": row["tier"], "source": "faces",
            "group_id": row["group_id"],
        })

    if skin is not None and len(skin):
        patients = sorted(skin["group_id"].astype(str).unique())
        random.Random(seed).shuffle(patients)
        n_cv = int(round(len(patients) * (1 - CONFIG["SKIN_TEST_FRACTION"])))
        cv_patients = set(patients[:n_cv])
        for _, row in skin.iterrows():
            records.append({
                "path": row["path"], "label": 0,
                "role": "cv" if str(row["group_id"]) in cv_patients else "test",
                "tier": row["tier"], "source": "pad_ufes",
                "group_id": row["group_id"],
            })
    return records


SKIN_FACE_REGIONS = {"FACE", "NOSE", "EAR"}


def stage_skin():
    banner("STAGE 2b  skin lesion negatives (PAD-UFES-20)")
    columns = ["path", "tier", "group_id", "region", "diagnostic"]

    directory = CONFIG["SKIN_DIR"]
    meta_path = None
    if directory and os.path.isdir(directory):
        for root, _, files in os.walk(directory):
            if "metadata.csv" in files:
                meta_path = os.path.join(root, "metadata.csv")
                break

    if meta_path is None:
        print("  no PAD-UFES metadata.csv found - skin negatives skipped")
        pd.DataFrame(columns=columns).to_csv(work("skin.csv"), index=False)
        return

    md = pd.read_csv(meta_path)
    by_name = {os.path.basename(p): p for p in collect(directory)}
    md["path"] = md["img_id"].map(by_name)
    region = md["region"].astype(str).str.upper()
    excluded = region.isin([r.upper() for r in CONFIG["SKIN_EXCLUDE_REGIONS"]])
    keep = ~excluded & md["path"].notna()

    skin = md[keep].copy()
    # Face-area lesions are the real-phone counterpart of the CelebA region
    # crops; everything else is body skin. Reported separately.
    skin["tier"] = np.where(region[keep].isin(SKIN_FACE_REGIONS), "skin_face", "skin_body")
    skin["group_id"] = "skin:" + skin["patient_id"].astype(str)
    skin[columns].to_csv(work("skin.csv"), index=False)

    print(f"  metadata rows {len(md)}, image files found {int(md['path'].notna().sum())}")
    print(f"  excluded regions {CONFIG['SKIN_EXCLUDE_REGIONS']}: {int(excluded.sum())} images")
    print(f"  kept {len(skin)} images from {skin['group_id'].nunique()} patients")
    print("  " + skin["tier"].value_counts().to_string().replace("\n", "\n  "))
    return skin


def stage_manifest():
    banner("STAGE 3/7  build manifest and splits")

    # Roles and groups come from the dedup stage: one file per duplicate
    # cluster, zaidpy clusters kept out of training, SMART-OM grouped by patient.
    pos_df = pd.read_csv(work("positives.csv"))
    neg_df = pd.read_csv(work("negatives.csv"))

    records = []
    for _, row in pos_df.iterrows():
        records.append({
            "path": row["path"], "label": 1, "role": row["role"],
            "tier": "oral", "source": row["source"],
            "group_id": row["group_id"],
        })

    # Negatives: CelebA crops split by face, PAD-UFES skin lesions by patient.
    skin = pd.read_csv(work("skin.csv")) if os.path.exists(work("skin.csv")) else None
    records.extend(negative_records(neg_df, skin, CONFIG["SEED"]))

    manifest = pd.DataFrame(records)
    manifest.to_csv(work("manifest.csv"), index=False)

    print(manifest.groupby(["role", "label", "tier"]).size().to_string())
    print("  total:", len(manifest))
    return manifest


# ---------------------------------------------------------------------------
# Stage: encode
# ---------------------------------------------------------------------------

def shorter_side_center_crop(im, short, size):
    """torchvision's EfficientNet-B0 eval preprocessing.

    Bicubic resize so the shorter side is `short`, then a central size x size
    crop. Nothing is stretched. Resizing straight to size x size distorted
    only the oral photos, because every face crop is already square.
    """
    w, h = im.size
    scale = short / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((new_w, new_h), Image.BICUBIC)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    return im.crop((left, top, left + size, top + size))


def stage_encode():
    banner("STAGE 4/7  uniform re-encode")

    manifest = pd.read_csv(work("manifest.csv"))
    enc_dir = work("encoded")
    os.makedirs(enc_dir, exist_ok=True)
    size = CONFIG["IMG_SIZE"]
    recipe = f"short{CONFIG['RESIZE_SHORT']}-crop{size}-q{CONFIG['REENCODE_QUALITY']}"

    print(f"  Every image: shorter side {CONFIG['RESIZE_SHORT']}px (bicubic), centre")
    print(f"  crop {size}x{size}, JPEG quality {CONFIG['REENCODE_QUALITY']}. One identical")
    print("  path, so format, resolution and shape cannot act as a dataset signature.")

    encoded, t0 = [], time.time()
    for i, row in enumerate(manifest.itertuples()):
        if i and i % 1000 == 0:
            print(f"    {i}/{len(manifest)}", flush=True)

        # Named by source path AND preprocessing recipe: a row index points at
        # a different image whenever the manifest changes, and a file made by
        # an older recipe must not stand in for the current one.
        key = hashlib.md5(f"{row.path}|{recipe}".encode("utf-8")).hexdigest()
        dest = os.path.join(enc_dir, f"{key}.jpg")
        if not os.path.exists(dest):
            try:
                with Image.open(row.path) as im:
                    im = shorter_side_center_crop(im.convert("RGB"),
                                                  CONFIG["RESIZE_SHORT"], size)
                    im.save(dest, "JPEG", quality=CONFIG["REENCODE_QUALITY"])
            except Exception:
                dest = None
        encoded.append(dest)

    manifest["encoded"] = encoded
    manifest = manifest[manifest["encoded"].notna()].reset_index(drop=True)
    manifest.to_csv(work("manifest.csv"), index=False)

    print(f"  {len(manifest)} usable in {time.time() - t0:.0f}s")
    return manifest


# ---------------------------------------------------------------------------
# Stage: features
# ---------------------------------------------------------------------------

def build_backbone(name):
    """Frozen pretrained backbone returning one feature vector per image."""
    import torch.nn as nn
    from torchvision import models

    if name == "effb0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier = nn.Identity()
        fwd = lambda b: m(b)
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights="IMAGENET1K_V1")
        m.classifier[2] = nn.Identity()          # keep the norm + flatten
        fwd = lambda b: m(b)
    elif name == "dinov2_small":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small")
        fwd = lambda b: m(pixel_values=b).pooler_output
    else:
        raise ValueError(f"unknown backbone {name!r}")
    m.eval()
    return fwd


def stage_features():
    banner(f"STAGE 5/7  {CONFIG['BACKBONE']} features")

    # experiments.py may already have extracted this backbone for exactly
    # these images, in this order. Reuse it rather than spend minutes - or,
    # on a sleeping laptop, hours - recomputing identical numbers.
    paths_now = pd.read_csv(work("manifest.csv"))["encoded"].tolist()
    meta_path = work("experiments", "features_meta.json")
    cached = work("experiments", f"features_{CONFIG['BACKBONE']}.npy")
    if os.path.exists(meta_path) and os.path.exists(cached):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        digest = hashlib.md5("\n".join(map(str, paths_now)).encode("utf-8")).hexdigest()
        if meta.get(f"features_{CONFIG['BACKBONE']}.npy") == digest:
            X = np.load(cached)
            np.save(work("features.npy"), X)
            print(f"  reused experiments features for these exact images: {X.shape}")
            return X

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms, models

    manifest = pd.read_csv(work("manifest.csv"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device {device}, {torch.get_num_threads()} threads")

    tf = transforms.Compose([
        transforms.Resize((CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class Images(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            with Image.open(self.paths[i]) as im:
                return tf(im.convert("RGB"))

    fwd = build_backbone(CONFIG["BACKBONE"])

    loader = DataLoader(
        Images(manifest["encoded"].tolist()),
        batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=0,
    )

    out, t0 = [], time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            out.append(fwd(batch).numpy())
            if i and i % 20 == 0:
                done = i * CONFIG["BATCH_SIZE"]
                rate = (time.time() - t0) / done
                print(f"    {done}/{len(manifest)}  "
                      f"eta {rate * (len(manifest) - done):.0f}s", flush=True)

    X = np.vstack(out).astype(np.float32)
    np.save(work("features.npy"), X)
    print(f"  {X.shape} in {time.time() - t0:.0f}s")
    return X


# ---------------------------------------------------------------------------
# Stage: cv
# ---------------------------------------------------------------------------

def load_model_frame():
    """Manifest and features, with this variant's labels applied.

    Both models share the same images, crops and features; only labels and
    roles differ. In 'mouthpos', closed and parted mouth crops are positives:
    those from the CV half of the faces train, those from the test half are
    tested. The other face regions stay negatives.
    """
    manifest = pd.read_csv(work("manifest.csv"))
    X = np.load(work("features.npy"))
    if len(manifest) != len(X):
        raise SystemExit(
            f"manifest ({len(manifest)}) and features ({len(X)}) disagree - "
            "re-run --force features"
        )
    if CONFIG["VARIANT"] == "mouthpos":
        mouth = manifest["tier"].astype(str).str.startswith("mouth_")
        manifest.loc[mouth, "label"] = 1
        manifest.loc[mouth & (manifest["role"] == "cv"), "role"] = "train"
    return manifest, X


def assign_folds(groups, n_folds, seed):
    """One fold per group, balanced by size.

    Used for positives and negatives together, so a patient's photos, a
    duplicate cluster, or every crop of one face always share a fold.
    """
    keys = pd.Series([str(g) for g in groups])
    sizes = keys.value_counts()
    # Shuffle first so equal-sized groups are placed in random order.
    sizes = sizes.sample(frac=1, random_state=seed).sort_values(
        ascending=False, kind="stable")
    load, fold_of = np.zeros(n_folds), {}
    for g, n in sizes.items():
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += n
    return keys.map(fold_of).to_numpy()


def stage_cv():
    banner(f"STAGE 6/7  5-fold CV, recall at {100 * CONFIG['TARGET_FAR']:g}% "
           f"false acceptance  [{CONFIG['VARIANT']}]")

    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import roc_auc_score, average_precision_score

    manifest, X = load_model_frame()
    idx_pos = np.where((manifest["role"] == "train").values)[0]
    idx_neg = np.where((manifest["role"] == "cv").values)[0]
    print(f"  train positives {len(idx_pos)}, cv negatives {len(idx_neg)}")

    if len(idx_neg) == 0:
        raise SystemExit("No CV negatives - the crops stage produced nothing.")

    # One fold assignment shared by positives and negatives, grouped by
    # patient, duplicate cluster or face.
    groups = manifest["group_id"].values
    fold = assign_folds(np.concatenate([groups[idx_pos], groups[idx_neg]]),
                        CONFIG["N_FOLDS"], CONFIG["SEED"])
    fold_pos, fold_neg = fold[:len(idx_pos)], fold[len(idx_pos):]
    X_pos, X_neg = X[idx_pos], X[idx_neg]
    web_pos = ~np.isin(manifest["source"].values[idx_pos], ["smartom", "faces"])

    # Scaler and MI ranking depend only on the fold, so they are computed
    # once per fold rather than once per grid point.
    folds, t0 = [], time.time()
    for k in range(CONFIG["N_FOLDS"]):
        p_tr, p_va = fold_pos != k, fold_pos == k
        n_tr, n_va = fold_neg != k, fold_neg == k

        scaler = StandardScaler().fit(X_pos[p_tr])
        Xtr = scaler.transform(X_pos[p_tr])
        Xva = scaler.transform(X_pos[p_va])
        Xnv = scaler.transform(X_neg[n_va])
        Xnt = scaler.transform(X_neg[n_tr])

        # Features are ranked against the OTHER folds' negatives. Ranking on
        # Xnv - the negatives this fold is scored on - let feature selection
        # see its own validation set and inflated CV results.
        mi = mutual_info_classif(
            np.vstack([Xtr, Xnt]),
            np.concatenate([np.ones(len(Xtr)), np.zeros(len(Xnt))]),
            random_state=CONFIG["SEED"],
        )
        folds.append({"Xtr": Xtr, "Xva": Xva, "Xnv": Xnv, "web": web_pos[p_va],
                      "order": np.argsort(mi)[::-1]})
        print(f"    fold {k + 1}/{CONFIG['N_FOLDS']}: {int(p_va.sum())} positives, "
              f"{int(n_va.sum())} negatives held out", flush=True)

    print(f"  folds built in {time.time() - t0:.0f}s")

    grid = [(n, nu, g) for n in CONFIG["FEATURE_COUNTS"] if n <= X.shape[1]
            for nu in CONFIG["NU_GRID"] for g in CONFIG["GAMMA_GRID"]]
    far = CONFIG["TARGET_FAR"]

    results, t0 = [], time.time()
    for i, (n_feat, nu, gamma) in enumerate(grid, 1):
        per_fold = []

        for f in folds:
            top = f["order"][:n_feat]
            model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
            model.fit(f["Xtr"][:, top])

            s_tr = model.decision_function(f["Xtr"][:, top])
            s_va = model.decision_function(f["Xva"][:, top])
            s_nv = model.decision_function(f["Xnv"][:, top])

            # Threshold where TARGET_FAR of this fold's held-out negatives get
            # through. Recall is measured there, so configurations are compared
            # on how well they separate the classes, not on where nu happens
            # to put the model's own cut-off.
            t = np.quantile(s_nv, 1 - far)
            y = np.concatenate([np.ones(len(s_va)), np.zeros(len(s_nv))])
            s = np.concatenate([s_va, s_nv])
            per_fold.append({
                "recall_at_far": float((s_va > t).mean()),
                "train_recall_at_far": float((s_tr > t).mean()),
                "web_recall_at_far": (float((s_va[f["web"]] > t).mean())
                                      if f["web"].any() else np.nan),
                "far_realized": float((s_nv > t).mean()),
                "auc": roc_auc_score(y, s),
                "ap": average_precision_score(y, s),
            })

        fold_df = pd.DataFrame(per_fold)
        row = fold_df.mean().to_dict()
        row["sd_recall_at_far"] = float(fold_df["recall_at_far"].std())
        row.update({"n_features": n_feat, "nu": nu, "gamma": gamma})
        results.append(row)

        if i % 12 == 0 or i == len(grid):
            rate = (time.time() - t0) / i
            print(f"    {i}/{len(grid)}  eta {rate * (len(grid) - i):.0f}s",
                  flush=True)

    cv_df = pd.DataFrame(results)
    cv_df.to_csv(work(variant_file("cv_results.csv")), index=False)
    print(f"  {len(cv_df)} configs in {time.time() - t0:.0f}s")
    return cv_df


# ---------------------------------------------------------------------------
# Stage: eval
# ---------------------------------------------------------------------------

def stage_eval():
    banner(f"STAGE 7/7  final held-out evaluation  [{CONFIG['VARIANT']}]")

    import joblib
    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import mutual_info_classif

    manifest, X = load_model_frame()
    cv_df = pd.read_csv(work(variant_file("cv_results.csv")))
    far = CONFIG["TARGET_FAR"]

    # Rejection first: every configuration is held to the same false-
    # acceptance rate, and the one keeping the most genuine positives wins.
    # Average precision breaks ties.
    best = cv_df.sort_values(["recall_at_far", "ap"], ascending=False).iloc[0]

    gamma = best["gamma"]
    try:
        gamma = float(gamma)
    except (TypeError, ValueError):
        pass

    print(f"  selected: {int(best['n_features'])} features, nu={best['nu']}, "
          f"gamma={gamma}  (CV recall {best['recall_at_far']:.3f} at "
          f"{100 * far:g}% false acceptance)")

    train = (manifest["role"] == "train").values
    cvneg = (manifest["role"] == "cv").values
    test = (manifest["role"] == "test").values

    scaler = StandardScaler().fit(X[train])
    X_train = scaler.transform(X[train])
    X_neg = scaler.transform(X[cvneg])

    mi = mutual_info_classif(
        np.vstack([X_train, X_neg]),
        np.concatenate([np.ones(len(X_train)), np.zeros(len(X_neg))]),
        random_state=CONFIG["SEED"],
    )
    top = np.argsort(mi)[::-1][: int(best["n_features"])]

    model = OneClassSVM(kernel="rbf", nu=float(best["nu"]), gamma=gamma)
    model.fit(X_train[:, top])

    # Operating threshold, set on the CV negatives so TARGET_FAR of them are
    # accepted. Test negatives never influence it, so the test false-
    # acceptance rate below is an honest check on whether the target holds.
    threshold = float(np.quantile(model.decision_function(X_neg[:, top]), 1 - far))

    X_test = scaler.transform(X[test])[:, top]
    y_test = manifest.loc[test, "label"].values
    tiers = manifest.loc[test, "tier"].values
    sources = manifest.loc[test, "source"].values

    y_pred = (model.decision_function(X_test) > threshold).astype(int)
    metrics = scores_to_metrics(y_test, y_pred)
    train_recall = float((model.decision_function(X_train[:, top]) > threshold).mean())

    test_pos = pd.Series(sources[y_test == 1]).value_counts()
    composition = ", ".join(f"{s} {n}" for s, n in test_pos.items())

    report = pd.DataFrame([
        {"split": "train", "recall": train_recall, "specificity": np.nan,
         "far": np.nan, "note": "positives only"},
        {"split": "validation (5-fold)", "recall": best["recall_at_far"],
         "specificity": 1 - best["far_realized"], "far": best["far_realized"],
         "note": f"sd {best['sd_recall_at_far']:.3f}; AP {best['ap']:.3f}"},
        {"split": "test", "recall": metrics["recall"],
         "specificity": metrics["specificity"], "far": metrics["far"],
         "note": f"positives: {composition}"},
    ])

    print(f"\n  threshold {threshold:+.4f} (set on CV negatives)\n")
    print(report.to_string(index=False))

    print("\n  test recall by positive source:")
    for s in test_pos.index:
        sel = (y_test == 1) & (sources == s)
        print(f"    {s:14s} n={int(sel.sum()):5d}  recall {y_pred[sel].mean():.3f}")

    rows = []
    for tier in sorted(set(tiers[y_test == 0])):
        sel = (y_test == 0) & (tiers == tier)
        rejected = (y_pred[sel] == 0).mean()
        rows.append({"tier": tier, "n": int(sel.sum()),
                     "rejection_rate": rejected,
                     "false_acceptance": 1 - rejected})

    tier_df = pd.DataFrame(rows).sort_values("rejection_rate")
    print("\n  rejection by negative type:")
    print(tier_df.to_string(index=False))

    report.to_csv(work(variant_file("train_val_test.csv")), index=False)
    tier_df.to_csv(work(variant_file("rejection_by_tier.csv")), index=False)
    joblib.dump({"scaler": scaler, "feature_indices": top, "model": model,
                 "threshold": threshold, "target_far": far,
                 "backbone": CONFIG["BACKBONE"],
                 "variant": CONFIG["VARIANT"], "config": CONFIG,
                 "selected": {"n_features": int(best["n_features"]),
                              "nu": float(best["nu"]), "gamma": gamma}},
                work(variant_file("oral_gatekeeper_v2.joblib")))

    print("\n  saved to", CONFIG["WORK"])
    return report


# ---------------------------------------------------------------------------
# Environment check
# ---------------------------------------------------------------------------

def stage_check():
    banner("environment and data check")

    major, minor = sys.version_info.major, sys.version_info.minor
    print(f"Python {major}.{minor}")

    ok = True
    try:
        import mediapipe as mp
        usable = (hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"))
        if not usable:
            try:
                from mediapipe.tasks.python import vision  # noqa: F401
                usable = True
            except Exception:
                usable = False
        print(f"  mediapipe {getattr(mp, '__version__', '?')}: "
              f"{'usable' if usable else 'BROKEN - no working API'}")
        ok &= usable
    except Exception as exc:
        print(f"  mediapipe: MISSING ({type(exc).__name__})")
        ok = False

    if not ok:
        print()
        print("  Stages audit and crops need MediaPipe; the rest do not.")
        print("    pip install --upgrade mediapipe")

    for name in ("torch", "torchvision", "sklearn", "pandas", "PIL", "joblib"):
        try:
            mod = __import__(name)
            print(f"  {name} {getattr(mod, '__version__', '?')}")
        except Exception:
            print(f"  {name}: MISSING")

    print("\ndata:")
    counts = {
        "muhammadatef (train pos)": collect(CONFIG["MUHAMMADATEF_DIR"]),
        "zaidpy (TEST pos)": collect(CONFIG["ZAIDPY_DIR"]),
        "mendeley (train pos)": collect(CONFIG["MENDELEY_DIR"]),
        "smartom (train pos)": load_smartom(),
        "faces (negatives)": collect(CONFIG["FACE_DIR"]),
    }
    for name, paths in counts.items():
        print(f"  {name:26s} {len(paths):6d}")

    # The counts that identify these two datasets (1235 / 1700) came from a
    # loader that skipped .jfif, so the fingerprint has to skip it too - this
    # pipeline loads those 3 extra files quite happily.
    def fingerprint(paths):
        return sum(1 for p in paths if not p.lower().endswith(".jfif"))

    print()
    expected = {"muhammadatef (train pos)": 1235, "zaidpy (TEST pos)": 1700}
    for name, want in expected.items():
        got = fingerprint(counts[name])
        extra = len(counts[name]) - got
        if got == want:
            tail = f", plus {extra} .jfif" if extra else ""
            print(f"  identity OK: {name} = {got}{tail}")
        else:
            print(f"  WARNING {name}: fingerprint {got}, expected {want}.")
            print("    The two local folder names are swapped relative to")
            print("    their contents. Verify which is which - getting this")
            print("    wrong silently inverts train and test.")

    if not counts["faces (negatives)"]:
        print("\n  FACE_DIR is unset. Needed by the crops stage.")

    print("\ncached stages:")
    for stage, path in [
        ("dedup", "positives.csv"), ("crops", "negatives.csv"),
        ("manifest", "manifest.csv"), ("features", "features.npy"),
        ("cv", "cv_results.csv"), ("eval", "train_val_test.csv"),
    ]:
        print(f"  {stage:9s} {'done' if os.path.exists(work(path)) else '-'}")


# ---------------------------------------------------------------------------

CACHE = {
    "audit": "positive_audit.csv",
    "dedup": "positives.csv",
    "crops": "negatives.csv",
    "skin": "skin.csv",
    "manifest": "manifest.csv",
    "encode": "manifest.csv",
    "features": "features.npy",
    "cv": "cv_results.csv",
    "eval": "train_val_test.csv",
}

RUNNERS = {
    "audit": stage_audit, "dedup": stage_dedup,
    "crops": stage_crops, "skin": stage_skin, "manifest": stage_manifest,
    "encode": stage_encode, "features": stage_features,
    "cv": stage_cv, "eval": stage_eval,
}

# Settings each stage's output depends on. A cached output only counts as
# current if these match what it was built with - otherwise changing, say,
# ZAIDPY_TEST_FRACTION would silently reuse the old split.
STAGE_KEYS = {
    "audit": ["MUHAMMADATEF_DIR", "ZAIDPY_DIR", "MENDELEY_DIR", "SMARTOM_DIR",
              "CLOSED_MAX", "UNCLEAR_MAX"],
    "dedup": ["SMARTOM_DIR", "MUHAMMADATEF_DIR", "MENDELEY_DIR", "ZAIDPY_DIR",
              "SMARTOM_FILTER_CANDIDATES", "SMARTOM_DEDUP_BY_NAME",
              "DUP_HAMMING", "DUP_DIHEDRAL", "ZAIDPY_TEST_FRACTION",
              "SMARTOM_TEST_FRACTION", "SEED"],
    "crops": ["FACE_DIR", "CLOSED_MAX", "UNCLEAR_MAX", "CROP_MARGIN", "MIN_CROP_PX",
              "TARGET_FACES", "REGION_MARGIN", "OTHER_REGIONS",
              "OTHER_REGIONS_PER_FACE", "CROP_FORMAT", "SEED",
              "CELEBA_HQ_MAPPING", "CELEBA_IDENTITY"],
    "skin": ["SKIN_DIR", "SKIN_EXCLUDE_REGIONS"],
    "manifest": ["SEED", "SKIN_TEST_FRACTION"],
    "encode": ["IMG_SIZE", "REENCODE_QUALITY", "RESIZE_SHORT"],
    "features": ["IMG_SIZE", "BACKBONE"],
    "cv": ["FEATURE_COUNTS", "N_FOLDS", "NU_GRID", "GAMMA_GRID", "TARGET_FAR", "SEED"],
    "eval": ["TARGET_FAR", "SEED"],
}


# Bump a stage's number whenever its logic changes, so outputs built by the
# old code are not reused.
#   dedup 2   SMART-OM patients held out for testing
#   crops 2   lossless crop files
#   encode 2  shorter-side resize + centre crop instead of stretching
#   cv 3      shared grouped folds; recall at a fixed false-acceptance rate;
#             features ranked on the other folds' negatives
#   eval 2    threshold set on CV negatives at the target false-acceptance rate
#   manifest 2  PAD-UFES skin lesions added as negatives, split by patient
#   dedup 3   near-duplicates matched across the 8 flips and rotations
#   crops 3   face crops grouped by celebrity identity, not by file name
STAGE_CODE_VERSION = {"dedup": 3, "crops": 3, "manifest": 2, "encode": 2,
                      "cv": 3, "eval": 2}


def stage_signature(stage):
    payload = {k: CONFIG[k] for k in STAGE_KEYS.get(stage, [])}
    payload["_code_version"] = STAGE_CODE_VERSION.get(stage, 1)
    # cv and eval run once per model, often in a later invocation than the
    # stages feeding them, so the "an upstream stage re-ran" cascade can't
    # see a change - the mouthpos model once skipped as cached after skin
    # negatives were added. Fingerprint their actual inputs instead.
    if stage in ("cv", "eval") and os.path.exists(work("manifest.csv")):
        with open(work("manifest.csv"), "rb") as fh:
            payload["_manifest"] = hashlib.md5(fh.read()).hexdigest()
        if os.path.exists(work("features.npy")):
            payload["_features_bytes"] = os.path.getsize(work("features.npy"))
    return hashlib.md5(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def load_signatures():
    path = work("stage_signatures.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_signatures(sigs):
    with open(work("stage_signatures.json"), "w", encoding="utf-8") as fh:
        json.dump(sigs, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify environment and data paths, run nothing")
    ap.add_argument("--stage", choices=ALL_STAGES, help="run one stage only")
    ap.add_argument("--force", choices=ALL_STAGES, action="append", default=[],
                    help="re-run a stage even if cached")
    ap.add_argument("--variant", choices=list(VARIANTS), default="main",
                    help="main: mouth crops are negatives; mouthpos: they are positives")
    args = ap.parse_args()
    CONFIG["VARIANT"] = args.variant

    os.makedirs(CONFIG["WORK"], exist_ok=True)
    random.seed(CONFIG["SEED"])
    np.random.seed(CONFIG["SEED"])

    if args.check:
        stage_check()
        return

    todo = [args.stage] if args.stage else STAGES
    upstream_ran = False
    sigs = load_signatures()

    for stage in todo:
        # cv and eval produce a separate output per model; everything
        # upstream is shared by both.
        per_model = stage in ("cv", "eval")
        cache_name = variant_file(CACHE[stage]) if per_model else CACHE[stage]
        sig_key = stage + variant_suffix() if per_model else stage

        cached = os.path.exists(work(cache_name))
        # encode shares manifest.csv with the manifest stage, so it is only
        # skippable once the encoded column exists.
        if stage == "encode" and cached:
            cached = "encoded" in pd.read_csv(work("manifest.csv")).columns

        if cached and sigs.get(sig_key) != stage_signature(stage):
            print(f"[rerun] {stage} - settings changed since it was cached")
            cached = False

        # Once any stage re-runs, everything after it must too - otherwise a
        # later stage would quietly reuse outputs built from the old inputs.
        if (cached and stage not in args.force and not args.stage
                and not upstream_ran):
            print(f"[skip] {stage} - cached")
            continue

        RUNNERS[stage]()
        upstream_ran = True
        sigs[sig_key] = stage_signature(stage)
        save_signatures(sigs)

    banner("done")
    print(CONFIG["WORK"])


if __name__ == "__main__":
    main()
