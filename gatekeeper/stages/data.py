"""Data preparation stages: audit -> dedup -> crops -> skin -> manifest -> encode.

Moved from pipeline/run_pipeline.py stages 1-5, preserving identical hashing,
splitting, cropping, and encoding logic to produce identical manifest.csv and encoded images.
"""

import hashlib
import json
import os
import random
import re
import shutil
import time
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from .. import config as C

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")

UPPER_INNER_LIP, LOWER_INNER_LIP = 13, 14
MOUTH_CORNER_L, MOUTH_CORNER_R = 61, 291
NOSE_TIP, CHIN, CHEEK_L, CHEEK_R = 1, 152, 234, 454
NOSE_BRIDGE, FOREHEAD, CHEEK_APPLE_L, CHEEK_APPLE_R = 6, 151, 50, 280
LIP_TOP, LIP_BOTTOM = 0, 17
SKIN_FACE_REGIONS = {"FACE", "NOSE", "EAR"}


def work(*parts):
    return C.work_path(*parts)


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70, flush=True)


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
    directory = C.SMARTOM_DIR
    if not directory or not os.path.isdir(directory):
        return []

    everything = collect(directory)
    for candidate in C.SMARTOM_FILTER_CANDIDATES:
        subset = [p for p in everything if candidate in p.lower()]
        if subset:
            print(f"  SMART-OM: filter '{candidate}' -> {len(subset)} of {len(everything)}")
            return subset

    if C.SMARTOM_DEDUP_BY_NAME:
        seen, subset = set(), []
        for p in everything:
            name = os.path.basename(p).lower()
            if name not in seen:
                seen.add(name)
                subset.append(p)
        print(f"  SMART-OM: de-duplicated by filename -> {len(subset)} of {len(everything)}")
        return subset

    return everything


_detect = None


def init_mediapipe():
    global _detect
    if _detect is not None:
        return

    try:
        import mediapipe as mp
    except Exception as exc:
        raise SystemExit(f"MediaPipe unavailable ({type(exc).__name__}).\n  pip install mediapipe")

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
            os.makedirs(C.WORK, exist_ok=True)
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
    if openness <= C.CLOSED_MAX:
        return "closed"
    if openness <= C.UNCLEAR_MAX:
        return "unclear"
    return "open"


def smartom_patient(path):
    name = os.path.basename(path)
    m = re.match(r"\s*(SMITA\d+)", name, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"\s*(\d+)\s*-", name)
    if m:
        return m.group(1)
    m = re.match(r"\s*Ca\s*(\d+)", name, re.IGNORECASE)
    if m:
        return f"CA{m.group(1)}"
    m = re.match(r"\s*(\d+)\.\w+$", name)
    return f"IMG{m.group(1)}" if m else None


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
    with Image.open(path) as im:
        grey = im.convert("L")
        return np.stack([_dhash_of(fn(grey)) for _, fn in DIHEDRAL])


def split_positives(df, seed):
    rng = np.random.default_rng(seed)
    test_clusters = set()

    zaid = df[df["source"] == "zaidpy"].drop_duplicates("cluster").copy()
    zaid["stratum"] = [("2.0" if "2.0" in p else "orig") + "/" + c
                       for p, c in zip(zaid["path"], zaid["category"])]
    for _, g in zaid.groupby("stratum"):
        k = int(round(len(g) * C.ZAIDPY_TEST_FRACTION))
        test_clusters.update(
            int(c) for c in rng.choice(g["cluster"].values, size=k, replace=False))

    sm_all = df[df["source"] == "smartom"]
    test_patients = set()
    if len(sm_all):
        worst = sm_all.groupby("group_id")["category"].max()
        for _, pats in worst.groupby(worst):
            ids = sorted(pats.index)
            k = int(round(len(ids) * C.SMARTOM_TEST_FRACTION))
            if k:
                test_patients.update(rng.choice(ids, size=k, replace=False).tolist())
        test_clusters.update(
            int(c) for c in sm_all.loc[sm_all["group_id"].isin(test_patients), "cluster"])

    in_test = df["cluster"].isin(test_clusters)
    test = (df[in_test & df["source"].isin(["zaidpy", "smartom"])]
            .drop_duplicates("cluster").assign(role="test"))
    train = df[~in_test].drop_duplicates("cluster").assign(role="train")
    return train, test, test_clusters, test_patients


def stage_audit():
    banner("AUDIT (informational)")
    init_mediapipe()

    sources = [
        (collect(C.MUHAMMADATEF_DIR), "muhammadatef", "train_positive"),
        (load_smartom(), "smartom", "train_positive"),
        (collect(C.MENDELEY_DIR), "mendeley", "train_positive"),
        (collect(C.ZAIDPY_DIR), "zaidpy", "test_positive"),
    ]

    rows = []
    for paths, source, role in sources:
        if not paths:
            continue
        for i, path in enumerate(paths):
            try:
                rgb = load_rgb(path)
            except Exception:
                rows.append({"path": path, "source": source, "role": role,
                             "verdict": "unreadable", "action": "drop", "openness": np.nan})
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

    df = pd.DataFrame(rows)
    df.to_csv(work("positive_audit.csv"), index=False)
    return df


def stage_dedup():
    banner("STAGE: dedup")
    rows = []
    for source, paths in [
        ("smartom", load_smartom()),
        ("muhammadatef", collect(C.MUHAMMADATEF_DIR)),
        ("mendeley", collect(C.MENDELEY_DIR)),
        ("zaidpy", collect(C.ZAIDPY_DIR)),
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

    prev = None
    if os.path.exists(work("positive_files.csv")):
        prev = pd.read_csv(work("positive_files.csv"))

    if (prev is not None and "dup_hamming" in prev.columns
            and (prev["dup_hamming"] == C.DUP_HAMMING).all()
            and "dup_dihedral" in prev.columns
            and (prev["dup_dihedral"] == C.DUP_DIHEDRAL).all()
            and set(prev["path"]) == set(df["path"])):
        df["cluster"] = df["path"].map(prev.set_index("path")["cluster"]).astype(int)
        print(f"  reused clusters for {len(df)} images")
    else:
        dihedral = bool(C.DUP_DIHEDRAL)
        bits, readable = [], []
        for p in df["path"]:
            try:
                bits.append(dihedral_hashes(p) if dihedral else dhash_bits(p)[None, :])
                readable.append(True)
            except Exception:
                readable.append(False)
        readable = np.array(readable)
        df = df[readable].reset_index(drop=True)
        V = np.array(bits, dtype=np.float32)
        B = np.ascontiguousarray(V[:, 0])

        parent = np.arange(len(df))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ones = B.sum(1)
        for ti in range(V.shape[1]):
            A = np.ascontiguousarray(V[:, ti])
            for start in range(0, len(df), 1024):
                block = A[start:start + 1024]
                dist = block.sum(1)[:, None] + ones[None, :] - 2 * (block @ B.T)
                for i, j in zip(*np.where(dist <= C.DUP_HAMMING)):
                    i += start
                    if i == j or (ti == 0 and j < i):
                        continue
                    a, b = find(i), find(j)
                    if a != b:
                        parent[a] = b

        df["cluster"] = [int(find(i)) for i in range(len(df))]

    def group_of(row):
        if row["source"] == "smartom":
            pid = smartom_patient(row["path"])
            if pid:
                return f"smartom:{pid}"
        return f"cluster:{row['cluster']}"

    df["group_id"] = df.apply(group_of, axis=1)
    train, test, test_clusters, test_patients = split_positives(df, C.SEED)

    overlap = set(train["cluster"]) & set(test["cluster"])
    if overlap:
        raise SystemExit(f"{len(overlap)} clusters in both train and test - aborting")

    positives = pd.concat([train, test], ignore_index=True)
    df["dup_hamming"] = C.DUP_HAMMING
    df["dup_dihedral"] = C.DUP_DIHEDRAL
    df.to_csv(work("positive_files.csv"), index=False)
    positives.to_csv(work("positives.csv"), index=False)
    return positives


def _read_hq_mapping(path):
    name = "CelebA-HQ-to-CelebA-mapping.txt"
    if path.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            member = next((m for m in z.namelist() if os.path.basename(m) == name), None)
            if member is None:
                return None
            text = z.read(member).decode("utf-8", "replace")
    else:
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()

    out = {}
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3:
            out[parts[0]] = parts[-1]
    return out or None


def celeba_identity_map():
    mapping = _read_hq_mapping(C.CELEBA_HQ_MAPPING)
    if not mapping:
        return {}
    ident_path = C.CELEBA_IDENTITY
    if not os.path.isfile(ident_path):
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
    return out


def square_box(centre, half, w, h):
    cx, cy = centre
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = int(round(cx + half)), int(round(cy + half))
    return None if (x0 < 0 or y0 < 0 or x1 > w or y1 > h) else (x0, y0, x1, y1)


def region_centre(pts, region):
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
    sample = paths[:n]
    crop_px, sizes = [], []
    for path in sample:
        try:
            rgb = load_rgb(path)
        except Exception:
            continue
        sizes.append(min(rgb.shape[:2]))
        found, pts, _ = face_geometry(rgb)
        if not found:
            continue
        width = np.linalg.norm(pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R])
        crop_px.append(width * C.CROP_MARGIN)
    if not crop_px:
        return 0.0
    arr = np.array(crop_px)
    return float((arr >= C.MIN_CROP_PX).mean())


def stage_crops():
    banner("STAGE: crops")
    init_mediapipe()

    faces = collect(C.FACE_DIR)
    if not faces:
        raise SystemExit(f"No face images found at {C.FACE_DIR}.")

    random.Random(C.SEED).shuffle(faces)
    faces = faces[: C.TARGET_FACES]
    identity = celeba_identity_map()
    out_dir = work("negatives")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for i, path in enumerate(faces):
        try:
            rgb = load_rgb(path)
        except Exception:
            continue

        h, w = rgb.shape[:2]
        found, pts, openness = face_geometry(rgb)
        if not found:
            continue

        band = openness_band(openness)
        if band in ("open", "degenerate"):
            continue

        stem = os.path.splitext(os.path.basename(path))[0]
        group_id = identity.get(stem, f"img:{stem}")
        centre = (pts[MOUTH_CORNER_L] + pts[MOUTH_CORNER_R]) / 2
        mouth_width = np.linalg.norm(pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R])
        half = mouth_width * C.CROP_MARGIN / 2

        if 2 * half < C.MIN_CROP_PX:
            continue

        jobs = [("mouth_" + band, centre, half)]
        region_half = mouth_width * C.REGION_MARGIN / 2
        picker = random.Random(zlib.crc32(stem.encode("utf-8")))
        for region in picker.sample(C.OTHER_REGIONS, C.OTHER_REGIONS_PER_FACE):
            jobs.append((region, region_centre(pts, region), region_half))

        mouth_pts = [pts[MOUTH_CORNER_L], pts[MOUTH_CORNER_R],
                     pts[LIP_TOP], pts[LIP_BOTTOM]]

        for tier, c, hh in jobs:
            if 2 * hh < C.MIN_CROP_PX:
                continue
            box = square_box(c, hh, w, h)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            if not tier.startswith("mouth_") and any(
                    x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in mouth_pts):
                continue
            dest = os.path.join(out_dir, f"{stem}__{tier}.{C.CROP_FORMAT}")
            Image.fromarray(rgb[y0:y1, x0:x1]).save(dest)
            rows.append({"path": dest, "tier": tier, "group_id": group_id,
                         "face_file": stem, "openness": openness})

    df = pd.DataFrame(rows)
    df.to_csv(work("negatives.csv"), index=False)
    return df


def stage_skin():
    banner("STAGE: skin")
    columns = ["path", "tier", "group_id", "region", "diagnostic"]
    directory = C.SKIN_DIR
    meta_path = None
    if directory and os.path.isdir(directory):
        for root, _, files in os.walk(directory):
            if "metadata.csv" in files:
                meta_path = os.path.join(root, "metadata.csv")
                break

    if meta_path is None:
        pd.DataFrame(columns=columns).to_csv(work("skin.csv"), index=False)
        return

    md = pd.read_csv(meta_path)
    by_name = {os.path.basename(p): p for p in collect(directory)}
    md["path"] = md["img_id"].map(by_name)
    region = md["region"].astype(str).str.upper()
    excluded = region.isin([r.upper() for r in C.SKIN_EXCLUDE_REGIONS])
    keep = ~excluded & md["path"].notna()

    skin = md[keep].copy()
    skin["tier"] = np.where(region[keep].isin(SKIN_FACE_REGIONS), "skin_face", "skin_body")
    skin["group_id"] = "skin:" + skin["patient_id"].astype(str)
    skin[columns].to_csv(work("skin.csv"), index=False)
    return skin


def negative_records(neg_df, skin, seed):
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
        n_cv = int(round(len(patients) * (1 - C.SKIN_TEST_FRACTION)))
        cv_patients = set(patients[:n_cv])
        for _, row in skin.iterrows():
            records.append({
                "path": row["path"], "label": 0,
                "role": "cv" if str(row["group_id"]) in cv_patients else "test",
                "tier": row["tier"], "source": "pad_ufes",
                "group_id": row["group_id"],
            })
    return records


def stage_manifest():
    banner("STAGE: manifest")
    pos_df = pd.read_csv(work("positives.csv"))
    neg_df = pd.read_csv(work("negatives.csv"))

    records = []
    for _, row in pos_df.iterrows():
        records.append({
            "path": row["path"], "label": 1, "role": row["role"],
            "tier": "oral", "source": row["source"],
            "group_id": row["group_id"],
        })

    skin = pd.read_csv(work("skin.csv")) if os.path.exists(work("skin.csv")) else None
    records.extend(negative_records(neg_df, skin, C.SEED))

    manifest = pd.DataFrame(records)
    manifest.to_csv(work("manifest.csv"), index=False)
    return manifest


def shorter_side_center_crop(im, short, size):
    w, h = im.size
    scale = short / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((new_w, new_h), Image.BICUBIC)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    return im.crop((left, top, left + size, top + size))


def stage_encode():
    banner("STAGE: encode")
    manifest = pd.read_csv(work("manifest.csv"))
    enc_dir = work("encoded")
    os.makedirs(enc_dir, exist_ok=True)
    size = C.IMG_SIZE
    recipe = f"short{C.RESIZE_SHORT}-crop{size}-q{C.REENCODE_QUALITY}"

    encoded = []
    for i, row in enumerate(manifest.itertuples()):
        key = hashlib.md5(f"{row.path}|{recipe}".encode("utf-8")).hexdigest()
        dest = os.path.join(enc_dir, f"{key}.jpg")
        if not os.path.exists(dest):
            try:
                with Image.open(row.path) as im:
                    im = shorter_side_center_crop(im.convert("RGB"), C.RESIZE_SHORT, size)
                    im.save(dest, "JPEG", quality=C.REENCODE_QUALITY)
            except Exception:
                dest = None
        encoded.append(dest)

    manifest["encoded"] = encoded
    manifest = manifest[manifest["encoded"].notna()].reset_index(drop=True)
    manifest.to_csv(work("manifest.csv"), index=False)
    return manifest

