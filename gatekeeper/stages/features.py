"""Feature extraction and unified cache management.

Extracts and manages the single 768-dim (DINOv2-small CLS + mean patch) representation,
and optional ConvNeXt comparator. Reuses the unified cache directory.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from .. import config as C
from . import conditions as COND

DIMS = {"dino": C.FEATURE_DIM, "convnext": C.CONVNEXT_DIM}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_BB = {}


def get_backbone(name="dino"):
    if name not in _BB:
        import torch
        torch.set_num_threads(C.THREADS)
        if name == "dino":
            from transformers import AutoModel
            m = AutoModel.from_pretrained("facebook/dinov2-small").eval()

            def f(x):
                h = m(pixel_values=x).last_hidden_state
                return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        elif name == "convnext":
            from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
            m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            m.classifier[2] = torch.nn.Identity()
            m.eval()
            f = m
        else:
            raise ValueError(f"Unknown backbone: {name}")
        _BB[name] = f
    return _BB[name]


def embed(name, images, batch_size=32):
    import torch
    f = get_backbone(name)
    outputs = []
    with torch.inference_mode():
        for s in range(0, len(images), batch_size):
            batch = images[s:s + batch_size]
            x = np.stack([(np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD for im in batch])
            tensor = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
            outputs.append(f(tensor).float().numpy())
    return np.vstack(outputs) if outputs else np.zeros((0, DIMS[name]), dtype=np.float32)


def get_image_sets(quick=0):
    manifest_path = C.work_path("manifest.csv")
    m = pd.read_csv(manifest_path)
    m = m.assign(key=m["path"], group=m["group_id"].astype(str), exif=False)
    cols = ["key", "path", "label", "tier", "source", "group", "exif", "encoded"]
    sets = {
        "test": m[m.role == "test"][cols].reset_index(drop=True),
        "cv_nonoral": m[(m.role == "cv") & (m.label == 0)][cols].reset_index(drop=True),
        "train_oral": m[m.role == "train"][cols].reset_index(drop=True),
    }

    gen_labels = os.path.join(C.GENERATED_DIR, "labels.csv")
    if os.path.exists(gen_labels):
        lab = pd.read_csv(gen_labels)
        sets["generated"] = pd.DataFrame({
            "key": lab.file,
            "path": [os.path.join(C.GENERATED_DIR, f) for f in lab.file],
            "label": (lab.label == "oral").astype(int),
            "tier": np.where(lab.label == "oral", "oral", "generated_non_oral"),
            "source": "generated",
            "group": lab.file,
            "exif": True,
            "encoded": ""
        }).reset_index(drop=True)

    if quick:
        rng = np.random.default_rng(C.SEED)
        for k in ["test", "cv_nonoral", "train_oral"]:
            d = sets[k]
            parts = [g.iloc[np.sort(rng.choice(len(g), min(quick, len(g)), replace=False))]
                     for _, g in d.groupby("label")]
            sets[k] = pd.concat(parts).reset_index(drop=True)

    return sets


def cache_file_path(set_name, cond, norm="none", backbone=None):
    fname = f"{norm}_{backbone}.npy" if backbone else f"{norm}_quality.csv"
    return C.cache_path(set_name, cond, fname)


def load_features(set_name, cond, norm="none", backbone="dino"):
    p = cache_file_path(set_name, cond, norm=norm, backbone=backbone)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Cached features not found: {p}")
    return np.load(p).astype(np.float64)


def load_quality(set_name, cond, norm="none"):
    p = cache_file_path(set_name, cond, norm=norm, backbone=None)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Cached quality file not found: {p}")
    return pd.read_csv(p)


def is_cached(set_name, cond, spec):
    for norm, backbones in spec.items():
        if not os.path.exists(cache_file_path(set_name, cond, norm=norm, backbone=None)):
            return False
        for bb in backbones:
            if not os.path.exists(cache_file_path(set_name, cond, norm=norm, backbone=bb)):
                return False
    return True


def verify_clean(sets, n=64):
    """Verify clean pipeline transformation reproduces encoded images with difference 0."""
    d = sets["test"].head(n)
    diff = 0
    for r in d.itertuples():
        im224 = COND.crop224(r.path, exif=r.exif)
        clean_im, _ = COND.make(im224, "clean", r.key)
        a = np.asarray(clean_im, dtype=np.int16)
        b = np.asarray(Image.open(r.encoded).convert("RGB"), dtype=np.int16)
        diff = max(diff, int(np.abs(a - b).max()))
    return diff

