"""
Image side of the unified run: the app's model input, the test conditions
applied to it, and the normalizations tried before the model.
"""

import hashlib
import io
import os
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import config as C

sys.path.insert(0, os.path.join(C.REPO, "analysis"))
sys.path.insert(0, os.path.join(C.REPO, "app"))
sys.path.insert(0, os.path.join(C.REPO, "pipeline"))
import quality                                  # noqa: E402  app/quality.py, unchanged
from predictor import shorter_side_center_crop  # noqa: E402  same function as the pipeline's


def jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---- the crop the app makes, before its JPEG step -----------------------------

def crop224(path, exif=False):
    """Original file -> 224x224 crop, exactly as stage_encode made the training
    inputs (no EXIF rotation there; the generated images go through the app's
    path, which rotates)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im) if exif else im
        return shorter_side_center_crop(im.convert("RGB"), C.RESIZE_SHORT, C.SIZE)


# ---- conditions ----------------------------------------------------------------

_LOL = None


def _lol():
    global _LOL
    if _LOL is None:
        import lol_sim
        z = np.load(lol_sim.PROFILES)
        _LOL = (lol_sim, lol_sim.load_profiles(), lol_sim.usable(z))
    return _LOL


def _motion(im, length=9):
    a = np.asarray(im, dtype=np.float32)
    k = length // 2
    pad = np.pad(a, ((0, 0), (k, k), (0, 0)), mode="edge")
    out = np.mean([pad[:, i:i + a.shape[1]] for i in range(length)], axis=0)
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))


def _scale(im, f):
    a = np.asarray(im, dtype=np.float32) * f
    return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))


def _lol_cond(im, key, autoexpose):
    sim, profs, keep = _lol()
    rng = np.random.default_rng(seed_of("lol", key))      # same profile for dim and auto of one photo
    j = int(keep[rng.integers(len(keep))])
    return sim.simulate(im, profs[j], rng, jpeg_q=None, autoexpose=autoexpose), j


def apply_condition(im224, cond, key):
    """224 crop -> (final model input after the app's JPEG step, extra info)."""
    info = {}
    if cond in ("clean", "jpeg_q60_resave"):
        out = im224
    elif cond == "blur_r2":
        out = im224.filter(ImageFilter.GaussianBlur(2))
    elif cond == "motion_9px":
        out = _motion(im224)
    elif cond == "half_res":
        out = im224.resize((112, 112), Image.BICUBIC).resize((C.SIZE, C.SIZE), Image.BICUBIC)
    elif cond.startswith("dark_"):
        out = _scale(im224, float(cond.split("_")[1]))
    elif cond in ("lol_dim", "lol_auto"):
        out, info["lol_profile"] = _lol_cond(im224, key, cond == "lol_auto")
    else:
        raise ValueError(cond)
    out = jpeg(out, C.APP_JPEG_Q)
    if cond == "jpeg_q60_resave":
        out = jpeg(out, 60)
    return out, info


# ---- normalizations --------------------------------------------------------------

def build_templates(images):
    """Training-oral template: average per-channel histogram and Lab statistics."""
    import cv2
    hist = np.zeros((3, 256))
    lab_m, lab_s = [], []
    for im in images:
        a = np.asarray(im)
        for c in range(3):
            hist[c] += np.bincount(a[..., c].ravel(), minlength=256)
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
        lab_m.append(lab.mean(0))
        lab_s.append(lab.std(0))
    cdf = np.cumsum(hist, 1)
    return {"cdf": cdf / cdf[:, -1:], "lab_mean": np.mean(lab_m, 0), "lab_std": np.mean(lab_s, 0)}


def normalize(im, norm, t, min_brightness):
    """Model input -> normalized model input. Returns (image, image the quality
    check should see). Histogram / Reinhard are a pre-model step, so the check
    still sees the photo as taken; the gain is Niharika's normalization-study design, where
    the corrected photo goes through the unchanged check."""
    if norm == "none":
        return im, im
    a = np.asarray(im)
    if norm == "hist":
        out = np.empty_like(a)
        for c in range(3):
            h = np.bincount(a[..., c].ravel(), minlength=256).astype(np.float64)
            lut = np.interp(np.cumsum(h) / h.sum(), t["cdf"][c], np.arange(256))
            out[..., c] = np.clip(np.round(lut), 0, 255).astype(np.uint8)[a[..., c]]
        return Image.fromarray(out), im
    if norm == "reinhard":
        import cv2
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float64)
        m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0)
        lab = (lab - m) / np.maximum(s, 1e-3) * t["lab_std"] + t["lab_mean"]
        return Image.fromarray(cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)), im
    if norm == "gain":
        b = quality.measure(im)["brightness"]
        if b >= min_brightness:
            return im, im
        out = _scale(im, C.GAIN_TARGET / max(b, 1e-3))
        return out, out
    raise ValueError(norm)
