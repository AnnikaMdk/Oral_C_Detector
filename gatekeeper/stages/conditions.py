"""Condition and augmentation transformations.

Unified make(image, condition, key=None) for all test conditions and training augmentations:
clean, jpeg_q60_resave, blur_r2, motion_9px, half_res, dark_0.5, dark_0.25, lol_dim, lol_auto,
plus training augmentations augment_v2 and augment_v3.
"""

import hashlib
import io
import os
import sys
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .. import config as C

# Add app and analysis paths for quality and simulation modules
sys.path.insert(0, os.path.join(C.REPO, "app"))
sys.path.insert(0, os.path.join(C.REPO, "analysis"))
import quality  # noqa: E402
from predictor import shorter_side_center_crop  # noqa: E402


def jpeg(im, q=C.APP_JPEG_Q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def crop224(path, exif=False):
    """Load image and prepare standard 224x224 crop."""
    with Image.open(path) as im:
        if exif:
            im = ImageOps.exif_transpose(im)
        return shorter_side_center_crop(im.convert("RGB"), C.RESIZE_SHORT, C.IMG_SIZE)


_LOL = None


def _get_lol():
    global _LOL
    if _LOL is None:
        import lol_sim
        z = np.load(lol_sim.PROFILES)
        _LOL = (lol_sim, lol_sim.load_profiles(), lol_sim.usable(z))
    return _LOL


def motion_blur(im, length=9):
    a = np.asarray(im, dtype=np.float32)
    k = length // 2
    pad = np.pad(a, ((0, 0), (k, k), (0, 0)), mode="edge")
    out = np.mean([pad[:, i:i + a.shape[1]] for i in range(length)], axis=0)
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))


def scale_brightness(im, factor):
    a = np.asarray(im, dtype=np.float32) * factor
    return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))


def lol_condition(im, key, autoexpose=False):
    sim, profs, keep = _get_lol()
    rng = np.random.default_rng(seed_of("lol", key))
    j = int(keep[rng.integers(len(keep))])
    return sim.simulate(im, profs[j], rng, jpeg_q=None, autoexpose=autoexpose), j


def make(im224, condition, key=None):
    """Applies a condition or degradation to a 224x224 PIL image.

    Returns:
      transformed_image (PIL.Image), info (dict)
    """
    info = {}
    if condition in ("clean", "jpeg_q60_resave"):
        out = im224
    elif condition == "blur_r2":
        out = im224.filter(ImageFilter.GaussianBlur(2))
    elif condition == "motion_9px":
        out = motion_blur(im224, 9)
    elif condition == "half_res":
        out = im224.resize((112, 112), Image.BICUBIC).resize((C.IMG_SIZE, C.IMG_SIZE), Image.BICUBIC)
    elif condition.startswith("dark_"):
        factor = float(condition.split("_")[1])
        out = scale_brightness(im224, factor)
    elif condition in ("lol_dim", "lol_auto"):
        auto = (condition == "lol_auto")
        out, info["lol_profile"] = lol_condition(im224, key or "key", autoexpose=auto)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    out = jpeg(out, C.APP_JPEG_Q)
    if condition == "jpeg_q60_resave":
        out = jpeg(out, 60)
    return out, info


# ---- Colour temperature & Lighting augmentations for training ----

def kelvin_rgb(t):
    t = t / 100.0
    r = 1.0 if t <= 66 else min(1.0, 329.698727446 * (t - 60) ** -0.1332047592 / 255)
    if t <= 66:
        g = (99.4708025861 * np.log(t) - 161.1195681661) / 255
    else:
        g = 288.1221695283 * (t - 60) ** -0.0755148492 / 255
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else (138.5177312231 * np.log(t - 10) - 305.0447927307) / 255)
    return np.clip(np.array([r, g, b]), 0, 1)


def colour_cast(a, kelvin, strength=0.5, green=1.0):
    gain = kelvin_rgb(kelvin) / kelvin_rgb(5500)
    gain = 1 + strength * (gain - 1)
    gain = gain * np.array([1.0, green, 1.0])
    out = a * gain
    mean_in = np.mean(a * np.array([0.299, 0.587, 0.114]))
    mean_out = np.mean(out * np.array([0.299, 0.587, 0.114]))
    return np.clip(out * (mean_in / max(mean_out, 1e-6)), 0, 1)


_yy, _xx = np.mgrid[0:C.IMG_SIZE, 0:C.IMG_SIZE] / (C.IMG_SIZE - 1)


def augment_v2(im, seed):
    rng = np.random.default_rng(seed)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = colour_cast(a, float(rng.uniform(2400, 8000)), float(rng.uniform(0.3, 1.0)))
    b = float(rng.uniform(0.15, 0.5)) if rng.random() < 0.5 else float(rng.uniform(0.5, 1.25))
    a = a * b

    if rng.random() < 0.5:
        if rng.random() < 0.5:
            ang = rng.uniform(0, 2 * np.pi)
            d = (np.cos(ang) * (_xx - .5) + np.sin(ang) * (_yy - .5)) / 0.7071
            mask = 1 + rng.uniform(0.3, 0.7) * d
        else:
            cx, cy = rng.uniform(0.25, 0.75, 2)
            r = np.sqrt((_xx - cx) ** 2 + (_yy - cy) ** 2) / 0.7071
            mask = 1.1 - rng.uniform(0.4, 0.8) * r ** 1.5
        a = a * np.clip(mask, 0.15, 1.4)[..., None]

    sigma = 0.005 + 0.04 * max(0.0, 0.6 - b)
    a = a + rng.normal(0, sigma, a.shape[:2])[..., None] + rng.normal(0, sigma * .35, a.shape)

    out = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
    if rng.random() < 0.3:
        out = out.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.2))))
    return jpeg(out, int(rng.integers(50, 91)))

