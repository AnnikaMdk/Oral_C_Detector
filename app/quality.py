"""
Photo-quality check, run on the 224x224 model input before classification.

Three measurements:
  brightness  95th-percentile luminance (0-1). Mean brightness would flag good
              intraoral photos, which often have a dark throat or background.
  noise       Immerkaer's noise estimate divided by mean luminance: sensor
              noise matters more the darker the photo is.
  sharpness   Laplacian variance of a half-size grey copy, divided by its mean
              squared. Halving first means noise is not mistaken for detail;
              the division means a darker (lower-contrast) photo is not
              mistaken for a blurry one.

Cut-offs are calibrated on the training oral photos by analysis/calibrate_app.py
and stored in model/app_config.json.
"""

import numpy as np
from PIL import Image

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def _conv3(g, k):
    h, w = g.shape
    out = np.zeros((h - 2, w - 2), np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * g[dy:dy + h - 2, dx:dx + w - 2]
    return out


def measure(im):
    """224x224 RGB PIL image -> dict of quality measurements."""
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    h, w = g.shape
    sigma = np.sqrt(np.pi / 2) * np.abs(_conv3(g, _IMMERKAER)).sum() / (6 * (w - 2) * (h - 2))
    small = np.asarray(im.convert("L").resize((w // 2, h // 2), Image.BILINEAR), dtype=np.float32) / 255.0
    lap = (-4 * small[1:-1, 1:-1] + small[:-2, 1:-1] + small[2:, 1:-1] + small[1:-1, :-2] + small[1:-1, 2:])
    return {
        "brightness": float(np.percentile(g, 95)),
        "noise": float(sigma / max(g.mean(), 1e-3)),
        "sharpness": float(lap.var() / max(small.mean(), 1e-3) ** 2 * 1e3),
    }


MESSAGES = {
    "too_dark": "The photo is too dark. Use more light (turn on the flash or face a window) and retake it.",
    "too_noisy": "The photo is grainy, usually from low light. Add light and retake it.",
    "too_blurry": "The photo is blurry. Hold the phone steady, tap to focus on the mouth and retake it.",
}


def check(im, limits):
    """Returns (ok, issues, measurements). `limits` comes from app_config.json."""
    q = measure(im)
    issues = []
    if q["brightness"] < limits["min_brightness"]:
        issues.append("too_dark")
    if q["noise"] > limits["max_noise"]:
        issues.append("too_noisy")
    if q["sharpness"] < limits["min_sharpness"]:
        issues.append("too_blurry")
    return not issues, issues, q
