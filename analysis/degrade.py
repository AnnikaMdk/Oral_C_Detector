"""
Image degradations for the robustness study.

Each takes and returns a 224x224 RGB PIL image (the model's input after the
standard shorter-side-256 + centre-crop-224 preprocessing) and ends with the
same JPEG q60 encode used by the original robustness check, so every image,
oral or not, leaves with an identical final compression step.

Groups:
  capture   - blur, motion blur, resolution, compression (the original four
              plus severity levels)
  exposure  - uniform darkening, low light with sensor noise, over-exposure
  uneven    - side gradient, torch-style spotlight, hard shadow
  colour    - light colour casts: warm bulb, fluorescent, cool white LED,
              daylight (neutral control), night
"""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SIZE = 224


def jpeg(im, quality=60):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _arr(im):
    return np.asarray(im, dtype=np.float32) / 255.0


def _img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))


def _rng(im):
    # Deterministic per image, so re-runs give identical noise.
    return np.random.default_rng(int(np.asarray(im, dtype=np.uint8)[::16, ::16].sum()) % (2**32))


def _noise(a, im, sigma):
    """Sensor noise: mostly luminance, a little colour, like a phone at high ISO."""
    rng = _rng(im)
    lum = rng.normal(0, sigma, a.shape[:2])[..., None]
    chroma = rng.normal(0, sigma * 0.35, a.shape)
    return a + lum + chroma


# ---- colour temperature ---------------------------------------------------

def kelvin_rgb(t):
    """Approximate RGB of a blackbody at t kelvin (Tanner Helland's fit), 0-1."""
    t = t / 100.0
    r = 1.0 if t <= 66 else min(1.0, 329.698727446 * (t - 60) ** -0.1332047592 / 255)
    if t <= 66:
        g = (99.4708025861 * np.log(t) - 161.1195681661) / 255
    else:
        g = 288.1221695283 * (t - 60) ** -0.0755148492 / 255
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else (138.5177312231 * np.log(t - 10) - 305.0447927307) / 255)
    return np.clip(np.array([r, g, b]), 0, 1)


def colour_cast(a, kelvin, strength=0.5, green=1.0):
    """Light at `kelvin` photographed with white balance fixed at daylight.

    `strength` 0.5 applies half the full shift: phones' auto white balance
    removes part of a cast but rarely all of it. Mean brightness is kept, so
    this tests colour alone.
    """
    gain = kelvin_rgb(kelvin) / kelvin_rgb(5500)
    gain = 1 + strength * (gain - 1)
    gain = gain * np.array([1.0, green, 1.0])
    out = a * gain
    return out * (a.mean() / max(out.mean(), 1e-6))


# ---- uneven light masks ------------------------------------------------------

_yy, _xx = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)


def _mask_gradient():
    return (1.15 - 0.8 * _xx)[..., None]                      # bright left, dark right


def _mask_spotlight():
    r = np.sqrt((_xx - 0.5) ** 2 + (_yy - 0.5) ** 2) / np.sqrt(0.5)
    return (1.1 - 0.8 * r ** 1.5)[..., None]                  # torch on the centre


def _mask_shadow():
    # Diagonal hard shadow over roughly the lower-right half, soft 10px edge.
    d = (_xx + _yy - 1.0) * SIZE / np.sqrt(2)
    return (1.0 - 0.6 / (1 + np.exp(-d / 3.0)))[..., None]


MASKS = {"gradient": _mask_gradient(), "spotlight": _mask_spotlight(), "shadow": _mask_shadow()}


def _motion_blur(im, length=9):
    a = _arr(im)
    k = length // 2
    pad = np.pad(a, ((0, 0), (k, k), (0, 0)), mode="edge")
    return _img(np.mean([pad[:, i:i + SIZE] for i in range(length)], axis=0))


# ---- the catalogue -----------------------------------------------------------

def _f(fn):
    return lambda im: jpeg(fn(im))


DEGRADATIONS = {
    # capture (jpeg_q30, blur_r2, half_res as in the original robustness check)
    "jpeg_q30": ("capture", "JPEG quality 30", lambda im: jpeg(im, 30)),
    "blur_r1": ("capture", "Gaussian blur, radius 1", _f(lambda im: im.filter(ImageFilter.GaussianBlur(1)))),
    "blur_r2": ("capture", "Gaussian blur, radius 2", _f(lambda im: im.filter(ImageFilter.GaussianBlur(2)))),
    "blur_r3": ("capture", "Gaussian blur, radius 3", _f(lambda im: im.filter(ImageFilter.GaussianBlur(3)))),
    "motion_blur": ("capture", "Horizontal motion blur, 9 px (shaky hand)", _f(_motion_blur)),
    "half_res": ("capture", "Half resolution (112 px, upscaled back)",
                 _f(lambda im: im.resize((112, 112), Image.BICUBIC).resize((SIZE, SIZE), Image.BICUBIC))),

    # exposure (dark_0.5 as in the original check)
    "dark_0.5": ("exposure", "Uniformly darker, 50% brightness", _f(lambda im: ImageEnhance.Brightness(im).enhance(0.5))),
    "dark_0.25": ("exposure", "Uniformly darker, 25% brightness", _f(lambda im: ImageEnhance.Brightness(im).enhance(0.25))),
    "low_light": ("exposure", "Low light: 30% brightness plus sensor noise",
                  _f(lambda im: _img(_noise(_arr(im) * 0.3, im, 0.03)))),
    "overexposed": ("exposure", "Over-exposed (harsh flash), 160% brightness",
                    _f(lambda im: ImageEnhance.Brightness(im).enhance(1.6))),

    # uneven lighting
    "uneven_gradient": ("uneven", "Uneven: bright left side fading to dark right",
                        _f(lambda im: _img(_arr(im) * MASKS["gradient"]))),
    "uneven_spotlight": ("uneven", "Uneven: torch-lit centre, dark edges",
                         _f(lambda im: _img(_arr(im) * MASKS["spotlight"]))),
    "uneven_shadow": ("uneven", "Uneven: hard diagonal shadow over half the image",
                      _f(lambda im: _img(_arr(im) * MASKS["shadow"]))),

    # light colour
    "daylight_5500K": ("colour", "Daylight 5500 K (neutral control: re-encode only)", _f(lambda im: im)),
    "cool_led_6500K": ("colour", "Cool white LED, 6500 K", _f(lambda im: _img(colour_cast(_arr(im), 6500, 1.0)))),
    "fluorescent_4000K": ("colour", "Fluorescent tube, 4000 K with green tint",
                          _f(lambda im: _img(colour_cast(_arr(im), 4000, 0.5, green=1.06)))),
    "warm_bulb_2700K": ("colour", "Warm tungsten bulb, 2700 K", _f(lambda im: _img(colour_cast(_arr(im), 2700, 0.5)))),
    "night_2700K_dim": ("colour", "Night indoors: warm 2700 K, 45% brightness, noise",
                        _f(lambda im: _img(_noise(colour_cast(_arr(im), 2700, 0.5) * 0.45, im, 0.02)))),
}

GROUPS = ["capture", "exposure", "uneven", "colour"]
