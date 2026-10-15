r"""
Physically-based low-light capture simulation.

The v1 low-light degradation was `srgb * 0.3` plus Gaussian noise of a fixed
standard deviation. Three things in that are wrong, and together they are why
the result reads as film grain laid over a too-dark picture rather than as a
photograph taken in a dim room:

  1. It scales the *gamma-encoded* value. Light adds up linearly, sRGB values
     do not. Multiplying the encoded value by 0.3 removes about 3.9 stops of
     light (0.3 ** 2.2 = 0.067), not the 1.7 stops it looks like, so the image
     is far darker than the dim scene it claims to be.
  2. The noise has the same standard deviation everywhere. Real sensor noise
     is dominated by photon shot noise, whose variance grows with the signal:
     highlights carry more absolute noise and less relative noise, shadows the
     reverse. Constant-sigma noise is the definition of grain.
  3. There is no auto-exposure. A phone in a dim room does not hand back a
     dark picture; it raises ISO and lengthens the shutter and hands back a
     roughly correctly exposed picture that is noisy, smeared by hand-shake,
     flattened by denoising and off in colour. "Dark" and "dim" are different
     degradations, and only the second is what a user actually produces.

What this module does instead, in capture order:

    sRGB -> linear
    tint by the light source                       (warm bulbs are not white)
    illumination falloff                           (torch / close-up vignette)
    hand-shake blur                                (long shutter, optical)
    -> electrons: e = L * 2**ev * Q_sat
    Poisson(e) + N(0, read_e)                      (shot noise + read noise)
    black level clamp, back to normalised linear
    auto-exposure gain g (<= g_max)
    spatial correlation of the noise               (demosaic + downscale)
    white-balance correction                       (amplifies the dim channel
                                                    and its noise with it)
    linear -> sRGB
    ISP denoise + sharpen                          (the "watercolour" look)
    JPEG

Noise model
-----------
With `L` the scene linear value (1.0 = saturation at correct exposure), `ev`
the exposure deficit in stops (negative = dim), `Q_sat` the electrons at
saturation and `g = 2**-ev` the gain that restores brightness, the output
value `y` has

    E[y]   = L
    Var[y] = L * 2**-ev / Q_sat  +  (2**-ev * read_e / Q_sat) ** 2
             \__ photon shot noise __/   \__ read noise __/

so every stop of underexposure doubles the shot-noise variance. Both terms
are measurable from a real photograph (see calibrate_lowlight.py), which is
how Q_SAT and READ_E below should eventually be set rather than assumed.

Q_SAT is an *effective* electron count at the 224x224 working resolution, not
the physical full-well of one sensor pixel: resizing a 12 MP frame down to
224 px averages many pixels together and cuts the noise accordingly. The
default is the physical full-well of a typical ~1.4 um phone pixel (~6000 e-)
scaled by the resize chain in this pipeline (roughly 1.8x linear), which lands
near 20000. Treat it as a calibration constant with a physical scale, and
replace it with a fitted value as soon as real photographs exist.
"""

import io

import numpy as np
from PIL import Image

SIZE = 224

# ---- sensor constants (see the module docstring; calibrate these) ----------
Q_SAT = 10000.0     # effective electrons at saturation, at 224x224 (calibrate!)
READ_E = 2.0        # read noise, electrons RMS
BLACK_CLIP = True   # clamp negatives, as a real black-level subtraction does

# Noise is generated per pixel but reaches the output through demosaicing and
# downscaling, which smear it. Luma stays nearly sharp; chroma is blotchy,
# which is the single most recognisable feature of high-ISO phone output.
CORR_LUMA = 0.5     # px, Gaussian sigma
CORR_CHROMA = 1.8   # px


# ---------------------------------------------------------------------------
# colour and transfer
# ---------------------------------------------------------------------------

def srgb_to_linear(a):
    a = np.asarray(a, dtype=np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(a):
    a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def kelvin_rgb(t):
    """Approximate RGB of a blackbody at t kelvin (Tanner Helland's fit), 0-1."""
    t = t / 100.0
    r = 1.0 if t <= 66 else min(1.0, 329.698727446 * (t - 60) ** -0.1332047592 / 255)
    if t <= 66:
        g = (99.4708025861 * np.log(t) - 161.1195681661) / 255
    else:
        g = 288.1221695283 * (t - 60) ** -0.0755148492 / 255
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else
                             (138.5177312231 * np.log(t - 10) - 305.0447927307) / 255)
    return np.clip(np.array([r, g, b], dtype=np.float32), 1e-4, 1.0)


def illuminant_gains(kelvin, green=1.0):
    """Linear per-channel gains for a scene lit at `kelvin` instead of 5500 K.

    Normalised to preserve luminance, so the colour of the light is separated
    from how much light there is -- that is what `ev` is for.
    """
    g = kelvin_rgb(kelvin) / kelvin_rgb(5500)
    g = g * np.array([1.0, green, 1.0], dtype=np.float32)
    lum = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return (g / float((g * lum).sum())).astype(np.float32)


# ---------------------------------------------------------------------------
# optics
# ---------------------------------------------------------------------------

_yy, _xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / (SIZE - 1)


def vignette_mask(strength, cx=0.5, cy=0.5, power=1.6):
    """Radial falloff; 0 = none, 1 = edges fully dark.

    A phone torch held close to a mouth is a near point source, so the centre
    is far brighter than the corners.
    """
    r = np.sqrt((_xx - cx) ** 2 + (_yy - cy) ** 2) / np.sqrt(0.5)
    return np.clip(1.0 - strength * r ** power, 0.02, 1.0)[..., None]


def _sep_blur(a, sigma):
    """Separable Gaussian blur with edge padding, on an (H, W[, C]) array."""
    if sigma <= 0:
        return a
    from scipy.ndimage import gaussian_filter1d
    out = np.asarray(a, dtype=np.float32)
    out = gaussian_filter1d(out, sigma, axis=0, mode="nearest")
    return gaussian_filter1d(out, sigma, axis=1, mode="nearest")


def shake_blur(lin, px, angle):
    """Hand-shake during a long exposure: a line integral, in linear light.

    Blur belongs before the sensor, not after: it smears the scene, and the
    noise is then added to the already-smeared image.
    """
    if px < 0.5:
        return lin
    n = max(2, int(round(px)))
    dx, dy = np.cos(angle), np.sin(angle)
    rad = int(np.ceil(px)) + 1
    pad = np.pad(lin, ((rad, rad), (rad, rad), (0, 0)), mode="edge")
    acc = np.zeros_like(lin)
    for i in range(n):
        t = (i / (n - 1) - 0.5) * px
        ox, oy = int(round(t * dx)) + rad, int(round(t * dy)) + rad
        acc += pad[oy:oy + SIZE, ox:ox + SIZE]
    return acc / n


# ---------------------------------------------------------------------------
# sensor
# ---------------------------------------------------------------------------

def _correlate_noise(noise, sigma_luma=CORR_LUMA, sigma_chroma=CORR_CHROMA):
    """Spread white per-pixel noise the way demosaicing and downscaling do.

    The luma part stays almost sharp; the chroma part is smoothed hard, which
    is what turns per-pixel speckle into the coloured blotches real high-ISO
    pictures have. Variance is restored after blurring so the photon transfer
    curve is unchanged -- only the spatial distribution moves.
    """
    lum = noise.mean(axis=2, keepdims=True)
    chroma = noise - lum

    def keep_var(x, sigma):
        if sigma <= 0:
            return x
        v0 = x.var()
        y = _sep_blur(x, sigma)
        v1 = y.var()
        return y * np.sqrt(v0 / v1) if v1 > 1e-12 else y

    return keep_var(lum, sigma_luma) + keep_var(chroma, sigma_chroma)


def expose(lin, ev, gain=None, q_sat=Q_SAT, read_e=READ_E, rng=None,
           correlate=True):
    """Photograph `lin` (linear, 1.0 = saturation) with `ev` stops too little light.

    Returns linear values with the auto-exposure gain already applied, so the
    mean is back where it started and only the noise records what happened.
    """
    rng = rng or np.random.default_rng(0)
    scale = 2.0 ** ev                      # how much light actually arrived
    if gain is None:
        gain = 1.0 / scale                 # auto-exposure puts it all back

    electrons = np.clip(lin, 0, None) * scale * q_sat
    measured = rng.poisson(electrons).astype(np.float32)
    measured += rng.normal(0.0, read_e, electrons.shape).astype(np.float32)
    if BLACK_CLIP:
        measured = np.maximum(measured, 0.0)

    out = measured / q_sat                 # normalised linear, still dim
    if correlate:
        noise = out - np.clip(lin, 0, None) * scale
        out = np.clip(lin, 0, None) * scale + _correlate_noise(noise)
    return out * gain


def predicted_sigma(level, ev, gain=None, q_sat=Q_SAT, read_e=READ_E):
    """Closed-form noise sigma at a given linear level -- the curve `expose` follows."""
    scale = 2.0 ** ev
    if gain is None:
        gain = 1.0 / scale
    var = (level * scale * q_sat + read_e ** 2) * (gain / q_sat) ** 2
    return np.sqrt(var)


# ---------------------------------------------------------------------------
# ISP
# ---------------------------------------------------------------------------

_YCC = np.array([[0.299, 0.587, 0.114],
                 [-0.168736, -0.331264, 0.5],
                 [0.5, -0.418688, -0.081312]], dtype=np.float32)
_RGB = np.linalg.inv(_YCC).astype(np.float32)


def denoise_sharpen(srgb, strength, sharpen=0.6, chroma_sigma=None):
    """Edge-preserving denoise then unsharp mask, as a phone ISP does.

    Split into luma and chroma, because that is how real ISPs treat it and
    the difference is visible. Luma gets an edge-preserving filter, so flat
    areas go smooth while edges survive -- the "watercolour" look. Chroma gets
    blurred far harder: colour noise is the ugliest artefact and the eye has
    little colour acuity, so every phone crushes it. Without this step the
    simulation keeps rainbow speckle that no phone would ever output.
    """
    if strength <= 0:
        return srgb
    ycc = srgb @ _YCC.T
    y, c = ycc[..., :1], ycc[..., 1:]

    try:
        import cv2
        u8 = (np.clip(y[..., 0], 0, 1) * 255).round().astype(np.uint8)
        sigma_colour = float(np.clip(strength * 255 * 3.5, 4, 110))
        y = (cv2.bilateralFilter(u8, 5, sigma_colour, 3.0)
             .astype(np.float32) / 255.0)[..., None]
    except Exception:
        w = float(np.clip(strength * 12.0, 0, 0.8))
        y = (1 - w) * y + w * _sep_blur(y, 1.0)

    if chroma_sigma is None:
        # No hard ceiling short of a very wide blur: the noisier the frame, the
        # harder a real ISP leans on chroma denoising, and at extreme ISO it
        # will desaturate a region rather than leave coloured speckle in it.
        chroma_sigma = float(np.clip(strength * 90.0, 0.0, 8.0))
    c = _sep_blur(c, chroma_sigma)
    # Very noisy frames also lose saturation outright, which is why high-ISO
    # phone pictures look washed out as well as soft.
    c = c * float(np.clip(1.0 - 1.2 * strength, 0.55, 1.0))

    out = np.clip(np.concatenate([y, c], axis=2) @ _RGB.T, 0, 1)
    if sharpen > 0:
        out = np.clip(out + sharpen * (out - _sep_blur(out, 1.0)), 0, 1)
    return out


def jpeg(im, quality=60):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# lighting geometry, focus and dynamic range
#
# Noise was never the main thing wrong with the earlier attempt. A dataset
# photo was taken with a ring flash or clinical lamp, so the whole cavity is
# evenly lit. Dimming that evenly and adding noise gives an evenly lit picture
# with noise on it, which is not what a dim-light photograph looks like at all.
# What actually changes in the dark is the geometry of the light, the focus,
# and the dynamic range.
# ---------------------------------------------------------------------------

def cavity_falloff(lin, k=0.8, smooth=8.0):
    """Re-light as if the only source were at the camera.

    A mouth is a cavity, so in a dim room there is nothing to see inside it:
    the single light that reaches the back of the throat is the phone's own
    torch or flash, and it falls off with distance. The far tissue goes
    almost black while the teeth and lips near the lens stay bright.

    There is no depth map here, so the image's own smoothed luminance stands
    in for one: in an evenly lit clinical photograph the darker regions are
    the deeper ones. Raising that to a power deepens the shadows and leaves
    the highlights, which is the right direction even though it is a proxy.
    Smoothing first keeps it a lighting change rather than a contrast curve
    applied to every speck of texture.
    """
    if k <= 0:
        return lin
    lum = (lin * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(2, keepdims=True)
    lum = _sep_blur(lum, smooth)
    ref = np.percentile(lum, 95)
    if ref <= 1e-6:
        return lin
    return lin * np.clip(lum / ref, 1e-3, 1.0) ** k


def defocus(lin, px):
    """Disc blur: autofocus missing, which it does constantly in the dark.

    Out of focus is not a Gaussian. A lens defocused by a little renders a
    point as a disc, so edges keep a hard rim and small highlights turn into
    circles. At macro distances the depth of field is a few millimetres, the
    contrast the autofocus needs is gone, and the result is a soft picture --
    usually a bigger visual change than the noise.
    """
    if px < 1.0:
        return lin
    r = px / 2.0
    n = int(np.ceil(r)) * 2 + 1
    y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2.0
    k = ((x ** 2 + y ** 2) <= r ** 2).astype(np.float32)
    k /= k.sum()
    pad = int(np.ceil(r))
    out = np.pad(lin, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    acc = np.zeros_like(lin)
    ys, xs = np.nonzero(k)
    for yy, xx in zip(ys, xs):
        acc += k[yy, xx] * out[yy:yy + SIZE, xx:xx + SIZE]
    return acc


def tone_collapse(lin, shoulder=0.75, toe=0.004):
    """Highlight roll-off and black crush: the dynamic range a phone keeps.

    Auto-exposure meters for the whole frame, so the teeth nearest the lens
    blow out while the throat sits under the black level and clips to nothing.
    A dim-light picture is not a faithful picture made darker; it is a picture
    with both ends cut off.
    """
    out = np.clip(lin, 0.0, None)
    hi = out > shoulder
    out[hi] = shoulder + (1.0 - shoulder) * np.tanh((out[hi] - shoulder) / (1.0 - shoulder))
    return np.clip(out - toe, 0.0, 1.0) / max(1.0 - toe, 1e-6)


# ---------------------------------------------------------------------------
# the whole capture
# ---------------------------------------------------------------------------

def capture(im, ev=-4.0, kelvin=5500, green=1.0, wb_correct=0.85,
            gain=None, max_gain=None, shake_px=0.0, shake_angle=0.4,
            vignette=0.0, vignette_centre=(0.5, 0.5), denoise=None,
            sharpen=0.6, q_sat=Q_SAT, read_e=READ_E, jpeg_q=60, rng=None,
            correlate=True, falloff=0.0, defocus_px=0.0, collapse=False):
    """Re-photograph a 224x224 RGB PIL image as a phone would in dim light.

    ev           stops of light missing relative to a correct exposure
    kelvin       colour of the light (2700 warm bulb, 4000 fluorescent, 6500 LED)
    wb_correct   how much of that cast the camera's auto white balance removes
    gain         auto-exposure gain; default 2**-ev, i.e. fully recovered
    max_gain     cap the gain, leaving the picture both dark and noisy
    shake_px     hand-shake blur length in pixels
    vignette     torch-style falloff, 0-1
    denoise      ISP denoise strength; default follows the predicted noise
    falloff      re-light from the camera, so the cavity goes dark with depth
    defocus_px   disc blur from autofocus failing, which it does in the dark
    collapse     clip the highlights and crush the blacks, as auto-exposure does
    """
    rng = rng or np.random.default_rng(0)
    lin = srgb_to_linear(np.asarray(im, dtype=np.float32) / 255.0)

    # The light itself: colour first, then how it falls across the subject.
    gains = illuminant_gains(kelvin, green)
    lin = lin * gains
    # Geometry of the light first: where it falls off, then the lens.
    if falloff > 0:
        lin = cavity_falloff(lin, falloff)
    if vignette > 0:
        lin = lin * vignette_mask(vignette, *vignette_centre)
    if defocus_px > 0:
        lin = defocus(lin, defocus_px)
    if shake_px > 0:
        lin = shake_blur(lin, shake_px, shake_angle)

    if gain is None:
        gain = 2.0 ** -ev
    if max_gain is not None:
        gain = min(gain, max_gain)

    out = expose(lin, ev, gain=gain, q_sat=q_sat, read_e=read_e, rng=rng,
                 correlate=correlate)

    # Auto white balance undoes the cast it can see. It divides by the
    # illuminant gains, so the channel that received least light is amplified
    # most -- and its noise with it. That is why warm scenes go blue-speckled.
    out = out / (1.0 + wb_correct * (gains - 1.0))

    if collapse:
        out = tone_collapse(out)
    srgb = linear_to_srgb(out)
    if denoise is None:
        denoise = float(predicted_sigma(0.18, ev, gain, q_sat, read_e))
    srgb = denoise_sharpen(srgb, denoise, sharpen)

    img = Image.fromarray((np.clip(srgb, 0, 1) * 255).round().astype(np.uint8))
    return jpeg(img, jpeg_q) if jpeg_q else img


# ---------------------------------------------------------------------------
# the v1 recipe, kept so the two can be compared side by side
# ---------------------------------------------------------------------------

def capture_v1(im, brightness=0.3, sigma=0.03, kelvin=None, rng=None, jpeg_q=60):
    """The old degradation: scale the sRGB value, add flat Gaussian noise."""
    rng = rng or np.random.default_rng(0)
    a = np.asarray(im, dtype=np.float32) / 255.0
    if kelvin is not None:
        g = kelvin_rgb(kelvin) / kelvin_rgb(5500)
        g = 1 + 0.5 * (g - 1)
        out = a * g
        a = out * (a.mean() / max(out.mean(), 1e-6))
    a = a * brightness
    a = a + rng.normal(0, sigma, a.shape[:2])[..., None] + rng.normal(0, sigma * .35, a.shape)
    img = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
    return jpeg(img, jpeg_q) if jpeg_q else img
