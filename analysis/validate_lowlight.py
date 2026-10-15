r"""
Evidence that the new low-light simulation behaves like a camera and the old
one does not. Four measurements on the same real oral photographs.

A. Exposure fidelity. The v1 recipe multiplies the *gamma-encoded* sRGB value
   by 0.3 and calls it "30% brightness". Light adds up linearly, so what it
   really removes is 0.3**2.4 of the light -- close to four stops, not the one
   and a half it reads as. Measured here as stops of light removed against
   stops claimed.

B. Noise spectrum. "Grainy" is a statement about spatial frequency: white,
   per-pixel noise. Real camera output has been through demosaicing and ISP
   denoising, so its noise is low-frequency -- smooth with coloured blotches.
   Measured before the final JPEG, because JPEG 4:2:0 subsampling removes
   high-frequency chroma from everything and would hide the difference.

C. Texture retention. A real high-ISO photograph *loses* fine detail to
   denoising. The v1 recipe preserves every detail perfectly and lays noise on
   top, which cannot happen in a camera.

D. Photon transfer curve, var against signal, in linear light. Reported for
   completeness with an honest caveat: sRGB encoding very nearly cancels the
   square-root shape of shot noise, which is one reason gamma encoding exists,
   so this measurement separates the two models far less than A to C do.

    python validate_lowlight.py                     40 training oral photos
    python validate_lowlight.py --images some/folder --out figs/
"""

import argparse
import glob
import os
import random

import numpy as np
from PIL import Image

import lowlight as L

PATCH = 8
PCTL = 10.0


def _f(im):
    return np.asarray(im, dtype=np.float32) / 255.0


# ---- A. exposure ----------------------------------------------------------

def stops_removed(originals, fn):
    """Stops of light the degradation actually removes, measured in linear light."""
    out = []
    for i, im in enumerate(originals):
        a = L.srgb_to_linear(_f(fn(im, np.random.default_rng(100 + i))))
        b = L.srgb_to_linear(_f(im))
        out.append(np.log2(max(a.mean(), 1e-9) / max(b.mean(), 1e-9)))
    return float(np.mean(out))


# ---- B. spectrum ----------------------------------------------------------

def radial_spectrum(field):
    f = np.fft.fftshift(np.abs(np.fft.fft2(field - field.mean())) ** 2)
    n = f.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    r = np.sqrt((y - n // 2) ** 2 + (x - n // 2) ** 2).astype(int)
    prof = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    prof = prof[1:n // 2]
    return prof / max(prof.mean(), 1e-20)


def noise_fields(originals, fn):
    """Degraded minus reference, brightness-matched, split into luma and chroma."""
    lum, chrom = [], []
    for i, im in enumerate(originals):
        a = _f(fn(im, np.random.default_rng(100 + i)))
        b = _f(im)
        d = a * (b.mean() / max(a.mean(), 1e-6)) - b
        ycc = d @ L._YCC.T
        lum.append(ycc[..., 0])
        chrom.append(ycc[..., 1])
    return lum, chrom


def hf_share(prof):
    """Share of noise power above half Nyquist. White noise gives ~0.5."""
    half = len(prof) // 2
    w = np.arange(1, len(prof) + 1, dtype=np.float64)   # annulus area weighting
    tot = float((prof * w).sum())
    return float((prof[half:] * w[half:]).sum() / max(tot, 1e-20))


# ---- C. texture -----------------------------------------------------------

def texture_retention(originals, fn):
    """How much of the original's fine detail survives, with noise switched off.

    Correlation of the high-pass bands. Noise is disabled in both models for
    this measurement, so it isolates what the optics and the ISP do to detail
    and is not confounded by one model simply adding more noise than the other.
    """
    keep = []
    for i, im in enumerate(originals):
        a = _f(fn(im, np.random.default_rng(100 + i))).mean(2)
        b = _f(im).mean(2)
        ha = a - L._sep_blur(a[..., None], 1.5)[..., 0]
        hb = b - L._sep_blur(b[..., None], 1.5)[..., 0]
        ha, hb = ha - ha.mean(), hb - hb.mean()
        denom = np.sqrt((ha ** 2).sum() * (hb ** 2).sum())
        keep.append(float((ha * hb).sum() / max(denom, 1e-20)))
    return float(np.mean(keep))


# ---- D. photon transfer ---------------------------------------------------

def patch_stats(lin):
    h, w, c = lin.shape
    h, w = h // PATCH * PATCH, w // PATCH * PATCH
    t = lin[:h, :w].reshape(h // PATCH, PATCH, w // PATCH, PATCH, c)
    t = t.transpose(0, 2, 4, 1, 3).reshape(-1, PATCH * PATCH)
    return t.mean(1), t.var(1)


def transfer_curve(images, nbins=10):
    mu, var = [], []
    for im in images:
        m, v = patch_stats(L.srgb_to_linear(_f(im)))
        mu.append(m)
        var.append(v)
    mu, var = np.concatenate(mu), np.concatenate(var)
    # Quantile bins, so a very dark image still produces a spread of bins.
    edges = np.quantile(mu, np.linspace(0.02, 0.98, nbins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mu >= lo) & (mu < hi)
        if sel.sum() < 60:
            continue
        xs.append(float(mu[sel].mean()))
        ys.append(float(np.percentile(var[sel], PCTL)))
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder of 224x224 images; default: training oral photos")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "results", "lowlight"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.images:
        paths = sorted(glob.glob(os.path.join(args.images, "*")))
    else:
        import pandas as pd
        from common import WORK
        m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
        paths = m.loc[(m["role"] == "train") & (m["label"] == 1), "encoded"].tolist()
    random.Random(42).shuffle(paths)
    originals = [Image.open(p).convert("RGB") for p in paths[:args.n]]
    print(f"{len(originals)} real oral photographs from the training set\n")

    # No JPEG for B and C, so the measurement sees the model and not the codec.
    raw = {
        "v1 low_light": (lambda im, r: L.capture_v1(im, 0.3, 0.03, rng=r, jpeg_q=0), -1.74),
        "v1 night": (lambda im, r: L.capture_v1(im, 0.45, 0.02, kelvin=2700, rng=r, jpeg_q=0), -1.15),
        "new dim room (ev -4)": (lambda im, r: L.capture(im, ev=-4.0, kelvin=3200, shake_px=2.0, rng=r, jpeg_q=0), 0.0),
        "new night (ev -6)": (lambda im, r: L.capture(im, ev=-6.0, kelvin=2700, shake_px=3.5, rng=r, jpeg_q=0), 0.0),
        "new underexposed (ev -4, gain capped 4x)":
            (lambda im, r: L.capture(im, ev=-4.0, kelvin=3000, max_gain=4.0, shake_px=2.0, rng=r, jpeg_q=0), -2.0),
    }

    print("A. Exposure fidelity -- stops of light removed")
    print(f"   {'condition':<42} {'claimed':>8} {'actual':>8} {'error':>8}")
    for name, (fn, claimed) in raw.items():
        got = stops_removed(originals, fn)
        print(f"   {name:<42} {claimed:8.2f} {got:8.2f} {got - claimed:+8.2f}")
    print("   v1 'brightness 0.3' reads as -1.7 stops but removes nearly four.")
    print("   The new conditions restore exposure with gain, as auto-exposure does,")
    print("   except the capped one, which is meant to come out dark.\n")

    print("B. Noise spectrum -- share of noise power above half Nyquist")
    print("   (white/per-pixel noise ~ 0.75 with area weighting; real ISP output far lower)")
    print(f"   {'condition':<42} {'luma sd':>8} {'chroma sd':>10} {'HF luma':>8} {'HF chroma':>10}")
    spectra = {}
    for name, (fn, _) in raw.items():
        lum, chrom = noise_fields(originals, fn)
        pl = np.mean([radial_spectrum(v) for v in lum], axis=0)
        pc = np.mean([radial_spectrum(v) for v in chrom], axis=0)
        spectra[name] = (pl, pc)
        print(f"   {name:<42} {np.mean([v.std() for v in lum]):8.4f} "
              f"{np.mean([v.std() for v in chrom]):10.4f} "
              f"{hf_share(pl):8.3f} {hf_share(pc):10.3f}")
    white = radial_spectrum(np.random.default_rng(0).normal(size=(224, 224)))
    print(f"   {'(reference: pure white noise)':<42} {'':8} {'':10} {hf_share(white):8.3f}\n")

    # Noise disabled on both sides, so this measures the processing chain only.
    quiet = {
        "v1 low_light": lambda im, r: L.capture_v1(im, 0.3, 0.0, rng=r, jpeg_q=0),
        "v1 night": lambda im, r: L.capture_v1(im, 0.45, 0.0, kelvin=2700, rng=r, jpeg_q=0),
        "new dim room (ev -4)": lambda im, r: L.capture(
            im, ev=-4.0, kelvin=3200, shake_px=2.0, rng=r, jpeg_q=0,
            q_sat=1e12, read_e=0.0, correlate=False),
        "new night (ev -6)": lambda im, r: L.capture(
            im, ev=-6.0, kelvin=2700, shake_px=3.5, rng=r, jpeg_q=0,
            q_sat=1e12, read_e=0.0, correlate=False),
    }
    print("C. Detail retained by the processing chain, noise switched off")
    print(f"   {'condition':<42} {'retained':>9}")
    for name, fn in quiet.items():
        print(f"   {name:<42} {texture_retention(originals, fn):9.3f}")
    print("   v1 scores 1.00: scaling a picture destroys no detail, so the v1 image is")
    print("   a perfectly sharp photograph with grain on top -- a combination no camera")
    print("   produces. Shake and ISP denoising cost the new model real detail.\n")

    print("D. Photon transfer curve (linear light), var = a*mean + b")
    print(f"   {'condition':<42} {'slope a':>10} {'intercept':>11}")
    curves = {}
    with_jpeg = {
        "original (real photographs)": lambda im, r: im,
        "v1 low_light": lambda im, r: L.capture_v1(im, 0.3, 0.03, rng=r),
        "new dim room (ev -4)": lambda im, r: L.capture(im, ev=-4.0, kelvin=3200, shake_px=2.0, rng=r),
        "new night (ev -6)": lambda im, r: L.capture(im, ev=-6.0, kelvin=2700, shake_px=3.5, rng=r),
    }
    for name, fn in with_jpeg.items():
        imgs = [fn(im, np.random.default_rng(100 + i)) for i, im in enumerate(originals)]
        x, y = transfer_curve(imgs)
        a, b = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[0]
        curves[name] = (x, y)
        print(f"   {name:<42} {a:10.2e} {b:11.2e}")
    print("   The real photographs show variance rising with signal, and so does the")
    print("   new model. Caveat: flat sRGB noise also rises once converted to linear,")
    print("   so this plot alone does not separate the two -- A to C do.")

    _plot(spectra, curves, args.out)
    print(f"\nwrote {os.path.join(args.out, 'lowlight_validation.png')}")


def _plot(spectra, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for ax, idx, what in ((axes[0], 0, "luma"), (axes[1], 1, "chroma")):
        for name, pair in spectra.items():
            p = pair[idx]
            ax.plot(np.linspace(0, 1, len(p)), p,
                    lw=1.8, ls="--" if name.startswith("v1") else "-", label=name)
        ax.axhline(1.0, color="k", ls=":", lw=1, label="white noise")
        ax.set_xlabel("spatial frequency (1 = Nyquist)")
        ax.set_ylabel("relative noise power")
        ax.set_yscale("log")
        ax.set_title(f"Noise spectrum, {what}\nflat = white = grain; sloped = camera")
        ax.legend(fontsize=7)

    ax = axes[2]
    for name, (x, y) in curves.items():
        ax.plot(x, y, "o-", ms=4, lw=1.5,
                ls="--" if name.startswith("v1") else "-", label=name)
    ax.set_xlabel("patch mean (linear light)")
    ax.set_ylabel("noise variance (linear light)")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_title("Photon transfer curve\nreal photographs vs simulations")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lowlight_validation.png"), dpi=120)


if __name__ == "__main__":
    main()
