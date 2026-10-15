"""
LOL-based low-light simulation: real, measured degradations instead of invented ones.

The LOL dataset (Wei et al., "Deep Retinex Decomposition for Low-Light
Enhancement", BMVC 2018) has 500 real pairs of the same scene, photographed
in normal light and in low light from a fixed camera. From each pair we
MEASURE what low light did to that photo and store it as a profile:

  tone    per-channel curve: normal value -> typical low-light value
  noise   per-channel noise s.d. as a function of brightness (real sensor noise
          grows with signal), its colour correlation and its grain size
  blur    softening that best explains the low photo

Applying a profile to an oral photo reproduces the same darkening, colour
shift, noise and loss of detail. It does NOT re-light the 3D scene: shadows
stay as in the original photo.

    python lol_sim.py learn      measure profiles from LOL/our485 (training pairs)
    python lol_sim.py validate   held-out check on LOL/eval15: simulated vs real low photos
    python lol_sim.py make       write simulated dim oral photos to V4/lowlight/lol_sim_oral/

Default locations (override with LOL_DIR / V4_DIR):
  LOL      E:/IISC/V4/LOL         (contains our485/{low,high} and eval15/{low,high})
  output   E:/IISC/V4/lowlight/lol_sim_oral
"""

import argparse
import glob
import io
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

LOL_DIR = os.environ.get("LOL_DIR", r"E:\IISC\V4\LOL")
V4_DIR = os.environ.get("V4_DIR", r"E:\IISC\V4")
PROFILES = os.path.join(V4_DIR, "lowlight", "lol_profiles.npz")
BINS = 64
# LOL photos are 400 px on the short side; our model input is a 224 crop of a
# photo resized to 256. Degrading at LOL scale and then resizing reproduces
# "a photo taken like LOL, then preprocessed like ours".
LOL_SCALE = 400 / 256


# ---------------------------------------------------------------------------
# finding the pairs
# ---------------------------------------------------------------------------

def pairs(split):
    """(low, high) path pairs for 'our485' (train) or 'eval15' (held out)."""
    roots = glob.glob(os.path.join(LOL_DIR, "**", split), recursive=True)
    if not roots:
        raise SystemExit(f"LOL split '{split}' not found under {LOL_DIR}")
    root = roots[0]
    low = sorted(glob.glob(os.path.join(root, "low", "*.png")))
    out = [(p, os.path.join(root, "high", os.path.basename(p))) for p in low]
    out = [(a, b) for a, b in out if os.path.exists(b)]
    if not out:
        raise SystemExit(f"no low/high pairs in {root}")
    return out


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


# ---------------------------------------------------------------------------
# measuring one pair
# ---------------------------------------------------------------------------

def measure_pair(low, high):
    """One profile: what low light did to this scene."""
    # Pixels on edges are dominated by tiny misalignment, not noise: skip them.
    grad = np.hypot(*np.gradient(gaussian_filter(high.mean(2), 1.0)))
    flat = grad < np.quantile(grad, 0.6)

    edges = np.linspace(0, 1, BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    tone = np.zeros((3, BINS))
    for c in range(3):
        h, l = high[..., c][flat], low[..., c][flat]
        idx = np.clip(np.digitize(h, edges) - 1, 0, BINS - 1)
        med = np.full(BINS, np.nan)
        for b in range(BINS):
            sel = idx == b
            if sel.sum() >= 30:
                med[b] = np.median(l[sel])
        ok = ~np.isnan(med)
        if ok.sum() < 4:
            med = centers * np.median(l / np.maximum(h, 1e-3))
        else:
            med = np.interp(centers, centers[ok], med[ok])
        tone[c] = np.maximum.accumulate(np.clip(med, 0, 1))   # monotone

    clean = np.stack([np.interp(high[..., c], centers, tone[c]) for c in range(3)], -1)

    # Softening: the blur of the clean prediction that best matches the low photo.
    smooth_low = gaussian_filter(low, (2, 2, 0))               # compare without the noise
    best, blur = 1e9, 0.0
    for s in [0.0, 0.5, 0.8, 1.1, 1.5, 2.0]:
        cand = gaussian_filter(clean, (s, s, 0)) if s else clean
        err = np.mean((gaussian_filter(cand, (2, 2, 0)) - smooth_low)[flat] ** 2) + \
            np.mean((cand - low)[flat] ** 2)
        if err < best:
            best, blur = err, s
    pred = gaussian_filter(clean, (blur, blur, 0)) if blur else clean

    resid = low - pred
    sig = np.zeros((3, BINS))
    lvl = np.clip(np.digitize(pred, edges) - 1, 0, BINS - 1)
    for c in range(3):
        r, L = resid[..., c][flat], lvl[..., c][flat]
        s = np.full(BINS, np.nan)
        for b in range(BINS):
            sel = L == b
            if sel.sum() >= 30:
                # robust s.d. (median absolute deviation)
                s[b] = 1.4826 * np.median(np.abs(r[sel] - np.median(r[sel])))
        ok = ~np.isnan(s)
        sig[c] = np.interp(centers, centers[ok], s[ok]) if ok.sum() >= 2 else np.nanmedian(s) if ok.any() else 0.01

    # Colour correlation of the noise, and its grain size (lag-1 correlation -> Gaussian sigma).
    R = resid[flat]
    corr = np.corrcoef(R.T) if R.shape[0] > 100 else np.eye(3)
    rl = resid.mean(2)
    rho = np.mean([np.corrcoef(rl[:, :-1][flat[:, :-1]], rl[:, 1:][flat[:, :-1]])[0, 1],
                   np.corrcoef(rl[:-1][flat[:-1]], rl[1:][flat[:-1]])[0, 1]])
    rho = float(np.clip(rho, 0, 0.95))
    grain = float(np.sqrt(-1 / (4 * np.log(rho)))) if rho > 0.02 else 0.0   # Gaussian with that lag-1 corr

    return {"tone": tone, "sigma": sig, "corr": corr, "grain": grain, "blur": blur,
            "mean_low": float(low.mean()), "mean_high": float(high.mean())}


def learn():
    ps = pairs("our485")
    prof = [measure_pair(load(a), load(b)) for a, b in ps]
    np.savez(PROFILES, tone=np.stack([p["tone"] for p in prof]), sigma=np.stack([p["sigma"] for p in prof]),
             corr=np.stack([p["corr"] for p in prof]), grain=np.array([p["grain"] for p in prof]),
             blur=np.array([p["blur"] for p in prof]), mean_low=np.array([p["mean_low"] for p in prof]),
             mean_high=np.array([p["mean_high"] for p in prof]), names=np.array([os.path.basename(a) for a, _ in ps]))
    ratio = np.array([p["mean_low"] / max(p["mean_high"], 1e-3) for p in prof])
    print(f"learned {len(prof)} real low-light profiles -> {PROFILES}")
    print(f"  brightness kept: median {np.median(ratio):.3f} (range {ratio.min():.3f}-{ratio.max():.3f})")
    print(f"  noise grain sigma: median {np.median([p['grain'] for p in prof]):.2f} px | blur: median {np.median([p['blur'] for p in prof]):.2f} px")


# ---------------------------------------------------------------------------
# applying a profile
# ---------------------------------------------------------------------------

def usable(z, min_ratio=0.03, max_ratio=0.4, max_cast=0.25, max_grain=2.2):
    """Indices of profiles that are real, measurable low light.

    Left out:
      ratio < 3%     near-black: nothing left to see
      ratio > 40%    not low light: in these LOL pairs the "low" photo is barely
                     darker, often hazy because the room light changed
      cast > 25%     one channel more than 25% stronger than another at mid-grey
                     after darkening: blue/green faces
      grain >= 2.2   the noise-size estimate hit its cap (lag-1 correlation 0.95):
                     the residual is scene structure, not sensor noise, so the
                     profile would paint mottled texture over the photo
    """
    ratio = z["mean_low"] / np.maximum(z["mean_high"], 1e-3)
    mid = z["tone"][:, :, BINS // 2]                       # value each channel maps mid-grey to
    cast = mid.max(1) / np.maximum(mid.min(1), 1e-4) - 1
    return np.where((ratio >= min_ratio) & (ratio <= max_ratio) & (cast <= max_cast) &
                    (z["grain"] < max_grain))[0]


def load_profiles(path=PROFILES):
    z = np.load(path)
    return [{k: z[k][i] for k in ["tone", "sigma", "corr", "grain", "blur"]} for i in range(len(z["blur"]))]


def apply_profile(a, prof, rng):
    """a: float RGB 0-1 at LOL scale -> simulated low-light version."""
    centers = (np.arange(BINS) + 0.5) / BINS
    out = np.stack([np.interp(a[..., c], centers, prof["tone"][c]) for c in range(3)], -1)
    if prof["blur"] > 0:
        out = gaussian_filter(out, (prof["blur"], prof["blur"], 0))
    # Noise: white -> grain-sized -> colour-correlated -> scaled by the real s.d. at each level.
    n = rng.standard_normal(out.shape)
    if prof["grain"] > 0.05:
        n = gaussian_filter(n, (prof["grain"], prof["grain"], 0))
        n /= n.std(axis=(0, 1), keepdims=True) + 1e-12
    corr = prof["corr"]
    try:
        L = np.linalg.cholesky(corr + 1e-6 * np.eye(3))
    except np.linalg.LinAlgError:
        L = np.eye(3)
    n = n @ L.T
    sd = np.stack([np.interp(out[..., c], centers, prof["sigma"][c]) for c in range(3)], -1)
    return np.clip(out + n * sd, 0, 1)


def simulate(im224, prof, rng, jpeg_q=85, autoexpose=False, max_gain=12.0):
    """224x224 PIL model input -> simulated low-light 224x224 PIL image.

    autoexpose=False: the underexposed capture, as in LOL's low photos.
    autoexpose=True:  what a phone hands back. It brightens the dark capture
    towards 60-100% of the scene's normal brightness (gain capped at
    `max_gain`), which amplifies the real noise along with the image.
    """
    big = int(round(224 * LOL_SCALE))
    a = np.asarray(im224.convert("RGB").resize((big, big), Image.BICUBIC), dtype=np.float64) / 255.0
    low = apply_profile(a, prof, rng)
    if autoexpose:
        # Undo the measured darkening along the scene's own (channel-averaged)
        # tone curve, 60-100% of the way, the way a phone's auto-exposure and
        # tone mapping lift a dark capture. A flat multiply instead blows the
        # bright teeth out to white. Noise is lifted along with the image.
        #
        # The inverse curve's slope (the gain applied to each tone) is capped at
        # `max_gain`: where the measured curve is flat (highlights the dark
        # capture squashed together) an uncapped inverse multiplies the noise
        # many times over and paints rainbow speckle on teeth and lips.
        centers = (np.arange(BINS) + 0.5) / BINS
        curve = np.maximum.accumulate(prof["tone"].mean(0)) + np.arange(BINS) * 1e-6
        x = np.linspace(0, 1, 256)
        inv = np.interp(x, curve, centers)
        slope = np.minimum(np.diff(inv, prepend=0) / (x[1] - x[0]), max_gain)
        slope[0] = min(inv[0] / (x[1] - x[0]), max_gain)
        inv = np.clip(np.cumsum(slope) * (x[1] - x[0]), 0, 1)
        rec = np.interp(low, x, inv)
        f = rng.uniform(0.6, 1.0)
        low = np.clip(f * rec + (1 - f) * low, 0, 1)
        # Chroma noise reduction, which every phone ISP applies: smooth colour
        # (Cb, Cr), keep brightness detail. Without it the amplified per-channel
        # noise shows as coloured confetti that no phone would hand back.
        y = low @ np.array([0.299, 0.587, 0.114])
        chroma = gaussian_filter(low - y[..., None], (2.0, 2.0, 0))
        low = np.clip(y[..., None] + chroma, 0, 1)
    low = Image.fromarray((low * 255).round().astype(np.uint8))
    low = low.resize((224, 224), Image.BICUBIC)
    if jpeg_q is None:              # caller applies its own (single) JPEG step
        return low
    buf = io.BytesIO(); low.save(buf, "JPEG", quality=jpeg_q); buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# validation on held-out real pairs
# ---------------------------------------------------------------------------

def stats(a):
    """Brightness, noise and detail of an image (float RGB 0-1)."""
    g = a.mean(2)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    from scipy.ndimage import convolve
    sigma = np.sqrt(np.pi / 2) * np.abs(convolve(g, k))[1:-1, 1:-1].mean() / 6
    hp = g - gaussian_filter(g, 1.5)
    return {"brightness": float(g.mean()), "p95": float(np.percentile(g, 95)),
            "noise": float(sigma), "detail": float(hp.std()),
            "r/g": float(a[..., 0].mean() / max(a[..., 1].mean(), 1e-4)),
            "b/g": float(a[..., 2].mean() / max(a[..., 1].mean(), 1e-4))}


def validate(n_profiles=20, seed=0):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prof = load_profiles()
    rng = np.random.default_rng(seed)
    ev = pairs("eval15")
    # For each held-out scene, the training profile whose brightness ratio is
    # closest to that scene's real ratio, so we compare like with like; plus
    # random profiles to show the spread.
    z = np.load(PROFILES)
    ratios = z["mean_low"] / np.maximum(z["mean_high"], 1e-3)
    rows, show = [], []
    for lp, hp in ev:
        low, high = load(lp), load(hp)
        real_ratio = low.mean() / max(high.mean(), 1e-3)
        keep = usable(z)
        j = int(keep[np.argmin(np.abs(ratios[keep] - real_ratio))])
        sim = apply_profile(high, prof[j], rng)
        rs, ss = stats(low), stats(sim)
        rows.append({"scene": os.path.basename(lp), **{f"real {k}": v for k, v in rs.items()},
                     **{f"sim {k}": v for k, v in ss.items()}})
        show.append((high, low, sim))
    df = pd.DataFrame(rows)
    out = os.path.join(V4_DIR, "lowlight", "lol_validation")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "heldout_scenes.csv"), index=False)

    keys = ["brightness", "noise", "detail", "r/g", "b/g"]
    summ = pd.DataFrame([{"measure": k, "real low (median)": df[f"real {k}"].median(),
                          "simulated (median)": df[f"sim {k}"].median(),
                          "median |sim - real| / real": float(np.median(np.abs(df[f"sim {k}"] - df[f"real {k}"]) /
                                                                         np.maximum(np.abs(df[f"real {k}"]), 1e-6)))}
                         for k in keys])
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(summ.round(4).to_string(index=False))

    # Figure: normal | real low | simulated low, plus brightened views so noise is visible.
    k = min(6, len(show))
    fig, ax = plt.subplots(k, 5, figsize=(15, 2.6 * k))
    for i in range(k):
        high, low, sim = show[i]
        gain = 0.5 / max(low.mean(), 1e-3)
        for j, (img, t) in enumerate([(high, "normal light"), (low, "REAL low light"), (sim, "SIMULATED (LOL profile)"),
                                      (np.clip(low * gain, 0, 1), "real, brightened"),
                                      (np.clip(sim * gain, 0, 1), "simulated, brightened")]):
            ax[i, j].imshow(img); ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(t, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "heldout_real_vs_simulated.jpg"), dpi=90)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# making simulated dim oral photos
# ---------------------------------------------------------------------------

def make(n=200, split="test", seed=42):
    import pandas as pd
    work = os.environ.get("ORAL_WORK", "E:/IISC/Progress/v2_work")
    m = pd.read_csv(os.path.join(work, "manifest.csv"))
    pool = m[(m["role"] == split) & (m["label"] == 1)]
    pick = pool.sample(min(n, len(pool)), random_state=seed)
    prof = load_profiles()
    z = np.load(PROFILES)
    keep = usable(z)
    rng = np.random.default_rng(seed)
    base = os.path.join(V4_DIR, "lowlight", "lol_sim_oral")
    for sub in ["dark", "autoexposed"]:
        os.makedirs(os.path.join(base, f"oral_{split}_{sub}"), exist_ok=True)
    rows = []
    for i, r in enumerate(pick.itertuples()):
        j = int(keep[rng.integers(len(keep))])
        src = Image.open(r.encoded).convert("RGB")
        seed_i = int(rng.integers(2**31))
        name = f"L{i + 1:03d}_{r.source}_profile{j:03d}.jpg"
        for sub, auto in [("dark", False), ("autoexposed", True)]:
            im = simulate(src, prof[j], np.random.default_rng(seed_i), autoexpose=auto)
            im.save(os.path.join(base, f"oral_{split}_{sub}", name), quality=95)
        rows.append({"file": name, "source": r.source, "split": split, "lol_profile": str(z["names"][j]),
                     "original_photo": r.path, "model_input": r.encoded})
    pd.DataFrame(rows).to_csv(os.path.join(base, f"index_{split}.csv"), index=False)
    print(f"wrote {len(rows)} oral photos x 2 versions (dark, autoexposed) to {base}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["learn", "validate", "make"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    a = ap.parse_args()
    {"learn": learn, "validate": validate, "make": lambda: make(a.n, a.split)}[a.step]()
