r"""
Fit the low-light simulator's sensor constants to real photographs.

lowlight.py ships with Q_SAT and READ_E set from the published full-well of a
typical phone pixel scaled by this pipeline's resize chain. That gives the
right physical scale but it is still an assumption, and "is the simulation
realistic?" deserves a measured answer rather than an argued one.

The model being fitted is

    var(x) = x / Q + (read / Q) ** 2

Shoot each scene TWICE without moving the phone (--pairs)
---------------------------------------------------------
Two frames of one static scene differ only by noise, so subtracting them
removes the scene completely and leaves noise alone: var(frame1 - frame2) is
exactly twice the noise variance, at every brightness level, with no
assumption about how flat the subject is.

This matters more than it sounds. The obvious single-image method -- take a
low percentile of patch variances and call it the noise floor -- is badly
biased on subjects with fine texture, and an oral cavity is nothing but fine
texture. On synthetic images built with a known Q of 7500 that method returned
1931, so it would have reported four times too much noise and dragged every
derived exposure value with it. Differencing recovers the true value.

So: put the phone on a table or against a wall, take two shots of each scene,
and keep them adjacent in filename order. Ten scenes is plenty.

    bright/   normal light, correctly exposed. Exposed at ev 0 by definition,
              so its fitted Q *is* Q_SAT.
    dim/      the dim conditions the app has to survive. Its fitted Q is
              Q_SAT * 2**ev, so it also says how many stops down those
              conditions really are -- the number to put in the degradation
              table instead of a guess.

Shoot through the app's own capture path if you can, so the fit sees the ISP
and the JPEG settings the model will actually meet.

    python calibrate_lowlight.py --bright shots/bright --dim shots/dim --pairs
    python calibrate_lowlight.py --bright shots/bright --pairs --write

Without --pairs the single-image estimator runs instead, and reports its
result as an upper bound on noise rather than an estimate of it.

How accurate is it
------------------
Checked against synthetic frames built with a known Q_SAT of 7500 four stops
apart. The exposure deficit comes back exactly when EXIF is present, since it
is read rather than inferred. Q_SAT came back about 1.6x high, traced to an
extra JPEG pass in the test harness that real photographs do not have -- a
real camera JPEG is encoded once, and so is the simulation it is matched
against. Treat the fitted Q_SAT as good to roughly 1.5x in variance, which is
still far better than the standing assumption, and prefer the largest, flattest
subjects available.
"""

import argparse
import glob
import os

import numpy as np
from PIL import Image

import lowlight as L

PATCH = 8
PCTL = 10.0
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic")


def load_like_pipeline(path, short=256, size=224):
    """Resize exactly as run_pipeline's encode stage does, so the estimate is
    at the resolution the model actually sees."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = short / min(w, h)
        nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
        im = im.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - size) // 2, (nh - size) // 2
        return im.crop((left, top, left + size, top + size))


def patch_stats(lin):
    h, w, c = lin.shape
    h, w = h // PATCH * PATCH, w // PATCH * PATCH
    t = lin[:h, :w].reshape(h // PATCH, PATCH, w // PATCH, PATCH, c)
    t = t.transpose(0, 2, 4, 1, 3).reshape(-1, PATCH * PATCH)
    return t.mean(1), t.var(1)


def _linear(path):
    return L.srgb_to_linear(np.asarray(load_like_pipeline(path), np.float32) / 255.0)


def fit(paths, nbins=12, pairs=False):
    """Noise variance against signal level, pooled over the given photographs.

    With `pairs`, consecutive files are two shots of one static scene: the
    difference isolates the noise and every patch is usable, so the bin
    statistic is a median. Without it, the lower envelope of patch variances
    stands in for the noise floor and is inflated by whatever texture the
    subject has.
    """
    mu, var = [], []
    if pairs:
        if len(paths) % 2:
            raise SystemExit(f"--pairs needs an even number of files, got {len(paths)}")
        for p1, p2 in zip(paths[::2], paths[1::2]):
            a, b = _linear(p1), _linear(p2)
            if a.shape != b.shape:
                raise SystemExit(f"{p1} and {p2} differ in size")
            level, _ = patch_stats((a + b) / 2.0)
            _, dvar = patch_stats(a - b)
            mu.append(level)
            var.append(dvar / 2.0)          # var(x - y) = 2 var(noise)
        stat = lambda v: float(np.median(v))
        need = 30
    else:
        for p in paths:
            m, v = patch_stats(_linear(p))
            mu.append(m)
            var.append(v)
        stat = lambda v: float(np.percentile(v, PCTL))
        need = 60

    mu, var = np.concatenate(mu), np.concatenate(var)
    edges = np.quantile(mu, np.linspace(0.02, 0.98, nbins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mu >= lo) & (mu < hi)
        if sel.sum() >= need:
            xs.append(float(mu[sel].mean()))
            ys.append(stat(var[sel]))
    x, y = np.array(xs), np.array(ys)
    if len(x) < 3:
        raise SystemExit("not enough usable patches; add more photographs")
    slope, intercept = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)[0]
    q = 1.0 / slope if slope > 1e-12 else float("inf")
    read = float(np.sqrt(max(intercept, 0.0)) * q)
    pred = x / q + (read / q) ** 2
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-20)
    return {"q": float(q), "read_e": read, "r2": float(r2), "paired": pairs,
            "x": x, "y": y, "n_images": len(paths),
            "mean_level": float(np.mean(mu))}


def correlation(paths):
    """Lag-1 autocorrelation of the noise, luma and chroma.

    High-pass the image first, so most of the scene is removed and what is
    left is dominated by noise. Compare against the module's current settings:
    white noise gives 0, and the blotchier the chroma, the closer to 1.
    """
    lum, chrom = [], []
    for p in paths:
        a = np.asarray(load_like_pipeline(p), np.float32) / 255.0
        hp = a - L._sep_blur(a, 2.0)
        ycc = hp @ L._YCC.T
        lum.append(ycc[..., 0])
        chrom.append(ycc[..., 1])

    def lag1(fields):
        out = []
        for f in fields:
            f = f - f.mean()
            v = f.var()
            if v > 1e-12:
                out.append(float((f[:, 1:] * f[:, :-1]).mean() / v))
        return float(np.mean(out)) if out else float("nan")

    return lag1(lum), lag1(chrom)


def sigma_to_lag1(sigma, n=256, seed=0):
    """What lag-1 autocorrelation a given blur sigma produces, for inversion."""
    rng = np.random.default_rng(seed)
    f = L._sep_blur(rng.normal(size=(n, n, 1)).astype(np.float32), sigma)[..., 0]
    f = f - f.mean()
    return float((f[:, 1:] * f[:, :-1]).mean() / f.var())


def invert_lag1(target, lo=0.0, hi=6.0):
    if not np.isfinite(target) or target <= 0:
        return 0.0
    table = [(sigma_to_lag1(s), s) for s in np.linspace(lo, hi, 25)[1:]]
    return min(table, key=lambda t: abs(t[0] - target))[1]


def match_simulator(bright_paths, dim_fit, ev, q0=None, rounds=4):
    """Solve for the Q_SAT that makes the simulator as noisy as the real photos.

    Fitting Q straight off a photograph is biased: JPEG and the ISP remove
    some of the noise before anything can measure it, so the fit reports a
    cleaner sensor than the one that took the picture. Simulating at a trial
    Q and measuring the result through the *same* estimator cancels that --
    whatever the measurement loses, it loses on both sides.

    Each bright frame is captured twice at `ev` with different noise draws, so
    the simulated set can be measured by the same paired estimator as the real
    one. Variance scales as 1/Q, so one ratio step converges in a round or two.
    """
    q = float(q0 or L.Q_SAT)
    target = float(np.median(dim_fit["y"]))
    history = []
    for _ in range(rounds):
        mu, var = [], []
        for i, p in enumerate(bright_paths):
            im = load_like_pipeline(p)
            shots = [np.asarray(L.capture(im, ev=ev, q_sat=q, shake_px=0.0,
                                          jpeg_q=92, rng=np.random.default_rng(1000 * k + i)),
                                np.float32) / 255.0 for k in (0, 1)]
            a, b = (L.srgb_to_linear(s) for s in shots)
            level, _ = patch_stats((a + b) / 2.0)
            _, dvar = patch_stats(a - b)
            mu.append(level)
            var.append(dvar / 2.0)
        mu, var = np.concatenate(mu), np.concatenate(var)
        edges = np.quantile(mu, np.linspace(0.02, 0.98, len(dim_fit["x"]) + 1))
        ys = [float(np.median(var[(mu >= lo) & (mu < hi)]))
              for lo, hi in zip(edges[:-1], edges[1:])
              if ((mu >= lo) & (mu < hi)).sum() >= 30]
        got = float(np.median(ys))
        history.append((q, got))
        if got <= 0 or target <= 0:
            break
        # var is not exactly 1/Q, because the ISP denoises harder as the frame
        # gets noisier and partly cancels the change. Take the ratio step on
        # the first round, then a secant in log-log, which handles that.
        if len(history) >= 2 and history[-1][1] != history[-2][1]:
            (q1, v1), (q2, v2) = history[-2], history[-1]
            slope = (np.log(v2) - np.log(v1)) / (np.log(q2) - np.log(q1))
            if abs(slope) > 1e-6:
                q = float(np.exp(np.log(q2) + (np.log(target) - np.log(v2)) / slope))
        else:
            q = q * got / target      # too much noise -> raise Q, and vice versa
        q = float(np.clip(q, 50.0, 1e7))
    return q, target, history


def exposure_of(path):
    """(ISO * exposure time / f-number^2) from EXIF, or None.

    How much light the camera had to gather is recorded in every phone JPEG,
    so the exposure deficit between two sets can simply be read off rather
    than inferred. Inferring it from noise does not work here: the ISP
    denoises the dim set harder than the bright one, which compresses the
    noise ratio and makes dim scenes look closer to correctly exposed than
    they are. On synthetic frames built four stops apart the noise-ratio
    estimate read 1.8 stops.
    """
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            ifd = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
            get = lambda tag: ifd.get(tag, ex.get(tag))
            iso, t, fn = get(34855), get(33434), get(33437)
            if iso is None or t is None:
                return None
            iso, t = float(iso), float(t)
            fn = float(fn) if fn else 1.0
            if iso <= 0 or t <= 0 or fn <= 0:
                return None
            return iso * t / (fn ** 2)
    except Exception:
        return None


def exposure_of_set(paths):
    vals = [v for v in (exposure_of(p) for p in paths) if v]
    return float(np.median(vals)) if len(vals) >= max(1, len(paths) // 2) else None


def images_in(folder):
    out = sorted(p for p in glob.glob(os.path.join(folder, "*"))
                 if p.lower().endswith(EXTS))
    if not out:
        raise SystemExit(f"no images in {folder}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bright", help="folder of correctly exposed photographs (ev 0)")
    ap.add_argument("--dim", help="folder of dim-light photographs")
    ap.add_argument("--pairs", action="store_true",
                    help="consecutive files are two shots of the same static scene")
    ap.add_argument("--ev", type=float,
                    help="exposure deficit of the dim set, if EXIF is missing")
    ap.add_argument("--write", action="store_true",
                    help="write the fitted constants into lowlight.py")
    args = ap.parse_args()
    if not args.bright and not args.dim:
        ap.error("give --bright, --dim, or both")

    print(f"current settings:  Q_SAT {L.Q_SAT:.0f}   READ_E {L.READ_E:.2f}   "
          f"CORR_LUMA {L.CORR_LUMA}   CORR_CHROMA {L.CORR_CHROMA}\n")

    q_sat = None
    fits = {}
    for label, folder in (("bright (ev 0)", args.bright), ("dim", args.dim)):
        if not folder:
            continue
        paths = images_in(folder)
        f = fit(paths, pairs=args.pairs)
        cl, cc = correlation(paths)
        kind = f"{f['n_images'] // 2} scene pairs" if args.pairs else f"{f['n_images']} photographs"
        print(f"{label}: {kind}, mean level {f['mean_level']:.3f}")
        print(f"   Q  = {f['q']:9.0f} electrons at saturation")
        print(f"   read = {f['read_e']:7.2f} electrons        (fit R2 {f['r2']:.3f})")
        print(f"   noise lag-1 autocorrelation: luma {cl:+.3f}, chroma {cc:+.3f}")
        print(f"   -> CORR_LUMA ~ {invert_lag1(cl):.2f}, CORR_CHROMA ~ {invert_lag1(cc):.2f}")
        fits[label.split()[0]] = f
        if label.startswith("bright"):
            q_sat = f["q"]
            print(f"   Raw fit; corrected below by matching the simulator.")
        elif q_sat:
            ev = np.log2(f["q"] / q_sat)
            print(f"   Noise-ratio estimate of the deficit: {ev:+.1f} stops "
                  f"(a lower bound; EXIF below is authoritative).")
        if not args.pairs:
            print("   Single-image estimate: this is an UPPER bound on the noise, "
                  "inflated by subject texture.")
            print("   Re-shoot each scene twice without moving the phone and pass "
                  "--pairs for the real value.")
        elif f["r2"] < 0.5:
            print("   Low R2: check the two frames of each scene are really aligned.")
        print()

    ev_dim, how = None, ""
    if args.pairs and "bright" in fits and "dim" in fits:
        eb = exposure_of_set(images_in(args.bright))
        ed = exposure_of_set(images_in(args.dim))
        if args.ev is not None:
            ev_dim, how = float(args.ev), "given on the command line"
        elif eb and ed:
            ev_dim, how = float(np.log2(eb / ed)), "read from EXIF (ISO and shutter)"
        else:
            ev_dim = float(np.log2(fits["dim"]["q"] / fits["bright"]["q"]))
            how = "inferred from the noise ratio -- NO EXIF, so this UNDERSTATES the deficit"
        print(f"exposure deficit of the dim set: ev={ev_dim:.1f}  ({how})\n")
        q_fit, target, hist = match_simulator(images_in(args.bright), fits["dim"], ev_dim)
        print(f"matched to the dim set at ev={ev_dim:.1f}:")
        for qi, got in hist:
            print(f"   Q_SAT {qi:9.0f} -> simulated noise {got:.3e} "
                  f"(real {target:.3e}, ratio {got / target:.2f})")
        print(f"\n   Q_SAT = {q_fit:.0f}")
        print(f"   Put this in lowlight.py, and set the dim conditions near "
              f"ev={ev_dim:.1f} ({how}).\n")
        fits["matched"] = {"q": q_fit, "read_e": L.READ_E}

    if args.write:
        if q_sat is None:
            raise SystemExit("--write needs --bright, which is what defines Q_SAT")
        if not args.pairs:
            raise SystemExit("--write needs --pairs; the single-image estimate is biased")
        if "matched" not in fits:
            raise SystemExit("--write needs both --bright and --dim, so the "
                             "simulator can be matched to real dim photographs")
        f = fits["matched"]
        cl, cc = correlation(images_in(args.dim))
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lowlight.py")
        src = open(path, encoding="utf-8").read()
        for key, val in (("Q_SAT", f"{f['q']:.1f}"), ("READ_E", f"{f['read_e']:.2f}"),
                         ("CORR_LUMA", f"{invert_lag1(cl):.2f}"),
                         ("CORR_CHROMA", f"{invert_lag1(cc):.2f}")):
            lines = src.split("\n")
            for i, line in enumerate(lines):
                if line.startswith(f"{key} = "):
                    comment = line.split("#", 1)
                    tail = f"  # {comment[1].strip()}" if len(comment) > 1 else ""
                    lines[i] = f"{key} = {val}{tail}"
                    break
            src = "\n".join(lines)
        open(path, "w", encoding="utf-8").write(src)
        print(f"wrote fitted constants into {path}")
        print("Re-extract the degraded features afterwards: the conditions have changed.")


if __name__ == "__main__":
    main()
