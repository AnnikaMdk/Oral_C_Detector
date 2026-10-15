"""
Colour / brightness normalisation experiment: does matching every photo to a
template of the training oral photos, before the model, help in low light,
and what does it cost on non-oral images?

Methods (template built from the 2,667 TRAINING oral photos only):
  none      the shipped pipeline
  hist      per-channel histogram matching to the average training-oral histogram
  reinhard  Reinhard colour transfer: match the mean and s.d. of each Lab channel
            to the training-oral average

Normalisation is applied at inference only; the shipped v3 model is unchanged.
The quality check runs on the photo as taken (before normalisation), as it would
in the app, so a too-dark photo is still sent to retake.

Two threshold settings per method:
  shipped     the app's accept / reject thresholds as they are
  recal       re-calibrated on normalised CV non-oral images at the same
              1% / 2% CV false-acceptance rates as calibrate_app.py

Evaluated on: the 995 / 2,730 oral / non-oral test images, and the 200 LOL-dim
oral test photos (uncorrected and auto-exposed).

    python colournorm_experiment.py
Output: V4/colournorm/ (cached features, results.csv, per-image scores)
"""

import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import quality                                    # noqa: E402
from predictor import MEAN, STD, OralGatekeeper    # noqa: E402

WORK = "E:/IISC/Progress/v2_work"
SIM = "E:/IISC/V4/lowlight/lol_sim_oral"
OUT = "E:/IISC/V4/colournorm"
METHODS = ["none", "hist", "reinhard"]


# ---- templates -------------------------------------------------------------

def build_templates(paths):
    hist = np.zeros((3, 256))
    lab_mean, lab_std = [], []
    for p in paths:
        a = np.asarray(Image.open(p).convert("RGB"))
        for c in range(3):
            hist[c] += np.bincount(a[..., c].ravel(), minlength=256)
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
        lab_mean.append(lab.mean(0))
        lab_std.append(lab.std(0))
    cdf = np.cumsum(hist, 1)
    cdf /= cdf[:, -1:]
    return {"cdf": cdf, "lab_mean": np.mean(lab_mean, 0), "lab_std": np.mean(lab_std, 0)}


def normalise(im, method, t):
    if method == "none":
        return im
    a = np.asarray(im.convert("RGB"))
    if method == "hist":
        out = np.empty_like(a)
        for c in range(3):
            h = np.bincount(a[..., c].ravel(), minlength=256).astype(np.float64)
            src = np.cumsum(h) / h.sum()
            lut = np.interp(src, t["cdf"][c], np.arange(256))
            out[..., c] = np.clip(np.round(lut), 0, 255).astype(np.uint8)[a[..., c]]
        return Image.fromarray(out)
    if method == "reinhard":
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float64)
        m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0)
        lab = (lab - m) / np.maximum(s, 1e-3) * t["lab_std"] + t["lab_mean"]
        return Image.fromarray(cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))
    raise ValueError(method)


# ---- scoring ---------------------------------------------------------------

def embed(g, images, batch=32):
    torch = g.torch
    out = []
    with torch.inference_mode():
        for s in range(0, len(images), batch):
            x = np.stack([(np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD for im in images[s:s + batch]])
            h = g.backbone(pixel_values=torch.from_numpy(x.transpose(0, 3, 1, 2).copy())).last_hidden_state
            out.append(np.hstack([h[:, 0].numpy(), h[:, 1:].mean(1).numpy()]))
    return np.vstack(out)


def scores(g, name, method, paths, t):
    cache = os.path.join(OUT, f"feat_{name}_{method}.npy")
    if os.path.exists(cache):
        f = np.load(cache)
    else:
        t0 = time.time()
        f = np.vstack([embed(g, [normalise(Image.open(p).convert("RGB"), method, t) for p in paths[s:s + 256]])
                       for s in range(0, len(paths), 256)])
        np.save(cache, f)
        print(f"  {name:10s} {method:9s} {len(paths)} images in {time.time() - t0:.0f}s", flush=True)
    return g.svm.decision_function(g.scaler.transform(f)[:, g.top])


def main():
    os.makedirs(OUT, exist_ok=True)
    g = OralGatekeeper()
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    idx = pd.read_csv(os.path.join(SIM, "index_test.csv"))
    sets = {
        "cv_nonoral": m[(m.role == "cv") & (m.label == 0)].encoded.tolist(),
        "test_oral": m[(m.role == "test") & (m.label == 1)].encoded.tolist(),
        "test_nonoral": m[(m.role == "test") & (m.label == 0)].encoded.tolist(),
        "lol_dark": [os.path.join(SIM, "oral_test_dark", f) for f in idx.file],
        "lol_auto": [os.path.join(SIM, "oral_test_autoexposed", f) for f in idx.file],
    }
    test_tiers = m[(m.role == "test") & (m.label == 0)].tier.values

    tfile = os.path.join(OUT, "templates.npz")
    if os.path.exists(tfile):
        t = dict(np.load(tfile))
    else:
        t = build_templates(m[m.role == "train"].encoded.tolist())
        np.savez(tfile, **t)

    # Quality check on the photo as taken, once per image (independent of method).
    qok = {}
    for name, paths in sets.items():
        if name != "cv_nonoral":
            qok[name] = np.array([quality.check(Image.open(p).convert("RGB"), g.limits)[0] for p in paths])

    rows, per_image = [], []
    for method in METHODS:
        s = {name: scores(g, name, method, paths, t) for name, paths in sets.items()}
        thr = {"shipped": (g.accept_t, g.reject_t),
               "recal": (float(np.quantile(s["cv_nonoral"], 0.99)), float(np.quantile(s["cv_nonoral"], 0.98)))}
        for tname, (acc, rej) in thr.items():
            row = {"method": method, "thresholds": tname, "accept_t": acc, "reject_t": rej,
                   "cv_nonoral_accept": float((s["cv_nonoral"] > acc).mean())}
            for name in ["test_oral", "test_nonoral", "lol_dark", "lol_auto"]:
                sc, ok = s[name], qok[name]
                row[f"{name}_accept"] = float((ok & (sc > acc)).mean())
                row[f"{name}_retake"] = float((~ok | ((sc > rej) & (sc <= acc))).mean())
                row[f"{name}_reject"] = float((ok & (sc <= rej)).mean())
                row[f"{name}_model_accept"] = float((sc > acc).mean())
            rows.append(row)
        for name in ["test_oral", "test_nonoral", "lol_dark", "lol_auto"]:
            per_image.append(pd.DataFrame({"set": name, "method": method, "path": sets[name], "score": s[name],
                                           "quality_ok": qok[name],
                                           "tier": test_tiers if name == "test_nonoral" else ""}))
        print(f"{method} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "results.csv"), index=False)
    pd.concat(per_image).to_csv(os.path.join(OUT, "scores.csv"), index=False)
    with open(os.path.join(OUT, "thresholds.json"), "w") as fh:
        json.dump(res[["method", "thresholds", "accept_t", "reject_t"]].to_dict("records"), fh, indent=1)

    pd.set_option("display.width", 250)
    show = res.copy()
    for c in show.columns:
        if c.endswith(("accept", "retake", "reject")) and c != "thresholds":
            show[c] = (100 * show[c]).round(1)
    print(show.drop(columns=["accept_t", "reject_t"]).to_string(index=False))


if __name__ == "__main__":
    main()
