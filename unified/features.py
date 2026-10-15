"""
Image sets, frozen-backbone features and quality measurements, all cached.

A job is (image set, condition). It makes every model input once, then for
each requested normalization stores the quality measurements the app's check
would see and the features of each requested backbone. Caches are keyed by
set, condition, normalization and backbone, so an interrupted run resumes.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import images as I

DIMS = {"dino": 768, "convnext": 768}


# ---- image sets -------------------------------------------------------------------

def image_sets(quick=0):
    m = pd.read_csv(os.path.join(C.WORK, "manifest.csv"))
    m = m.assign(key=m["path"], group=m["group_id"].astype(str), exif=False)
    cols = ["key", "path", "label", "tier", "source", "group", "exif", "encoded"]
    sets = {
        "test": m[m.role == "test"][cols],
        "cv_nonoral": m[(m.role == "cv") & (m.label == 0)][cols],
        "train_oral": m[m.role == "train"][cols],
    }
    lab = pd.read_csv(os.path.join(C.GENERATED_DIR, "labels.csv"))
    sets["generated"] = pd.DataFrame({
        "key": lab.file, "path": [os.path.join(C.GENERATED_DIR, f) for f in lab.file],
        "label": (lab.label == "oral").astype(int), "tier": np.where(lab.label == "oral", "oral", "generated_non_oral"),
        "source": "generated", "group": lab.file, "exif": True, "encoded": ""})
    if quick:
        rng = np.random.default_rng(C.SEED)
        for k in ["test", "cv_nonoral", "train_oral"]:
            d = sets[k]
            parts = [g.iloc[np.sort(rng.choice(len(g), min(quick, len(g)), replace=False))]
                     for _, g in d.groupby("label")]
            sets[k] = pd.concat(parts)
    return {k: v.reset_index(drop=True) for k, v in sets.items()}


# ---- backbones ---------------------------------------------------------------------

_BB = {}


def backbone(name):
    if name not in _BB:
        import torch
        torch.set_num_threads(int(os.environ.get("ORAL_THREADS", 10)))
        if name == "dino":
            from transformers import AutoModel
            m = AutoModel.from_pretrained("facebook/dinov2-small").eval()

            def f(x):
                h = m(pixel_values=x).last_hidden_state
                return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
        elif name == "convnext":
            from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
            m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            m.classifier[2] = torch.nn.Identity()
            m.eval()
            f = m
        else:
            raise ValueError(name)
        _BB[name] = f
    return _BB[name]


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def embed(name, ims, batch=32):
    import torch
    f, out = backbone(name), []
    with torch.inference_mode():
        for s in range(0, len(ims), batch):
            x = np.stack([(np.asarray(im, np.float32) / 255 - MEAN) / STD for im in ims[s:s + batch]])
            out.append(f(torch.from_numpy(x.transpose(0, 3, 1, 2).copy())).float().numpy())
    return np.vstack(out) if out else np.zeros((0, DIMS[name]), np.float32)


# ---- jobs ---------------------------------------------------------------------------

def _paths(set_name, cond, norm, bb=None):
    return C.out("cache", set_name, cond, f"{norm}_{bb}.npy" if bb else f"{norm}_quality.csv")


def done(set_name, cond, spec):
    return all(os.path.exists(_paths(set_name, cond, n, b)) for n, bbs in spec.items() for b in bbs) and \
        all(os.path.exists(_paths(set_name, cond, n)) for n in spec)


def run_job(set_name, d, cond, spec, templates, limits, chunk=256):
    """spec: {norm: [backbones]}. Writes the caches; returns nothing."""
    if done(set_name, cond, spec):
        return
    t0 = time.time()
    feats = {(n, b): [] for n, bbs in spec.items() for b in bbs}
    qual = {n: [] for n in spec}
    info = []

    def make(r):
        im = I.crop224(r.path, exif=r.exif)
        return I.apply_condition(im, cond, r.key)

    rows = list(d.itertuples())
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(rows), chunk):
            made = list(pool.map(make, rows[s:s + chunk]))
            base = [m[0] for m in made]
            info += [m[1].get("lol_profile", -1) for m in made]
            for n, bbs in spec.items():
                pairs = [I.normalize(im, n, templates, limits["min_brightness"]) for im in base] if n != "none" \
                    else [(im, im) for im in base]
                for (_, chk) in pairs:
                    qual[n].append(I.quality.measure(chk))
                for b in bbs:
                    feats[(n, b)].append(embed(b, [p[0] for p in pairs]))
            print(f"    {set_name:10s} {cond:16s} {min(s + chunk, len(rows))}/{len(rows)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for (n, b), parts in feats.items():
        np.save(_paths(set_name, cond, n, b), np.vstack(parts).astype(np.float32))
    for n, q in qual.items():
        pd.DataFrame(q).assign(key=d.key.values, lol_profile=info).to_csv(_paths(set_name, cond, n), index=False)


def load(set_name, cond, norm, bb=None):
    if bb:
        return np.load(_paths(set_name, cond, norm, bb)).astype(np.float64)
    return pd.read_csv(_paths(set_name, cond, norm))


def plan(sets):
    """Every (set, condition, {norm: [backbones]}) job the analysis needs."""
    both = ["dino", "convnext"]
    jobs = []
    for cond in C.CONDITIONS:
        spec = {"none": both}
        if cond in C.NORM_CONDITIONS:
            spec.update({n: ["dino"] for n in ["hist", "reinhard", "gain"]})
        jobs.append(("test", cond, spec))
    jobs.append(("cv_nonoral", "clean", {"none": both, "hist": ["dino"], "reinhard": ["dino"], "gain": ["dino"]}))
    jobs.append(("train_oral", "clean", {"none": both}))
    # Development data for choosing a "too dark" limit (never the test set).
    for cond in ["lol_auto", "lol_dim"]:
        jobs.append(("train_oral", cond, {"none": ["dino"]}))
        jobs.append(("cv_nonoral", cond, {"none": ["dino"]}))
    jobs.append(("generated", "clean", {"none": both}))
    return [(s, c, spec) for s, c, spec in jobs if s in sets]


def verify_clean(sets, n=64):
    """The 'clean' path must reproduce the cached pipeline inputs exactly."""
    from PIL import Image
    d = sets["test"].head(n)
    diff = 0
    for r in d.itertuples():
        a = np.asarray(I.apply_condition(I.crop224(r.path), "clean", r.key)[0], np.int16)
        b = np.asarray(Image.open(r.encoded).convert("RGB"), np.int16)
        diff = max(diff, int(np.abs(a - b).max()))
    return diff
