"""
Features for the v3 experiments (items 6 and 7 of the improvement list).

One DINOv2-small forward pass gives both
  cls   - the CLS token (pooler_output), what the current model uses (384)
  patch - the mean of the 256 patch tokens, which keeps more local texture (384)
The v3 "cls+patch" representation is their concatenation (768), as in DINOv2's
own linear-probe evaluation.

Phases (each cached, so the script resumes where it stopped):
  manifest  every image in manifest.csv (train, CV and test)
  aug       2 strongly lighting-augmented copies of every training oral photo
  degraded  the 18 degraded copies of the test set (same recipes as the report)
  cvdeg     4 degraded copies (low light, very dark, night, blur r2) of the
            training oral photos and CV non-oral images, so model selection
            can reward robustness without looking at the test set

    python extract_v3.py                 all phases
    python extract_v3.py --phase aug

Outputs: v2_work/experiments/v3/
"""

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from common import MEAN, STD, WORK, backbone
from degrade import DEGRADATIONS, colour_cast, _img, jpeg

V3 = os.path.join(WORK, "experiments", "v3")
AUG_COPIES = 2
CV_DEGRADATIONS = ["low_light", "dark_0.25", "night_2700K_dim", "blur_r2"]
SIZE = 224


def v3(*p):
    return os.path.join(V3, *p)


def embed_both(model, images, batch=32):
    import torch
    cls, patch = [], []
    with torch.inference_mode():
        for s in range(0, len(images), batch):
            a = np.stack([(np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
                          for im in images[s:s + batch]])
            h = model(pixel_values=torch.from_numpy(a.transpose(0, 3, 1, 2).copy())).last_hidden_state
            cls.append(h[:, 0].numpy())
            patch.append(h[:, 1:].mean(1).numpy())
    return np.vstack(cls).astype(np.float32), np.vstack(patch).astype(np.float32)


def save_both(name, cls, patch):
    np.save(v3(f"{name}_cls.npy"), cls)
    np.save(v3(f"{name}_patch.npy"), patch)


def done(name):
    return os.path.exists(v3(f"{name}_cls.npy")) and os.path.exists(v3(f"{name}_patch.npy"))


# ---- strong lighting augmentation -------------------------------------------

_yy, _xx = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)


def augment_v2(im, seed):
    """Lighting augmentation, deliberately stronger than the v1 recipe
    (brightness 0.7-1.3) and randomised, so it is not the report's fixed
    degradations replayed. Per copy:
      brightness  0.15-1.25, skewed dark (half the copies below 0.5)
      colour      light at 2400-8000 K, 30-100% of the full cast
      uneven      50%: a random-direction gradient or an off-centre spotlight
      noise       sensor noise that grows as the image gets darker
      blur        30%: slight blur, radius 0.3-1.2 (dim light, slow shutter)
      jpeg        quality 50-90
    """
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

    out = _img(a)
    if rng.random() < 0.3:
        out = out.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.2))))
    return jpeg(out, int(rng.integers(50, 91)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["manifest", "aug", "degraded", "cvdeg"], nargs="*")
    args = ap.parse_args()
    phases = args.phase or ["manifest", "aug", "degraded", "cvdeg"]

    os.makedirs(v3("aug"), exist_ok=True)
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    model = backbone()

    if "manifest" in phases and not done("manifest"):
        t0 = time.time()
        ims = [Image.open(p).convert("RGB") for p in m["encoded"]]
        cls, patch = embed_both(model, ims)
        ref = np.load(os.path.join(WORK, "features.npy"))
        print(f"manifest {cls.shape} in {time.time() - t0:.0f}s; "
              f"CLS vs features.npy max diff {np.abs(cls - ref).max():.2e}", flush=True)
        save_both("manifest", cls, patch)

    if "aug" in phases and not done("aug"):
        t0 = time.time()
        tr = m[m["role"] == "train"]
        rows, ims = [], []
        for r in tr.itertuples():
            base = Image.open(r.encoded).convert("RGB")
            for k in range(AUG_COPIES):
                seed = int(hashlib.md5(f"{r.path}|{k}|aug-v2".encode()).hexdigest()[:8], 16)
                dest = v3("aug", hashlib.md5(f"{r.path}|{k}|aug-v2".encode()).hexdigest() + ".jpg")
                im = augment_v2(base, seed)
                if not os.path.exists(dest):
                    im.save(dest, "JPEG", quality=95)
                ims.append(im)
                rows.append({"path": r.path, "encoded": dest, "group_id": r.group_id,
                             "source": r.source, "copy": k})
        pd.DataFrame(rows).to_csv(v3("aug_manifest.csv"), index=False)
        cls, patch = embed_both(model, ims)
        save_both("aug", cls, patch)
        print(f"aug {cls.shape} in {time.time() - t0:.0f}s", flush=True)

    if "degraded" in phases:
        test = m.loc[m["role"] == "test", "encoded"].tolist()
        base = [Image.open(p).convert("RGB") for p in test]
        for name, (_, _, fn) in DEGRADATIONS.items():
            if done(f"deg_{name}"):
                continue
            t0 = time.time()
            cls, patch = embed_both(model, [fn(im) for im in base])
            save_both(f"deg_{name}", cls, patch)
            print(f"deg_{name:18s} {cls.shape} in {time.time() - t0:.0f}s", flush=True)
    if "cvdeg" in phases:
        cvimg = m.loc[m["role"].isin(["train", "cv"]), "encoded"].tolist()
        base = None
        for name in CV_DEGRADATIONS:
            if done(f"cvdeg_{name}"):
                continue
            base = base or [Image.open(p).convert("RGB") for p in cvimg]
            t0 = time.time()
            cls, patch = embed_both(model, [DEGRADATIONS[name][2](im) for im in base])
            save_both(f"cvdeg_{name}", cls, patch)
            print(f"cvdeg_{name:16s} {cls.shape} in {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
