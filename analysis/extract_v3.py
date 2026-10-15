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
from degrade import DEGRADATIONS, REALISTIC_CV, colour_cast, _img, jpeg
import lowlight as LL

V3 = os.path.join(WORK, "experiments", "v3")
AUG_COPIES = 2
CV_DEGRADATIONS = ["low_light", "dark_0.25", "night_2700K_dim", "blur_r2"]
# The photometrically correct counterparts; extracted under cvdeg_ names too,
# so model selection can be scored against either set.
CV_DEGRADATIONS_REALISTIC = REALISTIC_CV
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


def augment_v3(im, seed):
    """Lighting augmentation as a simulated capture rather than a pixel recipe.

    Same simulator as the realistic degradations, but every parameter is drawn
    from a continuous range wider than any fixed test condition, so the model
    is not handed the exact recipe it will be tested on. In particular the
    sensor constant itself is jittered: phones differ, and a model that locks
    onto one noise level has learnt the simulator rather than low light.

      ev          -7 to -0.5 stops, skewed dim (not every photo is badly lit)
      colour      2400-7500 K, auto white balance removing 60-100% of it
      gain        sometimes capped, leaving the frame dark as well as noisy
      falloff     always some: a cavity lit from the camera, never evenly
      defocus     half the copies, 1.5-5 px, because autofocus fails in the dark
      collapse    70%: highlights clipped and blacks crushed by auto-exposure
      shake       0-7 px, present in about half the copies
      vignette    torch-style falloff in about 40%
      sensor      Q_SAT jittered 0.5x-2x, read noise 1-4 e-
      jpeg        quality 50-90
    """
    rng = np.random.default_rng(seed)
    dim = rng.random() < 0.65
    ev = float(rng.uniform(-7.0, -3.0)) if dim else float(rng.uniform(-3.0, -0.5))
    cap = rng.random() < 0.3
    return LL.capture(
        im,
        ev=ev,
        kelvin=float(rng.uniform(2400, 7500)),
        wb_correct=float(rng.uniform(0.6, 1.0)),
        max_gain=float(rng.uniform(2.0, 8.0)) if cap else None,
        shake_px=float(rng.uniform(1.0, 7.0)) if rng.random() < 0.5 else 0.0,
        shake_angle=float(rng.uniform(0, np.pi)),
        falloff=float(rng.uniform(0.3, 1.3)),
        defocus_px=float(rng.uniform(1.5, 5.0)) if rng.random() < 0.5 else 0.0,
        collapse=bool(rng.random() < 0.7),
        vignette=float(rng.uniform(0.25, 0.6)) if rng.random() < 0.4 else 0.0,
        vignette_centre=(float(rng.uniform(0.35, 0.65)), float(rng.uniform(0.35, 0.65))),
        q_sat=float(LL.Q_SAT * rng.uniform(0.5, 2.0)),
        read_e=float(rng.uniform(1.0, 4.0)),
        sharpen=float(rng.uniform(0.3, 0.9)),
        jpeg_q=int(rng.integers(50, 91)),
        rng=rng,
    )


AUG_RECIPES = {"v2": (augment_v2, "aug"), "v3": (augment_v3, "aug3")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["manifest", "aug", "degraded", "cvdeg"], nargs="*")
    ap.add_argument("--aug", choices=list(AUG_RECIPES), default="v2",
                    help="augmentation recipe; v3 is the simulated capture, cached separately")
    ap.add_argument("--cvdeg", choices=["v1", "realistic", "both"], default="v1",
                    help="which degraded copies of the CV images to extract")
    args = ap.parse_args()
    phases = args.phase or ["manifest", "aug", "degraded", "cvdeg"]
    aug_fn, aug_name = AUG_RECIPES[args.aug]
    cv_conditions = {"v1": CV_DEGRADATIONS,
                     "realistic": CV_DEGRADATIONS_REALISTIC,
                     "both": CV_DEGRADATIONS + CV_DEGRADATIONS_REALISTIC}[args.cvdeg]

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

    if "aug" in phases and not done(aug_name):
        t0 = time.time()
        tr = m[m["role"] == "train"]
        tag = f"aug-{args.aug}"
        os.makedirs(v3(aug_name), exist_ok=True)
        rows, ims = [], []
        for r in tr.itertuples():
            base = Image.open(r.encoded).convert("RGB")
            for k in range(AUG_COPIES):
                key = hashlib.md5(f"{r.path}|{k}|{tag}".encode()).hexdigest()
                dest = v3(aug_name, key + ".jpg")
                im = aug_fn(base, int(key[:8], 16))
                if not os.path.exists(dest):
                    im.save(dest, "JPEG", quality=95)
                ims.append(im)
                rows.append({"path": r.path, "encoded": dest, "group_id": r.group_id,
                             "source": r.source, "copy": k})
        pd.DataFrame(rows).to_csv(v3(f"{aug_name}_manifest.csv"), index=False)
        cls, patch = embed_both(model, ims)
        save_both(aug_name, cls, patch)
        print(f"{aug_name} {cls.shape} in {time.time() - t0:.0f}s", flush=True)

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
        for name in cv_conditions:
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
