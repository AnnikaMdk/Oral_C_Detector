"""
Extract DINOv2 features for every test image under every degradation.

    python run_degradations.py            compute what is missing
    python run_degradations.py --only low_light blur_r3

Features are cached per condition in v2_work/experiments/robustness/, next to
the four the original robustness check made (same file names, same recipe),
so those are reused. About 3 minutes per condition on CPU for 3,725 images.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import ROBUST, WORK, backbone, embed
from degrade import DEGRADATIONS


def cache_path(name):
    return os.path.join(ROBUST, f"features_dinov2_small_{name}.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    os.makedirs(ROBUST, exist_ok=True)
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    paths = m.loc[m["role"] == "test", "encoded"].tolist()
    todo = [n for n in (args.only or DEGRADATIONS) if not os.path.exists(cache_path(n))]
    print(f"{len(paths)} test images; {len(todo)} conditions to compute: {todo}", flush=True)
    if not todo:
        return

    base = [Image.open(p).convert("RGB") for p in paths]
    model = backbone()
    for name in todo:
        t0 = time.time()
        fn = DEGRADATIONS[name][2]
        X = embed(model, [fn(im) for im in base])
        np.save(cache_path(name), X)
        print(f"  {name:20s} {X.shape}  {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
