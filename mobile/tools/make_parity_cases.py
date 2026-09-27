"""
Reference cases for the Kotlin parity test (app/src/test/.../ParityTest.kt).

For a stratified sample of test images it records what the Python app does:
the Pillow 224x224 crop before the JPEG round trip (PNG), the model input
after it (the pipeline's encoded JPEG), the quality measurements and the
reference score. Written to v2_work/mobile_parity/ because the images are
dataset images; the test is skipped on machines without that folder.

    python make_parity_cases.py [--n 300]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis"))
sys.path.insert(0, os.path.join(REPO, "app"))
from common import WORK  # noqa: E402
from predictor import shorter_side_center_crop  # noqa: E402
from quality import measure  # noqa: E402

OUT = os.path.join(WORK, "mobile_parity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    test = m[m["role"] == "test"].reset_index(drop=True)
    ref = np.load(os.path.join(HERE, "reference_scores.npy"))
    test["ref_score"] = ref
    # Half oral, half non-oral, and every image near the thresholds.
    pick = pd.concat([test[test["label"] == 1].sample(args.n // 2, random_state=0),
                      test[test["label"] == 0].sample(args.n // 2, random_state=0)])

    rows = []
    for i, r in pick.iterrows():
        # Only JPEG/PNG originals without EXIF rotation: the JVM test decodes with ImageIO.
        with Image.open(r["path"]) as im:
            if im.format not in ("JPEG", "PNG") or im.getexif().get(0x0112, 1) != 1:
                continue
            crop = shorter_side_center_crop(ImageOps.exif_transpose(im).convert("RGB"), 256, 224)
        crop_png = os.path.join(OUT, f"{i}_crop.png")
        crop.save(crop_png)
        q = measure(Image.open(r["encoded"]).convert("RGB"))
        rows.append({"original": r["path"], "crop_png": crop_png, "encoded": r["encoded"],
                     "label": int(r["label"]), "tier": r["tier"], "ref_score": r["ref_score"], **q})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cases.tsv"), index=False, sep="\t")
    print(f"{len(df)} cases -> {OUT}")


if __name__ == "__main__":
    main()
