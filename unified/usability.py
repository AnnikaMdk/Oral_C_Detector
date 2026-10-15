"""
Optional: compare the app's decisions with the human usability labels of the
384 notebook (Sankirthan, Oral_Quality_384_Complete).

That notebook labels each original photo for blur usability, light usability
and oral relevance (1 acceptable, 0 unacceptable, -1 unknown). Its labels.csv
holds the labels by its own image id; its inventory.csv maps id -> pixel_hash,
where pixel_hash = sha256 of "<width>,<height>:" + the EXIF-rotated RGB bytes.
The same hash is computed here for our original files, so labels are matched
by exact image content, never by file name.

Set ORAL_USABILITY_LABELS and ORAL_USABILITY_INVENTORY to those two files.
Only the ORIGINAL photos can be matched; the notebook's synthetic variants do
not exist here.
"""

import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from . import config as C


def pixel_hash(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return hashlib.sha256(f"{im.width},{im.height}:".encode() + im.tobytes()).hexdigest()


def available():
    return bool(C.USABILITY_LABELS and C.USABILITY_INVENTORY and
                os.path.exists(C.USABILITY_LABELS) and os.path.exists(C.USABILITY_INVENTORY))


def run(sets, models):
    """Agreement between the human labels and the app's clean-photo decisions."""
    if not available():
        return None
    lab = pd.read_csv(C.USABILITY_LABELS, dtype={"id": str})
    inv = pd.read_csv(C.USABILITY_INVENTORY, dtype={"id": str}, usecols=["id", "pixel_hash"])
    lab = lab.merge(inv, on="id", how="inner")
    for t in ["oral", "blur", "light"]:
        lab[t] = pd.to_numeric(lab[t], errors="coerce").fillna(-1).astype(int)
    lab = lab[(lab[["oral", "blur", "light"]] >= 0).any(axis=1)].drop_duplicates("pixel_hash")

    cache = C.out("usability", "our_pixel_hashes.csv")
    d = sets["test"]
    if os.path.exists(cache):
        h = pd.read_csv(cache)
    else:
        h = pd.DataFrame({"key": d.key, "pixel_hash": [pixel_hash(p) for p in d.path]})
        h.to_csv(cache, index=False)
    dec, _ = models.decisions("v3", "test", "clean")
    ours = h.assign(decision=dec, label=d.label.values)
    m = ours.merge(lab[["pixel_hash", "oral", "blur", "light"]], on="pixel_hash", how="inner")
    rows = []
    for t in ["blur", "light", "oral"]:
        k = m[m[t] >= 0]
        for v in [1, 0]:
            part = k[k[t] == v]
            if len(part):
                rows.append({"human label": f"{t} = {'usable' if v else 'unusable'}", "matched photos": len(part),
                             **{o: float((part.decision == o).mean()) for o in
                                ["accept", "retake_quality", "retake_unsure", "reject"]}})
    out = pd.DataFrame(rows)
    out.to_csv(C.out("usability", "agreement.csv"), index=False)
    return {"labelled_in_notebook": int(len(lab)), "matched_in_test": int(len(m)), "table": out}
