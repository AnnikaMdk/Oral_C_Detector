"""
Shortcut and robustness check for the experiments winner (DINOv2 + OCSVM).

The oral photos, face crops and skin photos reached the pipeline with
different compression histories (JPEG->JPEG, JPEG->PNG->JPEG, PNG->JPEG).
A sensitive backbone could separate the classes on those low-level traces
rather than on content. This re-scores every test image after the SAME
degradation is applied to all of them. If performance holds, the model is
reading content; if it collapses, it was leaning on compression artefacts.

It also renders the winner's worst false acceptances and false rejections.

    python robustness_check.py

Needs experiments.py test to have run (winner.joblib). Outputs go to
v2_work/experiments/robustness/.
"""

import io
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import experiments as ex
from run_pipeline import CONFIG, work

OUT = ex.exp("robustness")


def jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# Every degradation ends in a fresh JPEG encode, so all images - oral, face
# crop or skin - leave with an identical last compression step.
DEGRADATIONS = {
    "jpeg_q30": lambda im: jpeg(im, 30),
    "blur_r2": lambda im: jpeg(im.filter(ImageFilter.GaussianBlur(2)), 60),
    "half_res": lambda im: jpeg(im.resize((112, 112), Image.BICUBIC)
                                 .resize((224, 224), Image.BICUBIC), 60),
    "dark_0.5": lambda im: jpeg(ImageEnhance.Brightness(im).enhance(0.5), 60),
}


def degraded_features(paths, fn, name):
    import torch
    from torchvision import transforms

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(ex.MEAN, ex.STD)])
    fwd = ex.build_backbone(name)
    out, t0 = [], time.time()
    with torch.no_grad():
        for s in range(0, len(paths), 64):
            batch = torch.stack([tf(fn(ex.load_rgb(p))) for p in paths[s:s + 64]])
            out.append(fwd(batch).numpy())
    print(f"    {len(paths)} images in {time.time() - t0:.0f}s", flush=True)
    return np.vstack(out).astype(np.float32)


def grid(rows, title, fname):
    rows = rows.head(18)
    if not len(rows):
        return
    fig, axes = plt.subplots(3, 6, figsize=(13, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
        im = ex.load_rgb(r["path"])
        im.thumbnail((200, 200))
        ax.imshow(im)
        ax.set_title(f"{r['tier'] if r['label'] == 0 else r['source']}\n{r['score']:+.2f}",
                     fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=90)
    plt.close(fig)


def main():
    import joblib
    from sklearn.metrics import roc_auc_score

    os.makedirs(OUT, exist_ok=True)
    bundle = joblib.load(ex.exp("winner.joblib"))
    if bundle["detector"] != "ocsvm_mi":
        raise SystemExit("This check expects the OCSVM winner.")
    name, thr = bundle["backbone"], bundle["threshold"]
    sc, top, model = bundle["scaler"], bundle["feature_indices"], bundle["model"]
    score = lambda Z: model.decision_function(sc.transform(Z)[:, top])

    manifest = pd.read_csv(work("manifest.csv"))
    test = (manifest["role"] == "test").values
    tm = manifest[test].reset_index(drop=True)
    y = tm["label"].values
    print(f"winner: {name}; threshold {thr:+.4f}; test images {len(tm)}")

    X = np.load(ex.exp(f"features_{name}.npy"))[test]
    base = score(X)
    tm["score"] = base

    def summary(s, label):
        pred = s > thr
        return {"condition": label,
                "recall": float(pred[y == 1].mean()),
                "false_acceptance": float(pred[y == 0].mean()),
                "auc": roc_auc_score(y, s),
                "skin_face_accepted": float(pred[(y == 0) & (tm["tier"] == "skin_face").values].mean()),
                "mouth_closed_accepted": float(pred[(y == 0) & (tm["tier"] == "mouth_closed").values].mean())}

    rows = [summary(base, "original")]
    for label, fn in DEGRADATIONS.items():
        cache = os.path.join(OUT, f"features_{name}_{label}.npy")
        if os.path.exists(cache):
            Xd = np.load(cache)
        else:
            print(f"  {label}")
            Xd = degraded_features(tm["encoded"].tolist(), fn, name)
            np.save(cache, Xd)
        rows.append(summary(score(Xd), label))

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\nSame threshold throughout (set on clean CV negatives):")
    print(table.round(3).to_string(index=False))
    table.to_csv(os.path.join(OUT, "degradation.csv"), index=False)

    fa = tm[(y == 0) & (base > thr)].sort_values("score", ascending=False)
    fr = tm[(y == 1) & (base <= thr)].sort_values("score")
    grid(fa, f"False acceptances ({len(fa)} total), most confident first", "false_accept.png")
    grid(fr, f"False rejections ({len(fr)} total), most confident first", "false_reject.png")
    print(f"\nfalse acceptances by tier: {fa['tier'].value_counts().to_dict()}")
    print(f"false rejections by source: {fr['source'].value_counts().to_dict()}")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
