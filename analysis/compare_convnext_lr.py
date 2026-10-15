"""
Fair comparison: Sankirthan's Stage 2 recipe (ConvNeXt-Tiny features +
logistic regression, C=0.1, balanced) vs our v3 (DINOv2 CLS+patch +
lighting augmentation + One-Class SVM), on the SAME images and split.

Protocol, identical for every model
  - fit on training oral photos (+ CV non-oral images for the supervised LR)
  - threshold: 2% of CV non-oral images accepted; for LR the CV scores are
    out-of-fold (grouped 5-fold) so the threshold is not set on images the
    model was fitted on
  - scored once on the held-out test set (995 oral, 2,730 non-oral)

Extra checks
  - leave-one-type-out: one kind of non-oral image is removed from training
    and threshold setting, then measured on the test set. This is the
    situation a gatekeeper meets in practice: non-oral images it never saw.
  - the 31 generated images in Generated-images/

Note: ConvNeXt features here use our centre crop (224), not his
resize-and-pad, so this compares backbone + classifier, not preprocessing.

    python compare_convnext_lr.py
"""

import io
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from common import GENERATED_DIR, REPORT_DIR, WORK, no_power_throttling
from extract_v3 import v3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import run_pipeline as rp  # noqa: E402

SEED, FAR = 42, 0.02
LEAVE_OUT = {"skin lesions": ["skin_face", "skin_body"],
             "mouths (closed / parted)": ["mouth_closed", "mouth_unclear"],
             "other face regions": ["cheek_left", "cheek_right", "nose_bridge", "forehead", "chin"]}


def lr_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                              max_iter=3000, random_state=SEED))


def fit_lr(X, pos, neg, fold):
    """Fit LR on pos+neg; return (model, out-of-fold scores of the negatives)."""
    idx = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    f = fold[idx]
    oof = np.zeros(len(idx))
    for k in np.unique(f):
        tr, va = f != k, f == k
        oof[va] = lr_model().fit(X[idx[tr]], y[tr]).decision_function(X[idx[va]])
    m = lr_model().fit(X[idx], y)
    return m, oof[len(pos):]


def fit_ocsvm(X, XA, pos, neg, aug_mask):
    """Our v3 recipe (variant D settings) with negatives limited to `neg`."""
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM
    sc = StandardScaler().fit(X[pos])
    mi = mutual_info_classif(np.vstack([sc.transform(X[pos]), sc.transform(X[neg])]),
                             np.r_[np.ones(len(pos)), np.zeros(len(neg))], random_state=SEED)
    top = np.argsort(mi)[::-1][:128]
    svm = OneClassSVM(kernel="rbf", nu=0.4, gamma=0.001).fit(sc.transform(np.vstack([X[pos], XA[aug_mask]]))[:, top])
    score = lambda Z: svm.decision_function(sc.transform(Z)[:, top])
    return score, score(X[neg])


def summarise(name, s_test, thr, y, tier, src):
    acc = s_test > thr
    from sklearn.metrics import roc_auc_score
    row = {"model": name, "test recall": acc[y == 1].mean(), "test false acceptance": acc[y == 0].mean(),
           "AUC": roc_auc_score(y, s_test)}
    for t in ["skin_face", "skin_body", "mouth_closed", "mouth_unclear"]:
        row[f"FA {t}"] = acc[(y == 0) & (tier == t)].mean()
    for s in ["smartom", "zaidpy"]:
        row[f"recall {s}"] = acc[(y == 1) & (src == s)].mean()
    return row


def main():
    no_power_throttling()
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    Xc = np.load(os.path.join(WORK, "experiments", "features_convnext_tiny.npy")).astype(np.float64)
    Xd = np.hstack([np.load(v3("manifest_cls.npy")), np.load(v3("manifest_patch.npy"))]).astype(np.float64)
    XdA = np.hstack([np.load(v3("aug_cls.npy")), np.load(v3("aug_patch.npy"))]).astype(np.float64)
    aug = pd.read_csv(v3("aug_manifest.csv"))

    pos = np.where(m["role"] == "train")[0]
    neg = np.where(m["role"] == "cv")[0]
    test = np.where(m["role"] == "test")[0]
    y, tier, src = m.loc[test, "label"].values, m.loc[test, "tier"].values, m.loc[test, "source"].values

    groups = m["group_id"].astype(str).values
    fold = np.full(len(m), -1)
    fold[np.r_[pos, neg]] = rp.assign_folds(np.r_[groups[pos], groups[neg]], 5, SEED)

    rows = []
    print("1. same test set, same 2% CV false-acceptance rule", flush=True)
    for fname, X in [("ConvNeXt-Tiny + LR (Sankirthan's recipe)", Xc), ("DINOv2 CLS+patch + LR", Xd)]:
        mdl, oof = fit_lr(X, pos, neg, fold)
        thr = np.quantile(oof, 1 - FAR)
        rows.append(summarise(fname, mdl.decision_function(X[test]), thr, y, tier, src))
        print("  ", rows[-1]["model"], f"recall {rows[-1]['test recall']:.3f}  FA {rows[-1]['test false acceptance']:.4f}", flush=True)
    score, s_neg = fit_ocsvm(Xd, XdA, pos, neg, np.ones(len(aug), bool))
    thr = np.quantile(s_neg, 1 - FAR)
    rows.append(summarise("DINOv2 CLS+patch + OCSVM (v3, ours)", score(Xd[test]), thr, y, tier, src))
    print("  ", rows[-1]["model"], f"recall {rows[-1]['test recall']:.3f}  FA {rows[-1]['test false acceptance']:.4f}", flush=True)
    same = pd.DataFrame(rows)

    print("2. leave one non-oral type out of training", flush=True)
    lo = []
    for label, tiers in LEAVE_OUT.items():
        keep = neg[~m.loc[neg, "tier"].isin(tiers).values]
        held = (y == 0) & np.isin(tier, tiers)
        for fname, fn in [("ConvNeXt-Tiny + LR", "lr_c"), ("DINOv2 + LR", "lr_d"), ("DINOv2 + OCSVM (v3)", "oc")]:
            if fn == "oc":
                sc_fn, s_keep = fit_ocsvm(Xd, XdA, pos, keep, np.ones(len(aug), bool))
                s = sc_fn(Xd[test])
            else:
                X = Xc if fn == "lr_c" else Xd
                mdl, s_keep = fit_lr(X, pos, keep, fold)
                s = mdl.decision_function(X[test])
            t = np.quantile(s_keep, 1 - FAR)
            acc = s > t
            lo.append({"left out of training": label, "model": fname,
                       "unseen type accepted": acc[held].mean(), "n unseen": int(held.sum()),
                       "seen types accepted": acc[(y == 0) & ~held].mean(),
                       "oral recall": acc[y == 1].mean()})
            print(f"   {label:26s} {fname:22s} unseen accepted {acc[held].mean():.3f}", flush=True)
    lo = pd.DataFrame(lo)

    print("3. generated images", flush=True)
    gen = generated(pos, neg, fold, Xc, Xd, XdA, aug)

    out = os.path.join(REPORT_DIR, "convnext_vs_ocsvm")
    os.makedirs(out, exist_ok=True)
    same.to_csv(os.path.join(out, "same_test.csv"), index=False)
    lo.to_csv(os.path.join(out, "leave_one_type_out.csv"), index=False)
    gen.to_csv(os.path.join(out, "generated.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n", same.round(4).to_string(index=False))
    print("\n", lo.round(4).to_string(index=False))
    print("\n", gen.to_string(index=False))


def generated(pos, neg, fold, Xc, Xd, XdA, aug):
    import torch
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    from common import backbone, embed
    from predictor import shorter_side_center_crop

    lab = pd.read_csv(os.path.join(GENERATED_DIR, "labels.csv"))
    ims = []
    for f in lab["file"]:
        with Image.open(os.path.join(GENERATED_DIR, f)) as im:
            im = shorter_side_center_crop(ImageOps.exif_transpose(im).convert("RGB"), 256, 224)
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); buf.seek(0)
            ims.append(Image.open(buf).convert("RGB"))
    # ConvNeXt features exactly as in the backbone comparison (ToTensor + ImageNet normalise).
    cn = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    cn.classifier[2] = torch.nn.Identity()
    cn.eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(np.stack([(np.asarray(i, np.float32) / 255 - mean) / std for i in ims]).transpose(0, 3, 1, 2).copy())
    with torch.inference_mode():
        gc = cn(x).numpy().astype(np.float64)
    d = backbone()
    import numpy as _np
    gd_cls = embed(d, ims)
    # CLS + patch for the generated images
    with torch.inference_mode():
        a = _np.stack([(np.asarray(i, np.float32) / 255 - mean) / std for i in ims]).transpose(0, 3, 1, 2).copy()
        h = d(pixel_values=torch.from_numpy(a)).last_hidden_state
    gd = np.hstack([h[:, 0].numpy(), h[:, 1:].mean(1).numpy()]).astype(np.float64)

    y = lab["label"].map({"oral": 1, "non_oral": 0}).values
    rows = []
    for name, X, G in [("ConvNeXt-Tiny + LR", Xc, gc), ("DINOv2 + LR", Xd, gd)]:
        mdl, oof = fit_lr(X, pos, neg, fold)
        acc = mdl.decision_function(G) > np.quantile(oof, 1 - FAR)
        rows.append({"model": name, "oral accepted": f"{acc[y == 1].sum()}/{(y == 1).sum()}",
                     "non-oral accepted": f"{acc[y == 0].sum()}/{(y == 0).sum()}",
                     "non-oral accepted (which)": "; ".join(lab.loc[(y == 0) & acc, "note"].astype(str))})
    sc_fn, s_neg = fit_ocsvm(Xd, XdA, pos, neg, np.ones(len(aug), bool))
    acc = sc_fn(gd) > np.quantile(s_neg, 1 - FAR)
    rows.append({"model": "DINOv2 + OCSVM (v3)", "oral accepted": f"{acc[y == 1].sum()}/{(y == 1).sum()}",
                 "non-oral accepted": f"{acc[y == 0].sum()}/{(y == 0).sum()}",
                 "non-oral accepted (which)": "; ".join(lab.loc[(y == 0) & acc, "note"].astype(str))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
