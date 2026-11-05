"""Fit stage: Feature ranking (MI) and head fitting on training orals + augmented copies."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from .. import config as C
from ..heads import get_head, SVMHead
from .features import load_features


def load_training_data():
    """Loads clean training oral features, augmented oral features, and CV negative features."""
    m = pd.read_csv(C.work_path("manifest.csv"))
    train_oral_idx = (m["role"] == "train") & (m["label"] == 1)
    cv_neg_idx = (m["role"] == "cv") & (m["label"] == 0)

    # 768-dim features (CLS + mean patch)
    Xp = load_features("train_oral", "clean", norm="none", backbone="dino")
    Xn = load_features("cv_nonoral", "clean", norm="none", backbone="dino")

    # Load 2 augmented copies per oral photo
    aug_cls_p = C.work_path("experiments", "v3", "aug_cls.npy")
    aug_patch_p = C.work_path("experiments", "v3", "aug_patch.npy")

    if os.path.exists(aug_cls_p) and os.path.exists(aug_patch_p):
        aug_cls = np.load(aug_cls_p)
        aug_patch = np.load(aug_patch_p)
        X_aug = np.hstack([aug_cls, aug_patch])
    else:
        X_aug = np.zeros((0, C.FEATURE_DIM), dtype=np.float32)

    return Xp, Xn, X_aug


def fit_head(head_name=C.DEFAULT_HEAD, n_features=None, head_kwargs=None, save_bundle=True):
    """Fits scaler, MI feature selection, and chosen classification head.

    Saves a self-contained bundle that records scaler, feature_indices,
    head instance, head_type, and hyper-parameters.
    """
    head_kwargs = dict(head_kwargs or {})
    if n_features is None:
        n_features = 64 if head_name == "mahalanobis" else C.DEFAULT_N_FEATURES

    Xp, Xn, X_aug = load_training_data()

    # 1. Scaler fit on genuine training oral features
    sc = StandardScaler().fit(Xp)
    Zp = sc.transform(Xp)
    Zn = sc.transform(Xn)

    # 2. Feature ranking by mutual information against CV negatives
    mi = mutual_info_classif(
        np.vstack([Zp, Zn]),
        np.r_[np.ones(len(Zp)), np.zeros(len(Zn))],
        random_state=C.SEED
    )
    top = np.argsort(mi)[::-1][: int(n_features)]

    # 3. Fit features = genuine training orals + augmented copies
    Z_fit = np.vstack([Zp[:, top], sc.transform(X_aug)[:, top]]) if len(X_aug) else Zp[:, top]

    # 4. Fit the plug-in head
    head = get_head(head_name, **head_kwargs)
    head.fit(Z_fit)

    # Score CV negatives to set base 2% rejection threshold
    s_cv = head.score(Zn[:, top])
    threshold_2pct = float(np.quantile(s_cv, 1.0 - C.REJECT_FAR))

    bundle = {
        "bundle_name": f"oral_gatekeeper_{head_name}.joblib",
        "scaler": sc,
        "feature_indices": top,
        "head": None if head_name == "svm" else head,
        "head_type": head_name,
        "model": head.model if hasattr(head, "model") else None,
        "threshold": threshold_2pct,
        "target_far": C.REJECT_FAR,
        "backbone": C.BACKBONE,
        "features": "cls+patch",
        "selected": {"n_features": int(n_features), "head_type": head_name, **head_kwargs},
        "config": {
            "RESIZE_SHORT": C.RESIZE_SHORT,
            "IMG_SIZE": C.IMG_SIZE,
            "REENCODE_QUALITY": C.REENCODE_QUALITY,
        }
    }

    if save_bundle:
        os.makedirs(C.MODEL_DIR, exist_ok=True)
        bundle_path = os.path.join(C.MODEL_DIR, f"oral_gatekeeper_{head_name}.joblib")
        joblib.dump(bundle, bundle_path)
        print(f"Saved model bundle: {bundle_path} ({head.size_bytes() / 1e3:.1f} KB)")

    return bundle

