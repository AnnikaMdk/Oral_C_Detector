"""Model selection stage: Grouped 5-fold CV x fold seeds and Never-Seen (LOTO) evaluation.

Evaluates plug-in heads on the single 768-dim DINOv2 representation.
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from .. import config as C
from ..heads import get_head, REGISTRY
from .features import load_features, load_quality, get_image_sets


def assign_folds(groups, n_folds=5, seed=42):
    """Assigns whole patient/duplicate groups to folds."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    fold_assignment = rng.integers(0, n_folds, len(unique_groups))
    group_to_fold = dict(zip(unique_groups, fold_assignment))
    return np.array([group_to_fold[g] for g in groups])


def run_cross_validation(heads=None, n_seeds=5, n_folds=5):
    """Runs Grouped 5-fold CV over fold seeds on 768-dim features."""
    heads = heads or ["svm", "mahalanobis"]
    sets = get_image_sets()
    m = pd.read_csv(C.work_path("manifest.csv"))

    train_mask = (m["role"] == "train").values
    cv_neg_mask = ((m["role"] == "cv") & (m["label"] == 0)).values

    Xp = load_features("train_oral", "clean", "none", "dino")
    Xn = load_features("cv_nonoral", "clean", "none", "dino")

    # Load augmented training features if available
    aug_cls_p = C.work_path("experiments", "v3", "aug_cls.npy")
    aug_patch_p = C.work_path("experiments", "v3", "aug_patch.npy")
    if os.path.exists(aug_cls_p) and os.path.exists(aug_patch_p):
        X_aug = np.hstack([np.load(aug_cls_p), np.load(aug_patch_p)])
    else:
        X_aug = np.zeros((0, C.FEATURE_DIM), dtype=np.float32)

    g_tr = m.loc[train_mask, "group_id"].astype(str).values
    g_cv = m.loc[cv_neg_mask, "group_id"].astype(str).values

    aug_manifest = C.work_path("experiments", "v3", "aug_manifest.csv")
    g_aug = pd.read_csv(aug_manifest)["group_id"].astype(str).values if os.path.exists(aug_manifest) else np.array([])

    seeds = C.CV_SEEDS[:n_seeds]
    results = []

    for seed in seeds:
        f_tr = assign_folds(g_tr, n_folds=n_folds, seed=seed)
        f_cv = assign_folds(g_cv, n_folds=n_folds, seed=seed)
        fold_map = dict(zip(g_tr, f_tr))
        f_aug = np.array([fold_map.get(g, -1) for g in g_aug])

        for k_fold in range(n_folds):
            tr_idx = (f_tr != k_fold)
            va_idx = (f_tr == k_fold)
            nv_idx = (f_cv == k_fold)
            aug_idx = (f_aug != k_fold) if len(f_aug) else np.array([], bool)

            sc = StandardScaler().fit(Xp[tr_idx])
            Zp_tr = sc.transform(Xp[tr_idx])
            Zp_va = sc.transform(Xp[va_idx])
            Zn_va = sc.transform(Xn[nv_idx])
            Zn_tr = sc.transform(Xn[f_cv != k_fold])
            Z_aug_tr = sc.transform(X_aug[aug_idx]) if len(X_aug) else np.zeros((0, C.FEATURE_DIM))

            mi = mutual_info_classif(
                np.vstack([Zp_tr, Zn_tr]),
                np.r_[np.ones(len(Zp_tr)), np.zeros(len(Zn_tr))],
                random_state=seed
            )
            order = np.argsort(mi)[::-1]

            for h_name in heads:
                if h_name == "mahalanobis":
                    k_counts = [32, 64, 128]
                else:
                    k_counts = [64, 128]

                for n_feat in k_counts:
                    top = order[:n_feat]
                    fit_feats = np.vstack([Zp_tr[:, top], Z_aug_tr[:, top]]) if len(Z_aug_tr) else Zp_tr[:, top]
                    head = get_head(h_name, k_features=n_feat) if h_name == "mahalanobis" else get_head(h_name)
                    head.fit(fit_feats)

                    s_va = head.score(Zp_va[:, top])
                    s_nv = head.score(Zn_va[:, top])

                    thr_1pct = float(np.quantile(s_nv, 0.99))
                    thr_2pct = float(np.quantile(s_nv, 0.98))

                    results.append({
                        "seed": seed, "fold": k_fold, "head": h_name, "n_features": n_feat,
                        "recall_at_1pct_far": float((s_va > thr_1pct).mean()),
                        "recall_at_2pct_far": float((s_va > thr_2pct).mean()),
                        "size_bytes": head.size_bytes()
                    })

    df = pd.DataFrame(results)
    summary = df.groupby(["head", "n_features"])[["recall_at_1pct_far", "recall_at_2pct_far", "size_bytes"]].mean().reset_index()
    print("\nGrouped CV Summary (768 features):")
    print(summary.round(4).to_string(index=False))

    out_csv = C.work_path("experiments", "heads_cv_768.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    summary.to_csv(out_csv, index=False)
    return summary


def run_never_seen_test():
    """Leave-one-type-out (LOTO) test on held-out non-oral tiers: mouths, face, skin."""
    b_svm = joblib_load_safe(os.path.join(C.MODEL_DIR, "oral_gatekeeper_v3.joblib"))
    top = b_svm["feature_indices"]
    sc = b_svm["scaler"]

    m = pd.read_csv(C.work_path("manifest.csv"))
    test = m[m.role == "test"].reset_index(drop=True)
    cvn = m[(m.role == "cv") & (m.label == 0)].reset_index(drop=True)

    X_cv = load_features("cv_nonoral", "clean", "none", "dino")
    X_te = load_features("test", "clean", "none", "dino")
    Zcv = sc.transform(X_cv)
    Zte = sc.transform(X_te)

    # Fit Mahalanobis on top 64 features
    top64 = top[:64]
    Xp = load_features("train_oral", "clean", "none", "dino")
    aug_cls = np.load(C.work_path("experiments", "v3", "aug_cls.npy"))
    aug_patch = np.load(C.work_path("experiments", "v3", "aug_patch.npy"))
    X_aug = np.hstack([aug_cls, aug_patch])
    Z_fit_mahal = np.vstack([sc.transform(Xp)[:, top64], sc.transform(X_aug)[:, top64]])
    mahal = get_head("mahalanobis").fit(Z_fit_mahal)

    heads = {
        "svm": lambda Z: b_svm["model"].decision_function(Z[:, top]),
        "mahalanobis_64": lambda Z: mahal.score(Z[:, top64])
    }

    OTHER = ["cheek_left", "cheek_right", "nose_bridge", "forehead", "chin"]

    def grp(t):
        if str(t).startswith("mouth_"):
            return "mouths"
        elif str(t).startswith("skin_"):
            return "skin"
        elif t in OTHER:
            return "face"
        return "other"

    cvg = cvn.tier.map(grp).values
    teg = test.tier.map(grp).values

    q_te = load_quality("test", "clean", "none")
    lim = b_svm.get("config", {}).get("quality", {
        "min_brightness": 0.48494117736816406,
        "max_noise": 0.03471405820580515,
        "min_sharpness": 1.5157904720306397
    })
    q_ok = ((q_te.brightness >= lim["min_brightness"]) &
            (q_te.noise <= lim["max_noise"]) &
            (q_te.sharpness >= lim["min_sharpness"])).values

    loto_rows = []
    for h_name, f in heads.items():
        s_cv = f(Zcv)
        s_te = f(Zte)
        for held_out in ["mouths", "face", "skin"]:
            acc_t = float(np.quantile(s_cv[cvg != held_out], 0.99))
            sel = (teg == held_out) & (test.label.values == 0)
            is_oral = (test.label.values == 1)
            unseen_acc = float(((s_te > acc_t) & q_ok)[sel].mean())
            oral_acc = float(((s_te > acc_t) & q_ok)[is_oral].mean())
            loto_rows.append({
                "head": h_name,
                "held_out_type": held_out,
                "unseen_accepted": unseen_acc,
                "oral_accepted": oral_acc
            })

    loto_df = pd.DataFrame(loto_rows)
    piv = loto_df.pivot_table(index="held_out_type", columns="head", values="unseen_accepted").round(4)
    print("\nNever-Seen Categories Acceptance (LOTO):")
    print(piv.to_string())

    out_csv = C.work_path("experiments", "loto_768.csv")
    loto_df.to_csv(out_csv, index=False)
    return loto_df


def joblib_load_safe(p):
    import joblib
    return joblib.load(p)
