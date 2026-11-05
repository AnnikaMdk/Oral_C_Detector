"""Evaluation stage: Test set evaluation across conditions, tiers, and bootstrap CIs."""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C
from ..decision import decide_detailed, DecisionDetail
from .features import load_features, load_quality, get_image_sets
from .calibrate import score_bundle

OUTCOMES = ["accept", "retake_quality", "retake_uncertain", "reject"]
BOOTSTRAP_ROUNDS = 1000
CONDITIONS = [
    "clean", "jpeg_q60_resave", "blur_r2", "motion_9px",
    "half_res", "dark_0.5", "dark_0.25", "lol_dim", "lol_auto"
]


def group_ci(hit, groups, rng, b_rounds=BOOTSTRAP_ROUNDS):
    """95% confidence interval using cluster/group bootstrap."""
    codes, g = np.unique(groups, return_inverse=True)
    n_g = np.bincount(g)
    h_g = np.bincount(g, weights=hit.astype(float))
    idx = rng.integers(len(codes), size=(b_rounds, len(codes)))
    r = h_g[idx].sum(axis=1) / np.maximum(n_g[idx].sum(axis=1), 1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def evaluate_test_set(bundle, app_config, include_comparisons=True):
    """Evaluates the primary model (and optional comparisons) on the test set."""
    sets = get_image_sets()
    test_df = sets["test"]
    rng = np.random.default_rng(C.SEED)

    accept_t = float(app_config["accept_threshold"])
    reject_t = float(app_config["reject_threshold"])
    lim = dict(app_config["quality"])

    # Optional: train ConvNeXt baseline for comparison if requested and cached
    convnext_model = None
    convnext_thr = None
    if include_comparisons:
        try:
            Xp_cn = load_features("train_oral", "clean", "none", "convnext")
            Xn_cn = load_features("cv_nonoral", "clean", "none", "convnext")
            X_cn = np.vstack([Xp_cn, Xn_cn])
            y_cn = np.r_[np.ones(len(Xp_cn)), np.zeros(len(Xn_cn))]
            g_cn = np.r_[sets["train_oral"].group.values, sets["cv_nonoral"].group.values]

            lr_pipe = lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=C.SEED)
            )
            oof = np.zeros(len(y_cn))
            for tr, va in GroupKFold(5).split(X_cn, y_cn, g_cn):
                oof[va] = lr_pipe().fit(X_cn[tr], y_cn[tr]).decision_function(X_cn[va])
            convnext_model = lr_pipe().fit(X_cn, y_cn)
            neg_oof = oof[len(Xp_cn):]
            convnext_thr = (float(np.quantile(neg_oof, 0.99)), float(np.quantile(neg_oof, 0.98)))
        except Exception as e:
            print(f"Note: ConvNeXt comparison skipped ({e})")

    systems = [("primary", bundle.get("head_type", "primary"))]
    if convnext_model is not None:
        systems.append(("convnext_lr", "ConvNeXt-Tiny + LR"))
        systems.append(("both", "Dual agreement (DINOv2 + ConvNeXt)"))

    outcomes_rows = []
    tiers_rows = []
    per_image_rows = []

    for cond in CONDITIONS:
        try:
            X_dino = load_features("test", cond, "none", "dino")
            q_df = load_quality("test", cond, "none")
        except FileNotFoundError:
            continue

        q_ok = ((q_df["brightness"] >= lim["min_brightness"]) &
                (q_df["noise"] <= lim["max_noise"]) &
                (q_df["sharpness"] >= lim["min_sharpness"])).values

        s_dino = score_bundle(bundle, X_dino)
        d_dino = decide_detailed(s_dino, q_ok, accept_t, reject_t)

        for sys_id, sys_label in systems:
            if sys_id == "primary":
                dec = d_dino
                score = s_dino
            elif sys_id == "convnext_lr":
                X_cn = load_features("test", cond, "none", "convnext")
                s_cn = convnext_model.decision_function(X_cn)
                dec = decide_detailed(s_cn, q_ok, convnext_thr[0], convnext_thr[1])
                score = s_cn
            elif sys_id == "both":
                X_cn = load_features("test", cond, "none", "convnext")
                s_cn = convnext_model.decision_function(X_cn)
                d_cn = decide_detailed(s_cn, q_ok, convnext_thr[0], convnext_thr[1])
                # Agreement rule: Accept only if both accept; reject if either rejects
                dec = np.where(
                    (d_dino == DecisionDetail.ACCEPT.value) & (d_cn == DecisionDetail.ACCEPT.value),
                    DecisionDetail.ACCEPT.value,
                    np.where(
                        (d_dino == DecisionDetail.REJECT.value) | (d_cn == DecisionDetail.REJECT.value),
                        DecisionDetail.REJECT.value,
                        np.where(
                            (d_dino == DecisionDetail.RETAKE_QUALITY.value) | (d_cn == DecisionDetail.RETAKE_QUALITY.value),
                            DecisionDetail.RETAKE_QUALITY.value,
                            DecisionDetail.RETAKE_UNCERTAIN.value
                        )
                    )
                )
                score = np.minimum(s_dino - accept_t, s_cn - convnext_thr[0])

            # Outcomes by label
            for label, group_name in [(1, "oral"), (0, "nonoral")]:
                mask = (test_df["label"].values == label)
                if not mask.any():
                    continue

                row = {
                    "system": sys_id,
                    "condition": cond,
                    "group": group_name,
                    "n": int(mask.sum()),
                    "accept": float((dec[mask] == DecisionDetail.ACCEPT.value).mean()),
                    "retake_quality": float((dec[mask] == DecisionDetail.RETAKE_QUALITY.value).mean()),
                    "retake_uncertain": float((dec[mask] == DecisionDetail.RETAKE_UNCERTAIN.value).mean()),
                    "reject": float((dec[mask] == DecisionDetail.REJECT.value).mean()),
                }
                lo, hi = group_ci(dec[mask] == DecisionDetail.ACCEPT.value, test_df.group.values[mask], rng)
                row.update(accept_ci_lo=lo, accept_ci_hi=hi)
                outcomes_rows.append(row)

            # Outcomes by non-oral tier
            nonoral_mask = (test_df["label"].values == 0)
            for tier, part in pd.DataFrame({"tier": test_df.tier.values[nonoral_mask],
                                            "accepted": dec[nonoral_mask] == DecisionDetail.ACCEPT.value}).groupby("tier"):
                tiers_rows.append({
                    "system": sys_id,
                    "condition": cond,
                    "tier": tier,
                    "n": len(part),
                    "accepted": int(part["accepted"].sum()),
                    "rate": float(part["accepted"].mean())
                })

            if sys_id == "primary":
                per_image_rows.append(pd.DataFrame({
                    "condition": cond,
                    "key": test_df["key"].values,
                    "label": test_df["label"].values,
                    "tier": test_df["tier"].values,
                    "decision": dec,
                    "score": score
                }))

    outcomes_df = pd.DataFrame(outcomes_rows)
    tiers_df = pd.DataFrame(tiers_rows)
    per_image_df = pd.concat(per_image_rows, ignore_index=True) if per_image_rows else pd.DataFrame()

    # Per-image rows name patient photos, so results stay outside the repo, one folder per head.
    out_dir = C.work_path("gatekeeper", bundle.get("head_type", "svm"))
    os.makedirs(out_dir, exist_ok=True)
    outcomes_df.to_csv(os.path.join(out_dir, "outcomes.csv"), index=False)
    tiers_df.to_csv(os.path.join(out_dir, "nonoral_by_type.csv"), index=False)
    per_image_df.to_csv(os.path.join(out_dir, "per_image_test.csv"), index=False)

    return outcomes_df, tiers_df, per_image_df

