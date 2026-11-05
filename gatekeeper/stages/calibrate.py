"""Calibrate stage: Accept / reject thresholds, quality limits, and dark limit search."""

import json
import os
import time
import numpy as np
import pandas as pd
from PIL import Image

from .. import config as C
from ..decision import compute_thresholds, decide, decide_detailed, DecisionDetail
from .features import load_features, load_quality, get_image_sets


def score_bundle(bundle, X):
    sc = bundle["scaler"]
    top = bundle["feature_indices"]
    Z = sc.transform(X)[:, top]
    if "head" in bundle and bundle["head"] is not None:
        return bundle["head"].score(Z)
    elif "model" in bundle and bundle["model"] is not None:
        return bundle["model"].decision_function(Z)
    raise ValueError("Bundle has neither 'head' nor 'model'.")


def compute_quality_limits(percentile=C.QUALITY_PCT):
    """Computes quality check cut-offs from clean training oral photos."""
    q_tr = load_quality("train_oral", "clean", norm="none")
    p = float(percentile)
    limits = {
        "min_brightness": float(np.percentile(q_tr["brightness"], p)),
        "max_noise": float(np.percentile(q_tr["noise"], 100.0 - p)),
        "min_sharpness": float(np.percentile(q_tr["sharpness"], p)),
    }
    return limits


def search_dark_limit(bundle, accept_t, reject_t, base_limits):
    """Grid search for optimal dark limit on dev sets (never test)."""
    dev = {}
    for s_name in ["train_oral", "cv_nonoral"]:
        for cond in ["clean", "lol_auto", "lol_dim"]:
            dev[(s_name, cond)] = (
                score_bundle(bundle, load_features(s_name, cond, "none", "dino")),
                load_quality(s_name, cond, "none")
            )

    rows = []
    base_bright = base_limits["min_brightness"]
    grid = np.round(np.arange(0.05, base_bright + 1e-9, 0.005), 3).tolist()
    grid = sorted(set(grid + [round(base_bright, 6)]))

    for lim in grid:
        L = dict(base_limits, min_brightness=lim)
        row = {"min_brightness": lim}
        for (s_name, cond), (s, q) in dev.items():
            ok = ((q["brightness"].values >= L["min_brightness"]) &
                  (q["noise"].values <= L["max_noise"]) &
                  (q["sharpness"].values >= L["min_sharpness"]))
            d = decide(s, ok, accept_t, reject_t)
            row[f"{s_name}:{cond}"] = int((d == "oral").sum())
            row[f"{s_name}:{cond}:n"] = len(s)
        rows.append(row)

    curve = pd.DataFrame(rows)
    base = curve.iloc[-1]
    ok = np.ones(len(curve), bool)
    for cond in ["clean", "lol_auto", "lol_dim"]:
        k = f"cv_nonoral:{cond}"
        ok &= curve[k].values <= base[k] + max(1, 0.001 * base[k + ":n"])

    chosen = float(curve.loc[ok, "min_brightness"].min())
    return chosen, curve


def calibrate(bundle, accept_far=C.ACCEPT_FAR, reject_far=C.REJECT_FAR, quality_pct=C.QUALITY_PCT,
              save_config=True, search_dark=False, config_name="app_config.json"):
    """Performs full calibration and writes model/<config_name>.

    search_dark=True replaces the "too dark" limit with the one chosen on
    development data, so the quality check actually uses it.
    """
    # 1. Scores on CV non-oral
    X_cv = load_features("cv_nonoral", "clean", "none", "dino")
    s_cv = score_bundle(bundle, X_cv)
    accept_t, reject_t = compute_thresholds(s_cv, accept_far=accept_far, reject_far=reject_far)

    # 2. Quality limits on clean training orals
    limits = compute_quality_limits(percentile=quality_pct)

    # 3. Optional dark limit search
    shipped_dark = limits["min_brightness"]
    if search_dark:
        limits["min_brightness"], curve = search_dark_limit(bundle, accept_t, reject_t, limits)
        os.makedirs(C.work_path("gatekeeper"), exist_ok=True)
        curve.to_csv(C.work_path("gatekeeper", "dark_limit_curve.csv"), index=False)
        print(f"  'too dark' limit: {shipped_dark:.3f} -> {limits['min_brightness']:.3f}")

    # 4. Measure performance on test clean
    X_te = load_features("test", "clean", "none", "dino")
    s_te = score_bundle(bundle, X_te)
    q_te = load_quality("test", "clean", "none")
    q_ok = ((q_te["brightness"] >= limits["min_brightness"]) &
            (q_te["noise"] <= limits["max_noise"]) &
            (q_te["sharpness"] >= limits["min_sharpness"])).values

    sets = get_image_sets()
    y_test = sets["test"]["label"].values
    d_te = decide_detailed(s_te, q_ok, accept_t, reject_t)

    is_oral = (y_test == 1)
    is_nonoral = (y_test == 0)

    test_clean = {
        "oral accept": float((d_te[is_oral] == DecisionDetail.ACCEPT.value).mean()),
        "oral retake_quality": float((d_te[is_oral] == DecisionDetail.RETAKE_QUALITY.value).mean()),
        "oral retake_uncertain": float((d_te[is_oral] == DecisionDetail.RETAKE_UNCERTAIN.value).mean()),
        "oral reject": float((d_te[is_oral] == DecisionDetail.REJECT.value).mean()),
        "oral accepted (old rule)": float((s_te[is_oral] > reject_t).mean()),
        "non-oral accept": float((d_te[is_nonoral] == DecisionDetail.ACCEPT.value).mean()),
        "non-oral retake_quality": float((d_te[is_nonoral] == DecisionDetail.RETAKE_QUALITY.value).mean()),
        "non-oral retake_uncertain": float((d_te[is_nonoral] == DecisionDetail.RETAKE_UNCERTAIN.value).mean()),
        "non-oral reject": float((d_te[is_nonoral] == DecisionDetail.REJECT.value).mean()),
        "non-oral accepted (old rule)": float((s_te[is_nonoral] > reject_t).mean()),
    }

    head_name = bundle.get("head_type", "svm")
    # The original v3 bundle has no bundle_name; every bundle fit_head saves records its own.
    bundle_file = bundle.get("bundle_name", "oral_gatekeeper_v3.joblib")
    cfg = {
        "bundle": bundle_file,
        "features": bundle.get("features", "cls+patch"),
        "accept_threshold": accept_t,
        "reject_threshold": reject_t,
        "accept_far_cv": accept_far,
        "reject_far_cv": reject_far,
        "quality": limits,
        "dark_limit_searched": bool(search_dark),
        "quality_percentile": quality_pct,
        "calibrated_on": "thresholds: CV non-oral scores; quality: clean training oral photos",
        "test_clean": test_clean,
        "model_note": f"Gatekeeper {head_name} head on DINOv2-small CLS + mean patch (768)"
    }

    if save_config:
        out_p = os.path.join(C.MODEL_DIR, config_name)
        with open(out_p, "w") as fh:
            json.dump(cfg, fh, indent=1)
        print(f"Wrote calibrated config: {out_p}")
        print(f"  accept_threshold: {accept_t:.4f}")
        print(f"  reject_threshold: {reject_t:.4f}")
        print(f"  test clean oral accept: {test_clean['oral accept']:.3%}")
        print(f"  test clean nonoral accept: {test_clean['non-oral accept']:.3%} ({int(round(test_clean['non-oral accept'] * is_nonoral.sum()))} images)")

    return cfg

