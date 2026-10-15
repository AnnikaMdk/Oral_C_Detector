"""
The systems being compared, all under the same app decision rule:

    quality check fails       -> retake (photo quality)
    score > accept threshold  -> accepted as oral
    score > reject threshold  -> retake (model unsure)
    otherwise                 -> rejected as not oral

Thresholds are the scores at 1% / 2% false acceptance on the CV non-oral
images (out-of-fold for the supervised LR), the rule the shipped app uses.

  v3              shipped DINOv2-small CLS+patch -> One-Class SVM (ours), unchanged
  convnext_lr     ConvNeXt-Tiny + logistic regression, C=0.1, balanced (Sankirthan's recipe)
  both            accept only if both accept; reject if either rejects
  v3_hist         v3 after histogram matching (thresholds re-set on normalized CV images)
  v3_reinhard     v3 after Reinhard colour transfer (same)
  v3_gain         v3 after the brightness gain of the teammate normalization study (same)
  v3_dark_limit   v3 with the quality check's "too dark" limit re-chosen on development data
"""

import json
import os

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import features as F

SYSTEMS = {
    "v3": "DINOv2 + One-Class SVM (v3, shipped)",
    "convnext_lr": "ConvNeXt-Tiny + LR (Sankirthan)",
    "both": "Both must agree",
    "v3_hist": "v3 + histogram matching",
    "v3_reinhard": "v3 + Reinhard colour transfer",
    "v3_gain": "v3 + brightness gain",
    "v3_dark_limit": "v3 + re-chosen \"too dark\" limit",
}
NORM_OF = {"v3": "none", "v3_hist": "hist", "v3_reinhard": "reinhard", "v3_gain": "gain", "v3_dark_limit": "none"}


def app_config():
    with open(C.APP_CONFIG) as fh:
        return json.load(fh)


def quality_ok(q, limits):
    return ((q["brightness"].values >= limits["min_brightness"]) & (q["noise"].values <= limits["max_noise"]) &
            (q["sharpness"].values >= limits["min_sharpness"]))


def decide(score, ok, acc, rej):
    out = np.where(score > acc, "accept", np.where(score > rej, "retake_unsure", "reject")).astype(object)
    out[~ok] = "retake_quality"
    return out


class Models:
    """Fitted scorers and thresholds, built once from development data only."""

    def __init__(self, sets):
        cfg = app_config()
        self.limits = dict(cfg["quality"])
        b = joblib.load(os.path.join(C.MODEL_DIR, cfg["bundle"]))
        self._sc, self._top, self._svm = b["scaler"], b["feature_indices"], b["model"]
        self.thr = {}
        self.notes = {}

        # v3 and its normalized variants: thresholds from (normalized) CV non-oral images.
        cv = {n: self.v3_score(F.load("cv_nonoral", "clean", n, "dino")) for n in ["none", "hist", "reinhard", "gain"]}
        self.thr["v3"] = (cfg["accept_threshold"], cfg["reject_threshold"])
        self.notes["v3_threshold_check"] = {
            "shipped": self.thr["v3"],
            "recomputed_here": (float(np.quantile(cv["none"], 1 - C.ACCEPT_FAR)),
                                float(np.quantile(cv["none"], 1 - C.REJECT_FAR)))}
        for s, n in [("v3_hist", "hist"), ("v3_reinhard", "reinhard"), ("v3_gain", "gain")]:
            self.thr[s] = (float(np.quantile(cv[n], 1 - C.ACCEPT_FAR)), float(np.quantile(cv[n], 1 - C.REJECT_FAR)))
        self.thr["v3_dark_limit"] = self.thr["v3"]

        # ConvNeXt + LR, fitted on training oral + CV non-oral; thresholds out-of-fold.
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                                        max_iter=3000, random_state=C.SEED))
        Xp, Xn = F.load("train_oral", "clean", "none", "convnext"), F.load("cv_nonoral", "clean", "none", "convnext")
        X = np.vstack([Xp, Xn])
        y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        g = np.r_[sets["train_oral"].group.values, sets["cv_nonoral"].group.values]
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(5).split(X, y, g):
            oof[va] = lr().fit(X[tr], y[tr]).decision_function(X[va])
        self._lr = lr().fit(X, y)
        neg = oof[len(Xp):]
        self.thr["convnext_lr"] = (float(np.quantile(neg, 1 - C.ACCEPT_FAR)), float(np.quantile(neg, 1 - C.REJECT_FAR)))

        self.dark_limit, self.dark_curve = self._choose_dark_limit()

    def v3_score(self, X):
        return self._svm.decision_function(self._sc.transform(X)[:, self._top])

    def lr_score(self, X):
        return self._lr.decision_function(X)

    # ---- "too dark" limit, chosen on development data -----------------------------
    def _choose_dark_limit(self):
        """Lowest brightness limit that lets no extra CV non-oral image through.

        Development data only: training oral photos and CV non-oral images, each
        clean and under both LOL conditions. The constraint is per condition: a
        candidate limit may not accept more CV non-oral images than the shipped
        limit does (allowing 0.1% of the set for ties). Among those, the lowest
        limit is taken, which accepts the most dim oral photos. Training oral
        scores are optimistic (the SVM was fitted on them), but only the quality
        gate changes here, so the comparison between limits is fair.
        """
        acc, rej = self.thr["v3"]
        dev = {}
        for set_name in ["train_oral", "cv_nonoral"]:
            for cond in ["clean", "lol_auto", "lol_dim"]:
                dev[(set_name, cond)] = (self.v3_score(F.load(set_name, cond, "none", "dino")),
                                         F.load(set_name, cond, "none"))
        rows = []
        grid = np.round(np.arange(0.05, self.limits["min_brightness"] + 1e-9, 0.005), 3).tolist()
        grid = sorted(set(grid + [round(self.limits["min_brightness"], 6)]))
        for lim in grid:
            L = dict(self.limits, min_brightness=lim)
            row = {"min_brightness": lim}
            for (set_name, cond), (s, q) in dev.items():
                row[f"{set_name}:{cond}"] = int((decide(s, quality_ok(q, L), acc, rej) == "accept").sum())
                row[f"{set_name}:{cond}:n"] = len(s)
            rows.append(row)
        curve = pd.DataFrame(rows)
        base = curve.iloc[-1]
        ok = np.ones(len(curve), bool)
        for cond in ["clean", "lol_auto", "lol_dim"]:
            k = f"cv_nonoral:{cond}"
            ok &= curve[k].values <= base[k] + max(1, 0.001 * base[k + ":n"])
        chosen = float(curve.loc[ok, "min_brightness"].min())
        curve["allowed"] = ok
        return chosen, curve

    # ---- decisions -------------------------------------------------------------
    def decisions(self, system, set_name, cond):
        """Decision for every image of (set, condition), or None if not evaluated."""
        norm = NORM_OF.get(system, "none")
        if norm != "none" and (cond not in C.NORM_CONDITIONS or set_name != "test"):
            return None
        limits = dict(self.limits, min_brightness=self.dark_limit) if system == "v3_dark_limit" else self.limits
        if system in ("convnext_lr", "both"):
            q = F.load(set_name, cond, "none")
            ok = quality_ok(q, limits)
            sl = self.lr_score(F.load(set_name, cond, "none", "convnext"))
            dl = decide(sl, ok, *self.thr["convnext_lr"])
            if system == "convnext_lr":
                return dl, sl
            sv = self.v3_score(F.load(set_name, cond, "none", "dino"))
            dv = decide(sv, ok, *self.thr["v3"])
            out = np.where((dl == "accept") & (dv == "accept"), "accept",
                           np.where((dl == "reject") | (dv == "reject"), "reject", "retake_unsure")).astype(object)
            out[~ok] = "retake_quality"
            return out, sv
        s = self.v3_score(F.load(set_name, cond, norm, "dino"))
        ok = quality_ok(F.load(set_name, cond, norm), limits)
        return decide(s, ok, *self.thr[system]), s
