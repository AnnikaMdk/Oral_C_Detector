"""
v3 experiments: stronger lighting augmentation (item 6) and CLS + patch
features (item 7), compared with the current model under one protocol.

Variants
  A  cls          no augmentation     (the current model's representation)
  B  cls          + aug-v2 copies
  C  cls+patch    no augmentation
  D  cls+patch    + aug-v2 copies

Protocol (training data only; the test set is not touched until `test`)
  - the pipeline's grouped 5-fold split (patients / duplicate clusters / faces
    never straddle folds); augmented copies sit in their original's fold
  - scaler and mutual-information ranking fitted on real training images only
  - threshold per fold = 2% false acceptance on that fold's clean CV non-oral
  - scored on clean validation images AND on 4 degraded copies of them
    (low light, very dark, night, blur r2)
  - robust score = mean(clean recall, mean degraded recall); a variant must
    keep clean recall within 0.5 points of A and degraded false acceptance
    at or below 2%

    python experiments_v3.py cv      grid search, writes v3/cv_results.csv
    python experiments_v3.py test    refit each variant's best, score the test set once
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from common import HERE, WORK, load_bundle, no_power_throttling
from extract_v3 import CV_DEGRADATIONS, CV_DEGRADATIONS_REALISTIC, V3, v3
from degrade import DEGRADATIONS

sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import run_pipeline as rp  # noqa: E402

FAR = 0.02
SEED = 42
N_FOLDS = 5
NU = [0.2, 0.3, 0.4, 0.5]
GAMMA = ["scale", 1e-3, 5e-3, 1e-2, 2e-2]
COUNTS = {"cls": [64, 128, 256, 384], "cls+patch": [64, 128, 256, 384, 512, 768]}
AUG_TOP = 12
# (representation, augmentation cache name or False)
VARIANTS = {"A": ("cls", False), "B": ("cls", "aug"),
            "C": ("cls+patch", False), "D": ("cls+patch", "aug"),
            "E": ("cls+patch", "aug3")}
# E is D with the augmented copies drawn from the simulated-capture recipe
# (lowlight.py) instead of the v1 pixel recipe. It needs extract_v3 --aug v3.
PARENT = {"B": "A", "D": "C", "E": "C"}


# Which degraded copies robustness is scored on. Switch with --cvdeg.
SCORED = list(CV_DEGRADATIONS)


def load_rep(name, rep):
    cls = np.load(v3(f"{name}_cls.npy"))
    return cls if rep == "cls" else np.hstack([cls, np.load(v3(f"{name}_patch.npy"))])


def gamma_of(g):
    try:
        return float(g)
    except (TypeError, ValueError):
        return g


def setup():
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    augs = {n: pd.read_csv(v3(f"{n}_manifest.csv"))
            for n in {a for _, a in VARIANTS.values() if a}
            if os.path.exists(v3(f"{n}_manifest.csv"))}
    sub = np.where(m["role"].isin(["train", "cv"]).values)[0]           # cvdeg row order
    idx_pos = np.where((m["role"] == "train").values)[0]
    idx_neg = np.where((m["role"] == "cv").values)[0]
    groups = m["group_id"].astype(str).values
    cv_groups = np.concatenate([groups[idx_pos], groups[idx_neg]])
    fold = rp.assign_folds(cv_groups, N_FOLDS, SEED)
    fold_of = dict(zip(cv_groups, fold))
    pos_in_sub = np.searchsorted(sub, idx_pos)
    neg_in_sub = np.searchsorted(sub, idx_neg)
    return {"m": m, "idx_pos": idx_pos, "idx_neg": idx_neg,
            "fold_pos": fold[:len(idx_pos)], "fold_neg": fold[len(idx_pos):],
            "fold_aug": {n: d["group_id"].astype(str).map(fold_of).to_numpy()
                         for n, d in augs.items()},
            "pos_in_sub": pos_in_sub, "neg_in_sub": neg_in_sub}


def build_folds(rep, aug_name, S):
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler

    X = load_rep("manifest", rep)
    XA = load_rep(aug_name, rep) if aug_name else None
    XD = {c: load_rep(f"cvdeg_{c}", rep) for c in SCORED}
    Xp, Xn = X[S["idx_pos"]], X[S["idx_neg"]]
    folds = []
    for k in range(N_FOLDS):
        p_tr, p_va = S["fold_pos"] != k, S["fold_pos"] == k
        n_tr, n_va = S["fold_neg"] != k, S["fold_neg"] == k
        sc = StandardScaler().fit(Xp[p_tr])
        mi = mutual_info_classif(np.vstack([sc.transform(Xp[p_tr]), sc.transform(Xn[n_tr])]),
                                 np.r_[np.ones(p_tr.sum()), np.zeros(n_tr.sum())], random_state=SEED)
        fit = np.vstack([Xp[p_tr], XA[S["fold_aug"][aug_name] != k]]) if aug_name else Xp[p_tr]
        f = {"order": np.argsort(mi)[::-1], "fit": sc.transform(fit),
             "va": sc.transform(Xp[p_va]), "nv": sc.transform(Xn[n_va]), "deg": {}}
        for c, D in XD.items():
            f["deg"][c] = (sc.transform(D[S["pos_in_sub"][p_va]]), sc.transform(D[S["neg_in_sub"][n_va]]))
        folds.append(f)
    return folds


def run_config(folds, n, nu, g):
    from sklearn.svm import OneClassSVM
    per = []
    for f in folds:
        top = f["order"][:n]
        svm = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma_of(g)).fit(f["fit"][:, top])
        t = np.quantile(svm.decision_function(f["nv"][:, top]), 1 - FAR)
        row = {"clean_recall": float((svm.decision_function(f["va"][:, top]) > t).mean())}
        for c, (dp, dn) in f["deg"].items():
            row[f"recall_{c}"] = float((svm.decision_function(dp[:, top]) > t).mean())
            row[f"fa_{c}"] = float((svm.decision_function(dn[:, top]) > t).mean())
        per.append(row)
    df = pd.DataFrame(per)
    out = df.mean().to_dict()
    out["sd_clean_recall"] = float(df["clean_recall"].std())
    out["deg_recall"] = float(np.mean([out[f"recall_{c}"] for c in SCORED]))
    out["deg_fa"] = float(np.mean([out[f"fa_{c}"] for c in SCORED]))
    out["robust"] = (out["clean_recall"] + out["deg_recall"]) / 2
    return out


def stage_cv():
    S = setup()
    out = v3("cv_results.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    # The robustness columns depend on which degraded copies are scored, so a
    # cached row only counts as current if it was scored on the same set.
    tag = "+".join(SCORED)
    for r in rows:
        r.setdefault("scored", "+".join(CV_DEGRADATIONS))
    have = {(r["variant"], int(r["n_features"]), float(r["nu"]), str(r["gamma"]))
            for r in rows if str(r.get("scored")) == tag}

    for var in ["A", "C", "B", "D", "E"]:
        rep, aug_name = VARIANTS[var]
        if aug_name and not os.path.exists(v3(f"{aug_name}_cls.npy")):
            print(f"{var}: no {aug_name} features yet "
                  f"(run extract_v3.py --phase aug --aug v3) -- skipped", flush=True)
            continue
        t0 = time.time()
        folds = build_folds(rep, aug_name, S)
        print(f"{var} ({rep}, aug={aug_name or 'none'}): folds ready in {time.time() - t0:.0f}s", flush=True)
        if aug_name:
            plain = pd.DataFrame([r for r in rows if r["variant"] == PARENT[var]
                                  and str(r.get("scored")) == tag])
            if not len(plain):
                print(f"  {var}: parent {PARENT[var]} not scored on {tag} yet -- skipped", flush=True)
                continue
            grid = [(int(r.n_features), float(r.nu), str(r.gamma))
                    for r in plain.sort_values("robust", ascending=False).head(AUG_TOP).itertuples()]
        else:
            grid = [(n, nu, str(g)) for n in COUNTS[rep] for nu in NU for g in GAMMA]
        t0 = time.time()
        for i, (n, nu, g) in enumerate(grid, 1):
            if (var, n, nu, g) in have:
                continue
            rows.append({"variant": var, "rep": rep, "augmented": aug_name or "",
                         "scored": tag, "n_features": n, "nu": nu, "gamma": g,
                         **run_config(folds, n, nu, g)})
            pd.DataFrame(rows).to_csv(out, index=False)
            if i % 10 == 0 or i == len(grid):
                print(f"  {var} {i}/{len(grid)}  eta {(time.time() - t0) / i * (len(grid) - i):.0f}s", flush=True)
    summary()


def best_per_variant(cv):
    if "scored" not in cv.columns:
        cv = cv.assign(scored="+".join(CV_DEGRADATIONS))
    cv = cv[cv["scored"].astype(str) == "+".join(SCORED)]
    if not len(cv):
        raise SystemExit(f"no results scored on {'+'.join(SCORED)}; run the cv stage with that --cvdeg")
    base = cv[cv["variant"] == "A"].sort_values("clean_recall", ascending=False).iloc[0]["clean_recall"]
    picks = []
    for var in VARIANTS:
        d = cv[cv["variant"] == var]
        if not len(d):
            continue
        ok = d[(d["clean_recall"] >= base - 0.005) & (d["deg_fa"] <= FAR)]
        picks.append((ok if len(ok) else d).sort_values("robust", ascending=False).iloc[0])
    return pd.DataFrame(picks), base


def summary():
    cv = pd.read_csv(v3("cv_results.csv"))
    best, base = best_per_variant(cv)
    cols = ["variant", "rep", "augmented", "scored", "n_features", "nu", "gamma", "clean_recall", "sd_clean_recall",
            "deg_recall", "deg_fa", "robust"] + [f"recall_{c}" for c in SCORED]
    pd.set_option("display.width", 250)
    print(f"\nbest per variant (CV only; clean-recall floor {base - 0.005:.3f}):")
    print(best[cols].round(4).to_string(index=False))
    best[cols].to_csv(v3("cv_best.csv"), index=False)


def stage_test():
    import joblib
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

    no_power_throttling()
    S = setup()
    m = S["m"]
    test = (m["role"] == "test").values
    y = m.loc[test, "label"].values
    tier = m.loc[test, "tier"].values
    cv = pd.read_csv(v3("cv_results.csv"))
    best, _ = best_per_variant(cv)
    old = load_bundle()
    rows = []
    for r in best.itertuples():
        rep, aug_name = VARIANTS[r.variant]
        X = load_rep("manifest", rep)
        Xp, Xn = X[S["idx_pos"]], X[S["idx_neg"]]
        sc = StandardScaler().fit(Xp)
        mi = mutual_info_classif(np.vstack([sc.transform(Xp), sc.transform(Xn)]),
                                 np.r_[np.ones(len(Xp)), np.zeros(len(Xn))], random_state=SEED)
        top = np.argsort(mi)[::-1][: int(r.n_features)]
        fit = np.vstack([Xp, load_rep(aug_name, rep)]) if aug_name else Xp
        svm = OneClassSVM(kernel="rbf", nu=float(r.nu), gamma=gamma_of(r.gamma)).fit(sc.transform(fit)[:, top])
        score = lambda Z: svm.decision_function(sc.transform(Z)[:, top])
        thr = float(np.quantile(score(Xn), 1 - FAR))

        def metr(cond, s):
            pred = s > thr
            return {"variant": r.variant, "condition": cond, "recall": pred[y == 1].mean(),
                    "false acceptance": pred[y == 0].mean(), "AUC": roc_auc_score(y, s),
                    "FA skin face": pred[(y == 0) & (tier == "skin_face")].mean(),
                    "FA mouth closed": pred[(y == 0) & (tier == "mouth_closed")].mean()}

        rows.append(metr("original", score(X[test])))
        for cond in DEGRADATIONS:
            if os.path.exists(v3(f"deg_{cond}_cls.npy")):
                rows.append(metr(cond, score(load_rep(f"deg_{cond}", rep))))
        bundle = {"scaler": sc, "feature_indices": top, "model": svm, "threshold": thr,
                  "target_far": FAR, "backbone": "dinov2_small", "features": rep,
                  "augmented": aug_name or "", "variant": r.variant, "config": old["config"],
                  "selected": {"n_features": int(r.n_features), "nu": float(r.nu), "gamma": r.gamma}}
        joblib.dump(bundle, v3(f"bundle_{r.variant}.joblib"))
        print(f"{r.variant}: refit, threshold {thr:+.4f}, test recall {rows[-len(DEGRADATIONS) - 1]['recall']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(v3("test_results.csv"), index=False)
    piv = df.pivot(index="condition", columns="variant", values="recall").round(3)
    piv_fa = df.pivot(index="condition", columns="variant", values="false acceptance").round(4)
    order = ["original"] + list(DEGRADATIONS)
    pd.set_option("display.width", 250)
    print("\nTEST recall by variant:\n", piv.reindex(order).to_string())
    print("\nTEST false acceptance by variant:\n", piv_fa.reindex(order).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "test", "summary"])
    ap.add_argument("--cvdeg", choices=["v1", "realistic", "both"], default="v1",
                    help="which degraded copies model selection is scored on")
    a = ap.parse_args()
    SCORED[:] = {"v1": CV_DEGRADATIONS, "realistic": CV_DEGRADATIONS_REALISTIC,
                 "both": CV_DEGRADATIONS + CV_DEGRADATIONS_REALISTIC}[a.cvdeg]
    no_power_throttling()
    {"cv": stage_cv, "test": stage_test, "summary": summary}[a.stage]()
