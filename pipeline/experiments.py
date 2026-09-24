"""
Backbone x detector x augmentation experiments for the oral gatekeeper.

Uses run_pipeline's manifest, splits, preprocessing and grouped folds, so the
results are directly comparable with the main model. Every comparison is made
by grouped 5-fold cross-validation on training data only. The test set is
scored once, at the end, for the configuration cross-validation selects.

    python experiments.py augment     make augmented copies of training oral images
    python experiments.py features    extract features for every backbone
    python experiments.py cv          run the comparison, write cv_results.csv
    python experiments.py test        evaluate the CV winner on the test set once
    python experiments.py all         everything above, in order

Needs run_pipeline.py to have finished (manifest.csv and encoded images).
Outputs go to v2_work/experiments/.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "3")

import run_pipeline as rp
from run_pipeline import CONFIG, work

EXP_DIR = work("experiments")


def exp(*parts):
    return os.path.join(EXP_DIR, *parts)


BACKBONES = ["effb0", "convnext_tiny", "dinov2_small"]
AUG_COPIES = 2

# Widened grid. The main model's best settings sat at the edges of the old
# grid (nu = 0.2, 16 features), so it extends past both.
FEATURE_COUNTS = [4, 8, 16, 32, 64, 128, 256]
NU_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
GAMMA_GRID = ["scale", 1e-5, 1e-4, 1e-3, 1e-2]
KNN_K = [5, 10, 20, 50, 100]

# With augmentation the training set triples, and OCSVM cost grows roughly
# with its square. So augmented OCSVM runs only on the best no-augmentation
# configurations of the same backbone rather than the whole grid.
AUG_TOP_CONFIGS = 15

FAR = CONFIG["TARGET_FAR"]
SEED = CONFIG["SEED"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def list_digest(items):
    return hashlib.md5("\n".join(map(str, items)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment(path, k):
    """One augmented copy of an oral photo, deterministic per (path, k).

    Framing: the shorter side goes to 224 (the whole short side is visible,
    i.e. zoomed out relative to the 256 default), 256, or 300 (zoomed in).
    The 224 window is then shifted up to 40px from centre. Lighting: random
    brightness, contrast, gamma and warmth. No padding anywhere, so no
    artificial borders that only positives would carry.
    """
    seed = int(hashlib.md5(f"{path}|{k}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    size = CONFIG["IMG_SIZE"]
    im = load_rgb(path)

    short = int(rng.choice([224, 256, 300]))
    w, h = im.size
    scale = short / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((nw, nh), Image.BICUBIC)

    def offset(slack):
        centre = slack // 2
        reach = min(40, centre)
        return centre + int(rng.integers(-reach, reach + 1)) if reach else centre

    left, top = offset(nw - size), offset(nh - size)
    im = im.crop((left, top, left + size, top + size))

    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.8, 1.2))
    arr = np.asarray(im).astype(np.float32) / 255.0
    arr = arr ** rng.uniform(0.8, 1.25)
    arr[..., 0] *= rng.uniform(0.93, 1.07)   # warmer or cooler light
    arr[..., 2] *= rng.uniform(0.93, 1.07)
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


def stage_augment():
    banner(f"AUGMENT  {AUG_COPIES} copies of every training oral image")
    manifest = pd.read_csv(work("manifest.csv"))
    train_pos = manifest[(manifest["role"] == "train") & (manifest["label"] == 1)]
    os.makedirs(exp("aug"), exist_ok=True)

    rows, t0 = [], time.time()
    for i, r in enumerate(train_pos.itertuples()):
        if i and i % 500 == 0:
            print(f"    {i}/{len(train_pos)}", flush=True)
        for k in range(AUG_COPIES):
            key = hashlib.md5(f"{r.path}|{k}|aug-v1".encode("utf-8")).hexdigest()
            dest = exp("aug", f"{key}.jpg")
            if not os.path.exists(dest):
                augment(r.path, k).save(dest, "JPEG", quality=CONFIG["REENCODE_QUALITY"])
            rows.append({"path": r.path, "encoded": dest, "source": r.source,
                         "group_id": r.group_id, "copy": k})

    aug = pd.DataFrame(rows)
    aug.to_csv(exp("aug_manifest.csv"), index=False)
    print(f"  {len(aug)} augmented images in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def build_backbone(name):
    import torch.nn as nn
    from torchvision import models

    if name == "effb0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier = nn.Identity()
        fwd = lambda b: m(b)
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights="IMAGENET1K_V1")
        m.classifier[2] = nn.Identity()          # keep the norm + flatten
        fwd = lambda b: m(b)
    elif name == "dinov2_small":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small")
        fwd = lambda b: m(pixel_values=b).pooler_output
    else:
        raise ValueError(name)
    m.eval()
    return fwd


def extract(name, paths):
    import torch
    from torchvision import transforms

    # Inputs are already 224x224 from the shared preprocessing.
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    fwd = build_backbone(name)
    out, t0 = [], time.time()
    with torch.no_grad():
        for s in range(0, len(paths), 64):
            batch = torch.stack([tf(load_rgb(p)) for p in paths[s:s + 64]])
            out.append(fwd(batch).numpy())
            done = min(s + 64, len(paths))
            if s and s % 1280 == 0:
                eta = (time.time() - t0) / done * (len(paths) - done)
                print(f"    {name}: {done}/{len(paths)}  eta {eta:.0f}s", flush=True)
    print(f"  {name}: {len(paths)} images in {time.time() - t0:.0f}s")
    return np.vstack(out).astype(np.float32)


def stage_features():
    banner("FEATURES")
    manifest = pd.read_csv(work("manifest.csv"))
    aug = pd.read_csv(exp("aug_manifest.csv"))
    meta_path = exp("features_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    jobs = []
    for bb in BACKBONES:
        jobs.append((f"features_{bb}.npy", bb, manifest["encoded"].tolist()))
        jobs.append((f"features_{bb}_aug.npy", bb, aug["encoded"].tolist()))

    for fname, bb, paths in jobs:
        digest = list_digest(paths)
        if os.path.exists(exp(fname)) and meta.get(fname) == digest:
            print(f"  [cached] {fname}")
            continue
        # EfficientNet-B0 on the manifest images is exactly what
        # run_pipeline already computed; reuse it rather than redo it.
        if (fname == "features_effb0.npy" and os.path.exists(work("features.npy"))
                and len(np.load(work("features.npy"), mmap_mode="r")) == len(paths)):
            X = np.load(work("features.npy"))
            print("  effb0: reused run_pipeline features")
        else:
            X = extract(bb, paths)
        np.save(exp(fname), X)
        meta[fname] = digest
        json.dump(meta, open(meta_path, "w"), indent=1)


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def fold_metrics(s_va, s_nv, s_tr, web):
    from sklearn.metrics import roc_auc_score, average_precision_score
    t = np.quantile(s_nv, 1 - FAR)
    y = np.concatenate([np.ones(len(s_va)), np.zeros(len(s_nv))])
    s = np.concatenate([s_va, s_nv])
    return {
        "recall_at_far": float((s_va > t).mean()),
        "train_recall_at_far": float((s_tr > t).mean()),
        "web_recall_at_far": float((s_va[web] > t).mean()) if web.any() else np.nan,
        "far_realized": float((s_nv > t).mean()),
        "auc": roc_auc_score(y, s),
        "ap": average_precision_score(y, s),
    }


def summarise(per_fold):
    df = pd.DataFrame(per_fold)
    row = df.mean().to_dict()
    row["sd_recall_at_far"] = float(df["recall_at_far"].std())
    return row


def cv_setup():
    manifest = pd.read_csv(work("manifest.csv"))
    aug = pd.read_csv(exp("aug_manifest.csv"))
    idx_pos = np.where((manifest["role"] == "train").values)[0]
    idx_neg = np.where((manifest["role"] == "cv").values)[0]
    groups = manifest["group_id"].values

    # Exactly the pipeline's fold assignment, so folds match the main model.
    cv_groups = np.concatenate([groups[idx_pos], groups[idx_neg]])
    fold = rp.assign_folds(cv_groups, CONFIG["N_FOLDS"], SEED)
    fold_of_group = dict(zip(map(str, cv_groups), fold))

    return {
        "manifest": manifest, "idx_pos": idx_pos, "idx_neg": idx_neg,
        "fold_pos": fold[:len(idx_pos)], "fold_neg": fold[len(idx_pos):],
        # an augmented copy always sits in its original's fold
        "fold_aug": aug["group_id"].astype(str).map(fold_of_group).to_numpy(),
        "web_pos": ~np.isin(manifest["source"].values[idx_pos], ["smartom", "faces"]),
    }


def build_folds(X, XA, setup, with_aug, scaled):
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.feature_selection import mutual_info_classif

    Xp, Xn = X[setup["idx_pos"]], X[setup["idx_neg"]]
    folds = []
    for k in range(CONFIG["N_FOLDS"]):
        p_tr, p_va = setup["fold_pos"] != k, setup["fold_pos"] == k
        n_tr, n_va = setup["fold_neg"] != k, setup["fold_neg"] == k
        a_tr = setup["fold_aug"] != k

        fit = np.vstack([Xp[p_tr], XA[a_tr]]) if with_aug else Xp[p_tr]
        f = {"web": setup["web_pos"][p_va]}

        if scaled:
            # Scaler and MI see only real images: augmentation artefacts must
            # not decide which features get selected.
            sc = StandardScaler().fit(Xp[p_tr])
            f["tr"], f["va"] = sc.transform(Xp[p_tr]), sc.transform(Xp[p_va])
            f["nv"], f["fit"] = sc.transform(Xn[n_va]), sc.transform(fit)
            mi = mutual_info_classif(
                np.vstack([f["tr"], sc.transform(Xn[n_tr])]),
                np.concatenate([np.ones(p_tr.sum()), np.zeros(n_tr.sum())]),
                random_state=SEED)
            f["order"] = np.argsort(mi)[::-1]
        else:
            f["tr"], f["va"] = normalize(Xp[p_tr]), normalize(Xp[p_va])
            f["nv"], f["fit"] = normalize(Xn[n_va]), normalize(fit)
        folds.append(f)
    return folds


def parse_gamma(g):
    try:
        return float(g)
    except (TypeError, ValueError):
        return g


def ocsvm_grid(folds, configs, label):
    from sklearn.svm import OneClassSVM
    rows, t0 = [], time.time()
    for i, (n, nu, g) in enumerate(configs, 1):
        per = []
        for f in folds:
            top = f["order"][:n]
            m = OneClassSVM(kernel="rbf", nu=nu, gamma=parse_gamma(g)).fit(f["fit"][:, top])
            per.append(fold_metrics(m.decision_function(f["va"][:, top]),
                                    m.decision_function(f["nv"][:, top]),
                                    m.decision_function(f["tr"][:, top]), f["web"]))
        rows.append({**summarise(per), "n_features": n, "nu": nu, "gamma": str(g), "k": np.nan})
        if i % 20 == 0 or i == len(configs):
            eta = (time.time() - t0) / i * (len(configs) - i)
            print(f"    {label}: {i}/{len(configs)}  eta {eta:.0f}s", flush=True)
    return rows


def knn_grid(folds, label):
    from sklearn.neighbors import NearestNeighbors
    rows = []
    for k in KNN_K:
        per = []
        for f in folds:
            nn = NearestNeighbors(n_neighbors=k + 1).fit(f["fit"])
            score = lambda Z: -nn.kneighbors(Z)[0][:, :k].mean(1)
            # Training images are in the index, so their nearest neighbour is
            # themselves; skip it. (With augmentation their own copies are
            # still close, so kNN train recall is optimistic - read it as such.)
            s_tr = -nn.kneighbors(f["tr"])[0][:, 1:k + 1].mean(1)
            per.append(fold_metrics(score(f["va"]), score(f["nv"]), s_tr, f["web"]))
        rows.append({**summarise(per), "n_features": np.nan, "nu": np.nan,
                     "gamma": "", "k": k})
    print(f"    {label}: {len(KNN_K)} k values done", flush=True)
    return rows


def stage_cv():
    banner(f"CV  recall at {100 * FAR:g}% false acceptance, grouped {CONFIG['N_FOLDS']}-fold")
    setup = cv_setup()
    print(f"  train positives {len(setup['idx_pos'])}, cv negatives {len(setup['idx_neg'])}, "
          f"augmented copies {len(setup['fold_aug'])}")

    out_path = exp("cv_results.csv")
    all_rows = []

    def record(rows, bb, detector, with_aug):
        for r in rows:
            r.update({"backbone": bb, "detector": detector, "augmented": with_aug})
        all_rows.extend(rows)
        pd.DataFrame(all_rows).to_csv(out_path, index=False)   # survives a crash

    for bb in BACKBONES:
        X = np.load(exp(f"features_{bb}.npy"))
        XA = np.load(exp(f"features_{bb}_aug.npy"))
        dim = X.shape[1]
        print(f"\n  --- {bb} ({dim} dims) ---")

        t0 = time.time()
        f_plain = build_folds(X, XA, setup, with_aug=False, scaled=True)
        f_aug = build_folds(X, XA, setup, with_aug=True, scaled=True)
        print(f"  folds and MI rankings ready in {time.time() - t0:.0f}s")

        grid = [(n, nu, g) for n in FEATURE_COUNTS if n <= dim
                for nu in NU_GRID for g in GAMMA_GRID]
        plain = ocsvm_grid(f_plain, grid, f"{bb} OCSVM")
        record(plain, bb, "ocsvm_mi", False)

        best = (pd.DataFrame(plain).sort_values(["recall_at_far", "ap"], ascending=False)
                .head(AUG_TOP_CONFIGS))
        top_configs = [(int(r.n_features), r.nu, r.gamma) for r in best.itertuples()]
        record(ocsvm_grid(f_aug, top_configs, f"{bb} OCSVM + aug"), bb, "ocsvm_mi", True)

        record(knn_grid(build_folds(X, XA, setup, with_aug=False, scaled=False),
                        f"{bb} kNN"), bb, "knn", False)
        record(knn_grid(build_folds(X, XA, setup, with_aug=True, scaled=False),
                        f"{bb} kNN + aug"), bb, "knn", True)

    leaderboard()


def leaderboard():
    cv = pd.read_csv(exp("cv_results.csv"))
    cv["gamma"] = cv["gamma"].fillna("").astype(str)
    best = (cv.sort_values(["recall_at_far", "ap"], ascending=False)
            .groupby(["backbone", "detector", "augmented"]).head(1)
            .sort_values(["recall_at_far", "ap"], ascending=False))
    cols = ["backbone", "detector", "augmented", "recall_at_far", "sd_recall_at_far",
            "web_recall_at_far", "train_recall_at_far", "far_realized", "ap", "auc",
            "n_features", "nu", "gamma", "k"]
    pd.set_option("display.width", 220)
    print("\nBest configuration per condition (CV, training data only):")
    print(best[cols].round(3).to_string(index=False))
    best[cols].to_csv(exp("leaderboard.csv"), index=False)


# ---------------------------------------------------------------------------
# Test - once, for the CV winner
# ---------------------------------------------------------------------------

def stage_test():
    import joblib
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.neighbors import NearestNeighbors
    from sklearn.svm import OneClassSVM

    cv = pd.read_csv(exp("cv_results.csv"))
    cv["gamma"] = cv["gamma"].fillna("").astype(str)
    w = cv.sort_values(["recall_at_far", "ap"], ascending=False).iloc[0]
    bb, det, with_aug = w["backbone"], w["detector"], bool(w["augmented"])
    banner(f"TEST  CV winner: {bb} / {det} / augmented={with_aug}")

    manifest = pd.read_csv(work("manifest.csv"))
    X = np.load(exp(f"features_{bb}.npy"))
    XA = np.load(exp(f"features_{bb}_aug.npy"))
    train = (manifest["role"] == "train").values
    cvneg = (manifest["role"] == "cv").values
    test = (manifest["role"] == "test").values
    fit = np.vstack([X[train], XA]) if with_aug else X[train]

    if det == "ocsvm_mi":
        sc = StandardScaler().fit(X[train])
        mi = mutual_info_classif(
            np.vstack([sc.transform(X[train]), sc.transform(X[cvneg])]),
            np.concatenate([np.ones(train.sum()), np.zeros(cvneg.sum())]),
            random_state=SEED)
        top = np.argsort(mi)[::-1][: int(w["n_features"])]
        model = OneClassSVM(kernel="rbf", nu=float(w["nu"]),
                            gamma=parse_gamma(w["gamma"])).fit(sc.transform(fit)[:, top])
        score = lambda Z: model.decision_function(sc.transform(Z)[:, top])
        desc = f"{int(w['n_features'])} features, nu={w['nu']}, gamma={w['gamma']}"
        bundle = {"scaler": sc, "feature_indices": top, "model": model}
    else:
        k = int(w["k"])
        nn = NearestNeighbors(n_neighbors=k).fit(normalize(fit))
        score = lambda Z: -nn.kneighbors(normalize(Z))[0].mean(1)
        desc = f"k={k}"
        bundle = {"index": nn, "k": k}

    threshold = float(np.quantile(score(X[cvneg]), 1 - FAR))
    s = score(X[test])
    y = manifest.loc[test, "label"].values
    src = manifest.loc[test, "source"].values
    tier = manifest.loc[test, "tier"].values
    pred = (s > threshold).astype(int)
    m = rp.scores_to_metrics(y, pred)

    print(f"  {desc}; threshold {threshold:+.4f} set on CV negatives")
    print(f"  CV:   recall {w['recall_at_far']:.3f} (sd {w['sd_recall_at_far']:.3f}), "
          f"web-style {w['web_recall_at_far']:.3f}")
    print(f"  TEST: recall {m['recall']:.3f}, specificity {m['specificity']:.3f}, "
          f"false acceptance {m['far']:.3%}")

    by_source = {s_: float(pred[(y == 1) & (src == s_)].mean())
                 for s_ in sorted(set(src[y == 1]))}
    by_tier = {t: float((pred[(y == 0) & (tier == t)] == 0).mean())
               for t in sorted(set(tier[y == 0]))}
    for s_, r in by_source.items():
        print(f"    recall {s_:12s} {r:.3f}")
    for t, r in by_tier.items():
        print(f"    rejected {t:14s} {r:.3f}")

    main = pd.read_csv(work("train_val_test.csv")).set_index("split")
    print(f"\n  main model for comparison: test recall {main.loc['test', 'recall']:.3f}, "
          f"false acceptance {main.loc['test', 'far']:.3%}")

    result = {"backbone": bb, "detector": det, "augmented": with_aug, "config": desc,
              "threshold": threshold, "cv": w.to_dict(), "test": m,
              "test_recall_by_source": by_source, "test_rejection_by_tier": by_tier}
    json.dump(result, open(exp("test_result.json"), "w"), indent=1, default=str)
    joblib.dump({**bundle, "threshold": threshold, "backbone": bb, "detector": det,
                 "augmented": with_aug}, exp("winner.joblib"))
    print("\n  saved", exp("test_result.json"))


# ---------------------------------------------------------------------------

STAGES = {"augment": stage_augment, "features": stage_features,
          "cv": stage_cv, "test": stage_test}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["all", "leaderboard"])
    args = ap.parse_args()
    os.makedirs(EXP_DIR, exist_ok=True)
    np.random.seed(SEED)

    if not os.path.exists(work("manifest.csv")):
        sys.exit("Run run_pipeline.py first.")

    if args.stage == "leaderboard":
        leaderboard()
    elif args.stage == "all":
        for fn in STAGES.values():
            fn()
    else:
        STAGES[args.stage]()


if __name__ == "__main__":
    main()
