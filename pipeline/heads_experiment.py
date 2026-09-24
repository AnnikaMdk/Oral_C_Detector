"""
Trained one-class heads on the frozen DINOv2 features (Option B).

The main model has nothing trained by gradient descent, so there is no
learning rate, dropout or epoch count to report. This trains two small heads
on top of the same frozen features, under the same grouped 5-fold
cross-validation and the same 2% false-acceptance rule, so the comparison
with the One-Class SVM is like for like - and so the write-up has real
training curves, dropout rates and epoch counts.

    Autoencoder   384 -> 64 -> 384, score = reconstruction error
    Deep SVDD     384 -> 128 (no bias), score = -distance to a fixed centre

Early stopping watches a slice of the fold's TRAINING positives only; the
fold's validation images are never used for stopping.

    python heads_experiment.py

Outputs: v2_work/heads_results.csv, v2_work/presentation/heads_*.png
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_pipeline as rp
from run_pipeline import CONFIG, work

FAR = CONFIG["TARGET_FAR"]
SEED = CONFIG["SEED"]
EPOCHS = 200
PATIENCE = 20
LR = 1e-3
BATCH = 64
WEIGHT_DECAY = 1e-5
DROPOUTS = [0.0, 0.1, 0.2]
OUT_FIG = work("presentation")


def metrics(s_pos, s_neg, web):
    from sklearn.metrics import roc_auc_score, average_precision_score
    t = np.quantile(s_neg, 1 - FAR)
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    s = np.concatenate([s_pos, s_neg])
    return {"recall_at_far": float((s_pos > t).mean()),
            "web_recall_at_far": float((s_pos[web] > t).mean()) if web.any() else np.nan,
            "far_realized": float((s_neg > t).mean()),
            "auc": roc_auc_score(y, s), "ap": average_precision_score(y, s)}


class AutoEncoder(nn.Module):
    """384 -> 64 -> 384. Dropout only on the encoder input, as usual for
    denoising-style regularisation of a small head."""

    def __init__(self, dim, hidden=64, p=0.1):
        super().__init__()
        self.encode = nn.Sequential(nn.Dropout(p), nn.Linear(dim, hidden), nn.ReLU())
        self.decode = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.decode(self.encode(x))


class SVDDHead(nn.Module):
    """384 -> 128, no bias anywhere: a bias term lets the network map every
    input to the centre, which collapses the objective to zero."""

    def __init__(self, dim, hidden=128, p=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p), nn.Linear(dim, hidden, bias=False))

    def forward(self, x):
        return self.net(x)


def train_head(kind, Xtr, dim, p, seed=SEED, log_curve=False):
    torch.manual_seed(seed)
    X = torch.tensor(Xtr, dtype=torch.float32)
    n_hold = max(32, int(0.1 * len(X)))
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    hold, fit = X[perm[:n_hold]], X[perm[n_hold:]]

    model = AutoEncoder(dim, p=p) if kind == "autoencoder" else SVDDHead(dim, p=p)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    centre = None
    if kind == "deep_svdd":
        model.eval()
        with torch.no_grad():
            centre = model(fit).mean(0)
        centre[centre.abs() < 1e-6] = 1e-6      # keep the centre off zero

    def loss_of(batch):
        if kind == "autoencoder":
            return ((model(batch) - batch) ** 2).mean()
        return ((model(batch) - centre) ** 2).sum(1).mean()

    best, best_state, bad, curve = float("inf"), None, 0, []
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(fit))
        total = 0.0
        for i in range(0, len(fit), BATCH):
            batch = fit[order[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_of(batch)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val = loss_of(hold).item()
        curve.append((total / len(fit), val))
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    def score(Z):
        with torch.no_grad():
            z = torch.tensor(Z, dtype=torch.float32)
            if kind == "autoencoder":
                return -((model(z) - z) ** 2).mean(1).numpy()
            return -((model(z) - centre) ** 2).sum(1).numpy()

    return score, (curve if log_curve else None), len(curve)


def main():
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.svm import OneClassSVM

    os.makedirs(OUT_FIG, exist_ok=True)
    manifest, X = rp.load_model_frame()
    idx_pos = np.where((manifest["role"] == "train").values)[0]
    idx_neg = np.where((manifest["role"] == "cv").values)[0]
    groups = manifest["group_id"].values
    fold = rp.assign_folds(np.concatenate([groups[idx_pos], groups[idx_neg]]),
                           CONFIG["N_FOLDS"], SEED)
    fold_pos, fold_neg = fold[:len(idx_pos)], fold[len(idx_pos):]
    Xp, Xn = X[idx_pos], X[idx_neg]
    web_all = ~np.isin(manifest["source"].values[idx_pos], ["smartom", "faces"])
    dim = X.shape[1]
    print(f"features {dim}-d · train positives {len(Xp)} · cv negatives {len(Xn)}")

    rows, curves, epochs_used = [], {}, {}
    for k in range(CONFIG["N_FOLDS"]):
        p_tr, p_va = fold_pos != k, fold_pos == k
        n_tr, n_va = fold_neg != k, fold_neg == k
        sc = StandardScaler().fit(Xp[p_tr])
        A, V, N, Nt = (sc.transform(z) for z in (Xp[p_tr], Xp[p_va], Xn[n_va], Xn[n_tr]))
        web = web_all[p_va]
        t0 = time.time()

        # reference: the shipped model, refitted on this fold
        mi = mutual_info_classif(np.vstack([A, Nt]),
                                 np.concatenate([np.ones(len(A)), np.zeros(len(Nt))]),
                                 random_state=SEED)
        top = np.argsort(mi)[::-1][:256]
        svm = OneClassSVM(kernel="rbf", nu=0.4, gamma=0.01).fit(A[:, top])
        rows.append({"detector": "One-Class SVM (shipped)", "dropout": np.nan, "fold": k,
                     **metrics(svm.decision_function(V[:, top]),
                               svm.decision_function(N[:, top]), web)})

        for kind in ("autoencoder", "deep_svdd"):
            for p in DROPOUTS:
                score, curve, n_epochs = train_head(kind, A, dim, p, log_curve=(k == 0))
                rows.append({"detector": kind, "dropout": p, "fold": k,
                             "epochs": n_epochs, **metrics(score(V), score(N), web)})
                if k == 0:
                    curves[(kind, p)] = curve
                epochs_used.setdefault((kind, p), []).append(n_epochs)
        print(f"  fold {k + 1}/{CONFIG['N_FOLDS']} done in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(work("heads_results.csv"), index=False)

    summary = (df.groupby(["detector", "dropout"], dropna=False)
               .agg(recall=("recall_at_far", "mean"), sd=("recall_at_far", "std"),
                    web=("web_recall_at_far", "mean"), ap=("ap", "mean"),
                    auc=("auc", "mean"), epochs=("epochs", "mean"))
               .reset_index().sort_values("recall", ascending=False))
    pd.set_option("display.width", 170)
    print("\nGrouped 5-fold CV, recall at 2% false acceptance (training data only):")
    print(summary.round(3).to_string(index=False))
    summary.to_csv(work("heads_summary.csv"), index=False)

    # loss curves (fold 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, kind, title in [(axes[0], "autoencoder", "Autoencoder head"),
                            (axes[1], "deep_svdd", "Deep SVDD head")]:
        for p in DROPOUTS:
            c = curves.get((kind, p))
            if not c:
                continue
            tr = [a for a, _ in c]
            va = [b for _, b in c]
            line, = ax.plot(tr, lw=1.6, label=f"dropout {p} — train")
            ax.plot(va, lw=1.2, ls="--", color=line.get_color(), label=f"dropout {p} — held-out")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title(f"{title} (fold 1)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "heads_loss_curves.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # comparison chart
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [f"{d}" if pd.isna(p) else f"{d}\ndropout {p}" for d, p in
              zip(summary["detector"], summary["dropout"])]
    ax.bar(labels, summary["recall"], yerr=summary["sd"], capsize=3,
           color=["#3A6EA5" if "SVM" in d else "#55A868" for d in summary["detector"]])
    ax.set_ylabel("CV recall at 2% false acceptance")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("Trained heads vs the shipped One-Class SVM, same folds and same rule")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "heads_comparison.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\nwrote heads_results.csv, heads_summary.csv, heads_loss_curves.png, heads_comparison.png")


if __name__ == "__main__":
    main()
