"""
Visual report for the V2 pipeline.

Reads whatever stages run_pipeline.py has finished and renders one
self-contained HTML file - tables, feature selection, CV sweep, confusion
matrix, curves, and image samples including the model's worst mistakes.
Sections for unfinished stages are skipped, so this can be run at any point.

    python report.py                       main model
    python report.py --variant mouthpos    closed/parted mouths positive

Output: v2_work/report[_variant]/report.html (+ each figure as a PNG)
"""

import base64
import html
import io
import math
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import sys

from run_pipeline import (CONFIG, VARIANTS, load_model_frame, variant_file,
                          variant_suffix, work)

warnings.filterwarnings("ignore")

# Which model to report on:  python report.py [--variant mouthpos]
if "--variant" in sys.argv:
    CONFIG["VARIANT"] = sys.argv[sys.argv.index("--variant") + 1]
if CONFIG["VARIANT"] not in VARIANTS:
    raise SystemExit(f"unknown variant {CONFIG['VARIANT']!r}; choose from {list(VARIANTS)}")

REPORT_DIR = work("report" + variant_suffix())
SEED = CONFIG["SEED"]
TIER_ORDER = ["oral", "mouth_closed", "mouth_unclear",
              "cheek_left", "cheek_right", "nose_bridge", "forehead", "chin",
              "skin_face", "skin_body"]

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.labelsize": 9, "font.size": 9,
})


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

sections = []
_fig_count = [0]


def exists(name):
    return os.path.exists(work(name))


def figure_html(fig, name, caption=""):
    _fig_count[0] += 1
    fname = f"{_fig_count[0]:02d}_{name}.png"
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    fig.savefig(os.path.join(REPORT_DIR, fname), bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f'<figure><img src="data:image/png;base64,{data}" alt="{name}">{cap}</figure>'


def table_html(df, floatfmt="{:.3f}", index=False):
    return df.to_html(
        index=index, border=0, classes="tbl",
        float_format=lambda v: floatfmt.format(v), na_rep="—",
    )


def add(title, *parts, note=""):
    body = "".join(parts)
    note_html = f'<p class="note">{note}</p>' if note else ""
    sections.append((title, note_html + body))


def image_grid(paths, titles, name, caption="", ncols=6, thumb=180):
    if not paths:
        return '<p class="note">No images in this group.</p>'
    nrows = math.ceil(len(paths) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.1, nrows * 2.35))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, path, title in zip(axes, paths, titles):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((thumb, thumb))
                ax.imshow(im)
        except Exception:
            ax.text(0.5, 0.5, "unreadable", ha="center", va="center")
        ax.set_title(title, fontsize=7)
    fig.tight_layout()
    return figure_html(fig, name, caption)


def sample(df, n):
    return df.sample(min(n, len(df)), random_state=SEED) if len(df) else df


# ---------------------------------------------------------------------------
# 0. De-duplication and roles
# ---------------------------------------------------------------------------

def _pos_label(r):
    cat = str(r["category"]).split(". ", 1)[-1]
    site = r["site"] if isinstance(r["site"], str) else ""
    site = site.split(". ", 1)[-1]
    return f"{r['source']}\n{cat}" + (f" / {site}" if site else "")


def section_dedup():
    if not (exists("positives.csv") and exists("positive_files.csv")):
        return
    files = pd.read_csv(work("positive_files.csv"))
    pos = pd.read_csv(work("positives.csv"))
    test_clusters = set(pos.loc[pos["role"] == "test", "cluster"])

    rows = []
    for source, g in files.groupby("source", sort=False):
        mine = pos[pos["source"] == source]
        rows.append({
            "source": source, "files": len(g),
            "distinct images": g["cluster"].nunique(),
            "distinct with a copy in the test set": (
                "—" if source == "zaidpy"
                else g.loc[g["cluster"].isin(test_clusters), "cluster"].nunique()),
            "train": int((mine["role"] == "train").sum()),
            "test": int((mine["role"] == "test").sum()),
        })
    table = table_html(pd.DataFrame(rows))

    sets = files.groupby("source")["cluster"].apply(set)
    names = list(sets.index)
    overlap = pd.DataFrame([[len(sets[a] & sets[b]) for b in names] for a in names],
                           index=names, columns=names)
    overlap_html = table_html(overlap, index=True)

    counts = pos.groupby(["role", "source"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    left = np.zeros(len(counts))
    for source in counts.columns:
        ax.barh(counts.index, counts[source], left=left, label=source)
        left += counts[source].values
    ax.set_xlabel("distinct images")
    ax.set_title("Positive images by role and source, after de-duplication")
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    bars = figure_html(fig, "dedup_roles")

    pool_sources = ["muhammadatef", "zaidpy", "mendeley"]
    pool = files[files["source"].isin(pool_sources)]
    shared = [c for c, g in pool.groupby("cluster") if g["source"].nunique() == 3]
    rng = np.random.default_rng(SEED)
    picks = rng.choice(shared, size=min(4, len(shared)), replace=False) if shared else []
    paths, titles = [], []
    for c in picks:
        g = pool[pool["cluster"] == c]
        for s in pool_sources:
            r = g[g["source"] == s].iloc[0]
            paths.append(r["path"])
            titles.append(f"{s}\n{r['category']} / {os.path.basename(r['path'])}")
    dup_grid = image_grid(paths, titles, "dedup_same_image",
                          "Each row is one photograph, found in all three datasets "
                          "under the folders and filenames shown.", ncols=3, thumb=220)

    sm = pos[(pos["source"] == "smartom") & (pos["role"] == "train")]
    comp = ""
    if len(sm):
        pivot = sm.groupby(["site", "category"]).size().unstack(fill_value=0)
        pivot["total"] = pivot.sum(axis=1)
        comp = ("<h3>SMART-OM training images by site and clinical category</h3>"
                + table_html(pivot, index=True))

    tr = pos[pos["role"] == "train"]
    parts = [sample(g, 3) for _, g in tr[tr["source"] == "smartom"].groupby("category")]
    parts.append(sample(tr[tr["source"] != "smartom"], 6))
    smp = pd.concat(parts) if parts else tr.head(0)
    train_grid = image_grid(smp["path"].tolist(), [_pos_label(r) for _, r in smp.iterrows()],
                            "dedup_train_samples",
                            "Training positives: SMART-OM by clinical category, then "
                            "Kaggle/Mendeley images with no copy in the test set.")

    te = sample(pos[pos["role"] == "test"], 12)
    test_grid = image_grid(te["path"].tolist(), [_pos_label(r) for _, r in te.iterrows()],
                           "dedup_test_samples",
                           "Test positives: zaidpy, one file per distinct image.")

    add("1. Positives — de-duplication and roles",
        table, bars, "<h3>Distinct images shared between sources</h3>", overlap_html,
        "<h3>The same photograph in all three Kaggle/Mendeley datasets</h3>", dup_grid,
        comp, "<h3>Training samples</h3>", train_grid,
        "<h3>Test samples</h3>", test_grid,
        note=f"Images are clustered by perceptual hash (256-bit dHash, Hamming ≤ "
             f"{CONFIG['DUP_HAMMING']}). {int(100 * CONFIG['ZAIDPY_TEST_FRACTION'])}% of "
             "zaidpy's distinct images, stratified by folder, form the test set; every "
             "cluster containing one of them is kept out of training, and each side keeps "
             "one file per cluster. SMART-OM "
             "shares no images with the other sources; "
             f"{int(100 * CONFIG['SMARTOM_TEST_FRACTION'])}% of its patients, stratified by "
             "their most severe category, are held out for testing. CV groups SMART-OM by "
             "patient and "
             "everything else by cluster.")


# ---------------------------------------------------------------------------
# 1. Audit
# ---------------------------------------------------------------------------

def section_audit():
    if not exists("positive_audit.csv"):
        return
    df = pd.read_csv(work("positive_audit.csv"))

    counts = df.groupby(["source", "verdict"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["flagged"] = df[df["action"] == "flag"].groupby("source").size()
    counts["flagged"] = counts["flagged"].fillna(0).astype(int)
    counts["contamination %"] = 100 * counts["flagged"] / counts["total"]
    table = table_html(counts.reset_index(), floatfmt="{:.1f}")

    faces = df[df["openness"].notna()]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = np.linspace(0, max(0.6, faces["openness"].max() if len(faces) else 0.6), 45)
    for source, grp in faces.groupby("source"):
        ax.hist(grp["openness"], bins=bins, alpha=0.55, label=f"{source} (n={len(grp)})")
    ax.axvline(CONFIG["CLOSED_MAX"], color="k", ls="--", lw=1)
    ax.axvline(CONFIG["UNCLEAR_MAX"], color="k", ls=":", lw=1)
    ax.text(CONFIG["CLOSED_MAX"], ax.get_ylim()[1] * 0.92, " closed", fontsize=8)
    ax.text(CONFIG["UNCLEAR_MAX"], ax.get_ylim()[1] * 0.80, " unclear", fontsize=8)
    ax.set_xlabel("mouth openness (inner-lip gap / mouth width)")
    ax.set_ylabel("images")
    ax.set_title("Openness of positives where a face was detected")
    ax.legend(fontsize=8)
    hist = figure_html(fig, "audit_openness",
                       "Only images with a detectable face have an openness value. "
                       "Everything left of the dotted line is flagged.")

    flagged = sample(df[df["action"] == "flag"], 18)
    flagged_grid = image_grid(
        flagged["path"].tolist(),
        [f"{s}\n{v.replace('face_mouth_', '')} {o:.3f}"
         for s, v, o in zip(flagged["source"], flagged["verdict"], flagged["openness"])],
        "audit_flagged",
        "Flagged by the openness rule. Not applied: on mouth close-ups MediaPipe "
        "hallucinates a full face, so these are overwhelmingly genuine oral images.",
    )

    kept_open = sample(df[df["verdict"] == "face_mouth_open"], 6)
    closeups = sample(df[df["verdict"] == "no_face_closeup"], 12)
    kept = pd.concat([kept_open, closeups])
    kept_grid = image_grid(
        kept["path"].tolist(),
        [f"{s}\n{v.replace('face_mouth_', 'face, ').replace('_', ' ')}"
         for s, v in zip(kept["source"], kept["verdict"])],
        "audit_kept",
        "Kept: face with the mouth open (first row), then close-ups where no face "
        "is detectable — the bulk of every oral dataset.",
    )

    add("1b. Positive-class audit (informational — not applied)",
        table, hist, "<h3>Flagged — not applied</h3>", flagged_grid,
        "<h3>Kept</h3>", kept_grid,
        note="The openness rule was meant to remove closed-mouth photos from the "
             "positive class. It is not applied: on mouth close-ups MediaPipe "
             "hallucinates a complete, correctly scaled face (98% of flagged images had "
             "eyes, nose and chin landmarks in frame), so a 'closed' reading mostly marks "
             "genuine oral images. Shown as evidence for that decision.")


# ---------------------------------------------------------------------------
# 2. Negatives
# ---------------------------------------------------------------------------

def section_negatives():
    if not exists("negatives.csv"):
        return
    neg = pd.read_csv(work("negatives.csv"))

    tier_counts = neg["tier"].value_counts().rename_axis("tier").reset_index(name="crops")
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.barh(tier_counts["tier"], tier_counts["crops"], color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlabel("crops")
    ax.set_title(f"Negative crops by tier — {neg['group_id'].nunique()} distinct faces")
    bars = figure_html(fig, "negatives_tiers")

    grids = []
    for tier in [t for t in TIER_ORDER if t in set(neg["tier"])]:
        s = sample(neg[neg["tier"] == tier], 6)
        grids.append(image_grid(
            s["path"].tolist(),
            [f"{tier}\nopenness {o:.3f}" for o in s["openness"]],
            f"negatives_{tier}", ncols=6,
        ))

    add("2. Generated negatives (CelebA-HQ)",
        table_html(tier_counts), bars, "<h3>Samples per tier</h3>", *grids,
        note=f"Mouth-region crops at {CONFIG['CROP_MARGIN']}× mouth width, kept only when "
             "the mouth is closed or unclear. Faces with a genuinely open mouth were "
             f"skipped rather than labelled either way. Other regions use "
             f"{CONFIG['REGION_MARGIN']}× mouth width and are rejected if any mouth "
             "landmark falls inside the crop.")


# ---------------------------------------------------------------------------
# 3. Manifest
# ---------------------------------------------------------------------------

def section_manifest():
    if not exists("manifest.csv"):
        return
    m = (load_model_frame()[0] if exists("features.npy")
         else pd.read_csv(work("manifest.csv")))
    table = (m.groupby(["role", "label", "tier"]).size()
              .rename("images").reset_index())
    table["label"] = table["label"].map({1: "positive", 0: "negative"})
    by_source = (m[m["label"] == 1].groupby(["role", "source", "tier"]).size()
                 .rename("images").reset_index())
    variant_note = (
        " In this model, closed and parted mouth crops are positives: those from "
        "the CV half of the faces train, those from the test half are tested."
        if CONFIG["VARIANT"] == "mouthpos" else "")
    add("3. Dataset and splits",
        "<h3>By role and tier</h3>", table_html(table),
        "<h3>Positive sources</h3>", table_html(by_source),
        note="train = one-class fit, positives only. cv = negatives used only to rank "
             "features and to measure rejection inside cross-validation. test = never "
             f"seen until the final evaluation: {int(100 * CONFIG['ZAIDPY_TEST_FRACTION'])}% "
             f"of zaidpy's distinct images, {int(100 * CONFIG['SMARTOM_TEST_FRACTION'])}% of "
             "SMART-OM's patients, the held-out half of the CelebA faces (split by face) "
             f"and {int(100 * CONFIG['SKIN_TEST_FRACTION'])}% of the PAD-UFES skin-lesion "
             "patients (split by patient), so no person appears on both sides. "
             f"Lip lesions ({', '.join(CONFIG['SKIN_EXCLUDE_REGIONS'])}) are excluded."
             + variant_note)


# ---------------------------------------------------------------------------
# 4. Feature selection
# ---------------------------------------------------------------------------

def load_model_space():
    """Recreate the final model's inputs exactly as stage_eval built them."""
    import joblib
    m, X = load_model_frame()
    bundle = joblib.load(work(variant_file("oral_gatekeeper_v2.joblib")))
    return m, X, bundle


def section_features():
    if not (exists("features.npy") and exists("manifest.csv")):
        return
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler

    m, X = load_model_frame()

    train = (m["role"] == "train").values
    cvneg = (m["role"] == "cv").values
    scaler = StandardScaler().fit(X[train])
    Xa = scaler.transform(X[train])
    Xb = scaler.transform(X[cvneg])

    t0 = time.time()
    mi = mutual_info_classif(
        np.vstack([Xa, Xb]),
        np.concatenate([np.ones(len(Xa)), np.zeros(len(Xb))]),
        random_state=SEED,
    )
    print(f"  MI recomputed in {time.time() - t0:.0f}s")
    np.save(work("mi_scores.npy"), mi)
    order = np.argsort(mi)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    ax.plot(np.arange(1, len(mi) + 1), mi[order], color="#4C72B0")
    for k in CONFIG["FEATURE_COUNTS"]:
        ax.axvline(k, color="grey", ls=":", lw=0.8)
        ax.text(k, mi[order][0] * 0.97, str(k), fontsize=7, rotation=90, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("feature rank (log scale)")
    ax.set_ylabel("mutual information with label")
    ax.set_title(f"MI of all {len(mi)} {CONFIG['BACKBONE']} dimensions, ranked")

    ax = axes[1]
    top = order[:30]
    ax.barh([f"dim {i}" for i in top][::-1], mi[top][::-1], color="#55A868")
    ax.set_xlabel("mutual information")
    ax.set_title("Top 30 dimensions")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    curve = figure_html(fig, "mi_ranking",
                        "Dotted lines mark the feature counts tried in CV. Where the curve "
                        "flattens, extra dimensions add little information.")

    summary = pd.DataFrame({
        "top k": CONFIG["FEATURE_COUNTS"],
        "share of total MI": [mi[order[:k]].sum() / mi.sum() for k in CONFIG["FEATURE_COUNTS"]],
        "weakest MI kept": [mi[order[k - 1]] for k in CONFIG["FEATURE_COUNTS"]],
    })

    add("4. Feature selection — mutual information",
        curve, table_html(summary),
        note="Ranked on the full training positives against the CV negatives, which is "
             "how the final model chose its features. Inside cross-validation the ranking "
             "is recomputed per fold from that fold's training positives and the other "
             "folds' negatives, so it never sees the negatives the fold is scored on.")


# ---------------------------------------------------------------------------
# 5. Cross-validation
# ---------------------------------------------------------------------------

def select_best(cv_df):
    return cv_df.sort_values(["recall_at_far", "ap"], ascending=False).iloc[0]


def section_cv():
    name = variant_file("cv_results.csv")
    if not exists(name):
        return
    cv = pd.read_csv(work(name))
    if "recall_at_far" not in cv.columns:
        return
    cv["gamma"] = cv["gamma"].astype(str)
    best = select_best(cv)
    far_pct = f"{100 * CONFIG['TARGET_FAR']:g}%"

    cols = ["n_features", "nu", "gamma", "recall_at_far", "sd_recall_at_far",
            "train_recall_at_far", "web_recall_at_far", "far_realized", "ap", "auc"]
    per_n = (cv.sort_values(["recall_at_far", "ap"], ascending=False)
             .groupby("n_features").head(1).sort_values("n_features")[cols])

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = per_n["n_features"]
    ax.errorbar(x, per_n["recall_at_far"], yerr=per_n["sd_recall_at_far"], marker="o",
                capsize=3, label="validation recall (± fold sd)")
    ax.plot(x, per_n["train_recall_at_far"], marker="^", ls="--", label="train recall")
    ax.plot(x, per_n["web_recall_at_far"], marker="s",
            label="validation recall, web-style photos")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels(x)
    ax.set_xlabel("selected features")
    ax.set_ylabel(f"recall at {far_pct} false acceptance")
    ax.set_ylim(0, 1.01)
    ax.set_title("Best configuration at each feature count")
    ax.legend(fontsize=8, loc="lower right")
    sweep = figure_html(fig, "cv_sweep",
                        f"Every point is held to {far_pct} false acceptance on its fold's "
                        "held-out negatives. A large gap between train and validation "
                        "recall would signal overfitting; a gap between all photos and "
                        "web-style photos signals domain shift.")

    at_n = cv[cv["n_features"] == best["n_features"]]
    gammas = list(dict.fromkeys(cv["gamma"]))
    nus = sorted(cv["nu"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, metric, cmap, label in [
            (axes[0], "recall_at_far", "viridis", f"recall at {far_pct} FA"),
            (axes[1], "ap", "magma", "average precision")]:
        grid = at_n.pivot_table(index="nu", columns="gamma", values=metric)
        grid = grid.reindex(index=nus, columns=gammas)
        im = ax.imshow(grid.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(gammas)))
        ax.set_xticklabels(gammas, rotation=30, fontsize=8)
        ax.set_yticks(range(len(nus)))
        ax.set_yticklabels(nus, fontsize=8)
        ax.set_xlabel("gamma")
        ax.set_ylabel("nu")
        ax.set_title(f"CV {label} at {int(best['n_features'])} features")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v < 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    heat = figure_html(fig, "cv_heatmap",
                       "At a fixed false-acceptance rate, nu no longer just moves the "
                       "cut-off: these maps show how well each setting separates the classes.")

    top10 = cv.sort_values(["recall_at_far", "ap"], ascending=False).head(10)[cols]

    add("5. Model selection — grouped 5-fold cross-validation",
        sweep, heat, "<h3>Best per feature count</h3>", table_html(per_n),
        "<h3>Top 10 configurations</h3>", table_html(top10),
        note=f"Selection criterion: highest validation recall with each fold's threshold "
             f"set so {far_pct} of its held-out negatives are accepted; average precision "
             "breaks ties. Folds are shared by positives and negatives and grouped by "
             "patient, duplicate cluster or face, and features are ranked on the other "
             f"folds' negatives. Selected: {int(best['n_features'])} features, "
             f"nu={best['nu']}, gamma={best['gamma']}. "
             f"{len(cv)} configurations × {CONFIG['N_FOLDS']} folds.")


# ---------------------------------------------------------------------------
# 6. Final evaluation
# ---------------------------------------------------------------------------

def section_eval():
    if not (exists(variant_file("train_val_test.csv"))
            and exists(variant_file("oral_gatekeeper_v2.joblib"))):
        return
    from sklearn.decomposition import PCA
    from sklearn.metrics import (average_precision_score, confusion_matrix,
                                 precision_recall_curve, roc_auc_score, roc_curve)

    m, X, bundle = load_model_space()
    scaler, top, model = bundle["scaler"], bundle["feature_indices"], bundle["model"]

    test = (m["role"] == "test").values
    train = (m["role"] == "train").values
    tm = m[test].reset_index(drop=True)
    Xt = scaler.transform(X[test])[:, top]
    y = tm["label"].values
    score = model.decision_function(Xt)
    threshold = bundle.get("threshold", 0.0)
    pred = (score > threshold).astype(int)
    tm["score"], tm["pred"] = score, pred

    report = pd.read_csv(work(variant_file("train_val_test.csv")))

    # acceptance per positive source, train and test side by side
    def src_label(df):
        return np.where(df["source"] == "faces",
                        "faces / " + df["tier"].astype(str), df["source"])

    tr = m[train].reset_index(drop=True)
    tr_pred = (model.decision_function(scaler.transform(X[train])[:, top])
               > threshold).astype(int)
    tr_src = src_label(tr)
    acc_rows = [{"split": "train", "source": s, "n": int((tr_src == s).sum()),
                 "accepted": tr_pred[tr_src == s].mean()}
                for s in sorted(set(tr_src))]
    te_pos = tm[tm["label"] == 1].reset_index(drop=True)
    te_src = src_label(te_pos)
    for s in sorted(set(te_src)):
        sel = te_src == s
        acc_rows.append({"split": "test", "source": s, "n": int(sel.sum()),
                         "accepted": te_pos["pred"].values[sel].mean()})
    acceptance = pd.DataFrame(acc_rows)

    # Recall by folder: zaidpy's clinical-looking CANCER folders against its
    # everyday-looking NON CANCER ones, and SMART-OM by clinical category.
    by_folder = pd.DataFrame()
    if exists("positives.csv"):
        cats = pd.read_csv(work("positives.csv"))[["path", "category"]]
        z = tm[(tm["label"] == 1) & tm["source"].isin(["zaidpy", "smartom"])].merge(
            cats, on="path", how="left")
        if len(z):
            def folder(r):
                cat = str(r["category"])
                if r["source"] == "zaidpy":
                    sub = "Dataset 2.0" if "2.0" in r["path"] else "Oral Cancer Dataset"
                    return f"zaidpy / {sub} / {cat}"
                return f"SMART-OM / {cat}"
            z["folder"] = z.apply(folder, axis=1)
            by_folder = (z.groupby("folder")["pred"]
                         .agg(n="count", recall="mean").reset_index())

    # confusion matrix + curves
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    labels = ["non-oral", "oral"]
    for i in range(2):
        for j in range(2):
            pct = 100 * cm[i, j] / max(cm[i].sum(), 1)
            ax.text(j, i, f"{cm[i, j]}\n{pct:.1f}% of row", ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"pred {l}" for l in labels])
    ax.set_yticks([0, 1]); ax.set_yticklabels([f"true {l}" for l in labels])
    ax.set_title("Confusion matrix — test")

    fpr, tpr, _ = roc_curve(y, score)
    axes[1].plot(fpr, tpr, lw=2, label=f"ROC-AUC {roc_auc_score(y, score):.4f}")
    axes[1].plot([0, 1], [0, 1], ls=":", color="grey")
    far = cm[0, 1] / max(cm[0].sum(), 1)
    rec = cm[1, 1] / max(cm[1].sum(), 1)
    axes[1].scatter([far], [rec], color="crimson", zorder=5, label="operating point")
    axes[1].set_xlabel("false acceptance rate")
    axes[1].set_ylabel("recall (oral accepted)")
    axes[1].set_title("ROC — test")
    axes[1].legend(fontsize=8)

    prec, recl, _ = precision_recall_curve(y, score)
    axes[2].plot(recl, prec, lw=2, label=f"AP {average_precision_score(y, score):.4f}")
    axes[2].set_xlabel("recall")
    axes[2].set_ylabel("precision")
    axes[2].set_title("Precision–recall — test")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    curves = figure_html(fig, "eval_confusion_curves",
                         "The red point is where the selected model actually operates.")

    # score distributions by tier
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bins = np.linspace(np.percentile(score, 0.5), np.percentile(score, 99.5), 60)
    for tier in [t for t in TIER_ORDER if t in set(tm["tier"])]:
        ax.hist(tm.loc[tm["tier"] == tier, "score"], bins=bins, histtype="step",
                lw=1.6, label=f"{tier} (n={(tm['tier'] == tier).sum()})")
    ax.axvline(threshold, color="k", ls="--", lw=1)
    ax.text(threshold, ax.get_ylim()[1] * 0.95, "  accept →", fontsize=8)
    ax.set_xlabel("decision_function score")
    ax.set_ylabel("images")
    ax.set_title("Score distribution by tier — test")
    ax.legend(fontsize=8)
    dist = figure_html(fig, "eval_score_dist",
                       f"The dashed line is the operating threshold ({threshold:+.3f}), set "
                       f"so {100 * CONFIG['TARGET_FAR']:g}% of CV negatives pass. Negatives "
                       "to its right got through.")

    # rejection by tier
    rej = []
    for tier in [t for t in TIER_ORDER if t in set(tm.loc[tm["label"] == 0, "tier"])]:
        sel = (tm["label"] == 0) & (tm["tier"] == tier)
        rate = (tm.loc[sel, "pred"] == 0).mean()
        rej.append({"tier": tier, "n": int(sel.sum()), "rejected": rate,
                    "falsely accepted": 1 - rate})
    rej = pd.DataFrame(rej)
    fig, ax = plt.subplots(figsize=(7, 2.9))
    ax.barh(rej["tier"], rej["rejected"], color="#C44E52")
    for i, v in enumerate(rej["rejected"]):
        ax.text(min(v, 0.97), i, f" {100 * v:.1f}%", va="center", fontsize=8,
                ha="right" if v > 0.9 else "left", color="white" if v > 0.9 else "black")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("rejection rate")
    ax.set_title("Rejection by negative type — test")
    rej_fig = figure_html(fig, "eval_rejection_tiers")

    # PCA of the selected feature space
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xt), size=min(3000, len(Xt)), replace=False)
    Z = PCA(n_components=2, random_state=SEED).fit_transform(Xt[idx])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for tier in [t for t in TIER_ORDER if t in set(tm["tier"])]:
        sel = (tm["tier"].values[idx] == tier)
        ax.scatter(Z[sel, 0], Z[sel, 1], s=7, alpha=0.55, label=tier)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.set_title(f"Test set in the selected {len(top)}-feature space (PCA)")
    ax.legend(fontsize=8, markerscale=2)
    pca = figure_html(fig, "eval_pca",
                      "A linear 2-D view only — overlap here does not mean the "
                      "RBF boundary cannot separate the classes.")

    # the model's mistakes
    fa = tm[(tm["label"] == 0) & (tm["pred"] == 1)].sort_values("score", ascending=False).head(18)
    fr = tm[(tm["label"] == 1) & (tm["pred"] == 0)].sort_values("score").head(18)
    fa_grid = image_grid(fa["path"].tolist(),
                         [f"{t}\nscore {s:+.2f}" for t, s in zip(fa["tier"], fa["score"])],
                         "errors_false_accept",
                         "Non-oral images the model ACCEPTED, most confident first. "
                         "These are the failures the objective cares about.")
    fr_grid = image_grid(fr["path"].tolist(),
                         [f"{src}\nscore {s:+.2f}" for src, s in zip(fr["source"], fr["score"])],
                         "errors_false_reject",
                         "Genuine oral images the model REJECTED, most confident first. "
                         "The price of holding false acceptance at the target.")

    tn_ok = tm[(tm["label"] == 0) & (tm["pred"] == 0)].sort_values("score").head(6)
    tp_ok = tm[(tm["label"] == 1) & (tm["pred"] == 1)].sort_values("score", ascending=False).head(6)
    ok = pd.concat([tp_ok, tn_ok])
    ok_grid = image_grid(ok["path"].tolist(),
                         [f"{t}\nscore {s:+.2f}"
                          for l, t, s in zip(ok["label"], ok["tier"], ok["score"])],
                         "correct_confident",
                         "Most confident correct decisions: accepted oral (first row), "
                         "rejected non-oral (second row).")

    tm[["path", "source", "tier", "label", "pred", "score"]].to_csv(
        work(variant_file("test_predictions.csv")), index=False)

    repeats = ""
    if exists(variant_file("repeat_splits.csv")):
        rep = pd.read_csv(work(variant_file("repeat_splits.csv")))
        cols = ["recall", "recall_zaidpy", "recall_smartom",
                "false_acceptance", "fa_skin_face", "fa_mouth_closed"]
        spread = (rep[cols].agg(["mean", "std", "min", "max"]).T
                  .reset_index().rename(columns={"index": "metric"}))
        repeats = ("<h3>Repeated random splits</h3>" + table_html(rep)
                   + table_html(spread)
                   + "<p class=\"note\">The selected settings refitted on each random split, "
                     "with a fresh threshold from that split's CV negatives. Settings were "
                     "not reselected per seed, so this measures split-to-split variation, "
                     "not selection variation. Seed 42 is the split reported above.</p>")

    add("6. Final evaluation — held-out test set",
        "<h3>Train / validation / test</h3>", table_html(report), repeats,
        "<h3>Acceptance by positive source</h3>", table_html(acceptance),
        "<h3>Test recall by source folder</h3>", table_html(by_folder),
        curves, dist, "<h3>Rejection by negative type</h3>", table_html(rej), rej_fig,
        pca,
        f"<h3>False acceptances ({int(cm[0, 1])} total)</h3>", fa_grid,
        f"<h3>False rejections ({int(cm[1, 0])} total)</h3>", fr_grid,
        "<h3>Confident and correct</h3>", ok_grid,
        note=f"The model runs at a threshold set on the CV negatives for "
             f"{100 * CONFIG['TARGET_FAR']:g}% false acceptance; the test false-acceptance "
             "rate checks whether that target holds on negatives it never saw. "
             "Consistency across train, validation and test matters more than any "
             "single peak (Roopa, 2 Sep).")


# ---------------------------------------------------------------------------

CSS = """
body{font-family:Segoe UI,system-ui,sans-serif;max-width:1180px;margin:0 auto;
     padding:28px 24px 80px;color:#1d2330;background:#fbfbfa;line-height:1.5}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:44px 0 10px;
   padding-top:18px;border-top:2px solid #e3e5ea} h3{font-size:14px;margin:22px 0 8px;color:#39414f}
.meta{color:#5c6473;font-size:13px}
.note{background:#f0f3f8;border-left:3px solid #6b8cc7;padding:9px 13px;font-size:13px;
      color:#2d3645;margin:8px 0 14px}
table.tbl{border-collapse:collapse;font-size:12.5px;margin:6px 0 14px;display:block;
          overflow-x:auto;max-width:100%}
table.tbl th{background:#e9ecf2;text-align:left;padding:5px 10px;white-space:nowrap}
table.tbl td{padding:4px 10px;border-bottom:1px solid #e6e8ec;white-space:nowrap;
             font-variant-numeric:tabular-nums}
figure{margin:12px 0 20px} figure img{max-width:100%;border:1px solid #e3e5ea;background:#fff}
figcaption{font-size:12.5px;color:#5c6473;margin-top:5px}
nav{font-size:13px;margin:14px 0 0} nav a{margin-right:14px;color:#3a5ea8;text-decoration:none}
"""


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    # Figures are regenerated every run; stale ones from a previous run
    # would otherwise sit beside the new ones under different numbers.
    for f in os.listdir(REPORT_DIR):
        if f.endswith(".png"):
            os.remove(os.path.join(REPORT_DIR, f))
    t0 = time.time()

    for name, fn in [("dedup", section_dedup), ("audit", section_audit),
                     ("negatives", section_negatives),
                     ("manifest", section_manifest), ("features", section_features),
                     ("cv", section_cv), ("eval", section_eval)]:
        before = len(sections)
        try:
            fn()
            print(f"  {name:10s} {'rendered' if len(sections) > before else 'not ready — skipped'}")
        except Exception as exc:
            print(f"  {name:10s} FAILED: {type(exc).__name__}: {exc}")
            add(f"{name} — failed to render",
                f"<pre>{html.escape(type(exc).__name__ + ': ' + str(exc))}</pre>")

    nav = "".join(f'<a href="#s{i}">{html.escape(t.split(" — ")[0])}</a>'
                  for i, (t, _) in enumerate(sections))
    body = "".join(f'<h2 id="s{i}">{html.escape(t)}</h2>{b}'
                   for i, (t, b) in enumerate(sections))

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Oral Gatekeeper V2 Report — {CONFIG['VARIANT']}</title><style>{CSS}</style></head><body>
<h1>Oral-cavity gatekeeper — V2 results · model: {CONFIG['VARIANT']}</h1>
<div class="meta">{html.escape(VARIANTS[CONFIG['VARIANT']])} · Generated {time.strftime('%d %b %Y %H:%M')} ·
backbone {CONFIG['BACKBONE']} · images: shorter side {CONFIG['RESIZE_SHORT']}px, centre crop {CONFIG['IMG_SIZE']}px ·
false acceptance held at {100 * CONFIG['TARGET_FAR']:g}% · {CONFIG['N_FOLDS']}-fold grouped CV</div>
<nav>{nav}</nav>{body}</body></html>"""

    out = os.path.join(REPORT_DIR, "report.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"\nwrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB, "
          f"{_fig_count[0]} figures, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
