"""
Summary charts for the presentation script - the figures the HTML report
does not already contain. Reads saved result files only; trains nothing.

    python presentation_figures.py

Output: v2_work/presentation/*.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from run_pipeline import work

OUT = work("presentation")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, ORANGE, GREEN, RED, GREY = "#3A6EA5", "#E08E3C", "#4E9A5B", "#C0504D", "#7F7F7F"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- pipeline
def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=color, ec="none", alpha=0.92))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                color="white", fontsize=10.5, weight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                color="white", fontsize=8.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))

    # data row
    box(0.1, 3.5, 2.3, 1.3, "Oral photos", "SMART-OM, muhammadatef,\nzaidpy, Mendeley", GREEN)
    box(2.9, 3.5, 2.3, 1.3, "De-duplicate", "256-bit dHash,\nHamming ≤ 10", GREEN)
    box(5.7, 3.5, 2.3, 1.3, "Split", "by patient / duplicate\ncluster / face", GREEN)
    box(0.1, 1.7, 2.3, 1.3, "Non-oral photos", "CelebA-HQ face crops +\nPAD-UFES skin lesions", RED)
    box(2.9, 1.7, 2.3, 1.3, "Face crops", "MediaPipe landmarks,\nclosed/parted mouth only", RED)
    arrow(2.4, 4.15, 2.9, 4.15)
    arrow(5.2, 4.15, 5.7, 4.15)
    arrow(2.4, 2.35, 2.9, 2.35)
    arrow(5.2, 2.6, 5.9, 3.5)

    # model row
    box(8.5, 3.5, 2.1, 1.3, "Preprocess", "shorter side 256,\ncentre crop 224", BLUE)
    box(10.9, 3.5, 2.0, 1.3, "DINOv2-small", "frozen, 384 features\nper image", BLUE)
    box(10.9, 1.7, 2.0, 1.3, "Standardise +\nMI selection", "top 256 of 384", BLUE)
    box(8.5, 1.7, 2.1, 1.3, "One-Class SVM", "RBF, nu = 0.4,\ngamma = 0.01", BLUE)
    box(5.7, 1.7, 2.3, 1.3, "Threshold", "2% of CV negatives\naccepted", ORANGE)
    box(5.7, 0.1, 2.3, 1.2, "Accept / Reject", "is this an oral\ncavity photo?", ORANGE)
    arrow(8.0, 4.15, 8.5, 4.15)
    arrow(10.6, 4.15, 10.9, 4.15)
    arrow(11.9, 3.5, 11.9, 3.0)
    arrow(10.9, 2.35, 10.6, 2.35)
    arrow(8.5, 2.35, 8.0, 2.35)
    arrow(6.85, 1.7, 6.85, 1.3)

    ax.text(0.1, 5.05, "Data", color=GREEN, weight="bold", fontsize=11)
    ax.text(8.5, 5.05, "Model", color=BLUE, weight="bold", fontsize=11)
    save(fig, "pipeline_diagram.png")


# ------------------------------------------------------------- progression
def progression():
    runs = ["Run 2\nclean split", "Run 3\n+web photos\nin training",
            "Run 4\nno stretching,\n2% rule", "Run 5\n+skin lesion\nnegatives",
            "Final\nDINOv2-small"]
    recall = [0.759, 0.725, 0.853, 0.748, 0.977]
    far = [0.57, 2.17, 1.53, 1.39, 2.05]

    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(runs))
    bars = ax.bar(x, recall, color=[GREY, GREY, GREY, GREY, BLUE], width=0.6)
    for xi, r, f in zip(x, recall, far):
        ax.text(xi, r + 0.015, f"recall {r:.3f}\nFA {f:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(runs, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("test recall (genuine oral photos accepted)")
    ax.set_title("How the main model changed across runs")
    ax.text(0, -0.36, "Test sets differ between runs (each run also fixed something), so read this "
                      "as the story of the project, not a like-for-like comparison.",
            transform=ax.transAxes, fontsize=8.5, color=GREY)
    save(fig, "results_progression.png")


# ------------------------------------------------------------- leaderboard
def leaderboard():
    lb = pd.read_csv(work("experiments", "leaderboard.csv"))
    backbones = ["dinov2_small", "effb0", "convnext_tiny"]
    names = {"dinov2_small": "DINOv2-small", "effb0": "EfficientNet-B0",
             "convnext_tiny": "ConvNeXt-Tiny"}
    conds = [("ocsvm_mi", False, "OCSVM + MI", BLUE),
             ("ocsvm_mi", True, "OCSVM + MI + augmentation", "#8FB3D9"),
             ("knn", False, "kNN", GREEN),
             ("knn", True, "kNN + augmentation", "#A9D3AE")]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    width = 0.2
    for i, (det, aug, label, color) in enumerate(conds):
        vals = []
        for bb in backbones:
            row = lb[(lb["backbone"] == bb) & (lb["detector"] == det) & (lb["augmented"] == aug)]
            vals.append(float(row["recall_at_far"].iloc[0]) if len(row) else np.nan)
        pos = np.arange(len(backbones)) + (i - 1.5) * width
        ax.bar(pos, vals, width, label=label, color=color)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(backbones)))
    ax.set_xticklabels([names[b] for b in backbones])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("CV recall at 2% false acceptance")
    ax.set_title("Backbone × detector comparison (grouped 5-fold CV, training data only)")
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")
    save(fig, "backbone_comparison.png")


# ------------------------------------------------------------- robustness
def robustness():
    d = pd.read_csv(work("experiments", "robustness", "degradation.csv"))
    labels = {"original": "original", "jpeg_q30": "JPEG q30", "half_res": "half resolution",
              "dark_0.5": "50% darker", "blur_r2": "Gaussian blur"}
    d["label"] = d["condition"].map(labels)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(d["label"], d["recall"], color=BLUE)
    axes[0].set_ylim(0.8, 1.0)
    axes[0].set_title("Recall after degrading every test image")
    for i, v in enumerate(d["recall"]):
        axes[0].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].bar(d["label"], 100 * d["false_acceptance"], color=RED)
    axes[1].axhline(2, color=GREY, ls="--", lw=1)
    axes[1].text(4.4, 2.05, "2% target", fontsize=8, color=GREY, ha="right")
    axes[1].set_ylim(0, 2.6)
    axes[1].set_title("False acceptance (%)")
    for i, v in enumerate(100 * d["false_acceptance"]):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8.5, rotation=15)
    fig.tight_layout()
    save(fig, "robustness_degradation.png")


# ------------------------------------------------------------- repeats
def repeats():
    r = pd.read_csv(work("repeat_splits.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, scale, color, title in [
            (axes[0], "recall", 1, BLUE, "Test recall"),
            (axes[1], "false_acceptance", 100, RED, "False acceptance (%)")]:
        vals = r[col] * scale
        ax.scatter(r["seed"].astype(str), vals, s=60, color=color, zorder=3)
        ax.axhline(vals.mean(), color=GREY, ls="--", lw=1)
        ax.set_title(f"{title}: mean {vals.mean():.3f}{'' if scale == 1 else ''}, "
                     f"sd {vals.std():.3f}")
        ax.set_xlabel("random seed (42 = reported split)")
    axes[0].set_ylim(0.95, 1.0)
    axes[1].set_ylim(0, 2.6)
    axes[1].axhline(2, color=GREY, ls=":", lw=1)
    fig.tight_layout()
    save(fig, "repeated_splits.png")


if __name__ == "__main__":
    pipeline_diagram()
    progression()
    leaderboard()
    robustness()
    repeats()
