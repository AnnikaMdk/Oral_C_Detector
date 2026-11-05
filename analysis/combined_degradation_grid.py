"""Evaluate a blur × darkness degradation grid through the full app rule.

Examples:
    python analysis/combined_degradation_grid.py
    python analysis/combined_degradation_grid.py --max-images 10
    python analysis/combined_degradation_grid.py --blur-levels 0,1,2,3 --dark-levels 1.0,0.75,0.5,0.25 --output-dir results/combined_grid

The script stresses the shipped app with a grid of blur radii and darkness levels,
then reports oral and non-oral acceptance rates for each cell. The output includes
both a CSV summary and a Matplotlib heat-map image for review.

The full app rule is the same as the production gatekeeper:
    if quality fails -> RETAKE
    elif score > accept_threshold -> ORAL
    elif score > reject_threshold -> RETAKE
    else -> NOT ORAL
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parents[1]
APP_DIR = REPO / "app"
for p in (str(REPO), str(APP_DIR)):
    if p not in os.sys.path:
        os.sys.path.insert(0, p)

from predictor import OralGatekeeper


def _default_images_root() -> Path:
    root = os.environ.get("ORAL_GENERATED")
    if root:
        return Path(root)
    return Path(r"E:\IISC\Generated-images")


def _default_labels() -> Path:
    return _default_images_root() / "labels.csv"


def parse_levels(value: str):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def apply_condition(im: Image.Image, blur_radius: float, dark_factor: float) -> Image.Image:
    out = im.convert("RGB")
    if blur_radius > 0:
        out = out.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    if dark_factor < 1.0:
        out = ImageEnhance.Brightness(out).enhance(float(dark_factor))
    return out


def load_label_rows(images_root: Path, labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    labels["file"] = labels["file"].astype(str)
    labels["image_path"] = labels["file"].map(lambda name: str(images_root / name))
    missing = labels.loc[~labels["image_path"].map(os.path.exists)]
    if not missing.empty:
        raise FileNotFoundError(
            "Missing image files for: " + ", ".join(sorted(missing["file"].tolist()[:10]))
        )
    return labels


def build_summary(rows: pd.DataFrame, gatekeeper: OralGatekeeper) -> pd.DataFrame:
    recs = []
    for blur in sorted(rows["blur"].unique()):
        for dark in sorted(rows["darkness"].unique()):
            subset = rows[(rows["blur"] == blur) & (rows["darkness"] == dark)].copy()
            if subset.empty:
                continue
            oral = subset[subset["label"] == "oral"]
            non_oral = subset[subset["label"] != "oral"]

            def rate(df: pd.DataFrame) -> float:
                if df.empty:
                    return np.nan
                return float((df["decision"] == "oral").mean())

            recs.append(
                {
                    "blur": float(blur),
                    "darkness": float(dark),
                    "oral_count": int(len(oral)),
                    "non_oral_count": int(len(non_oral)),
                    "oral_accept_rate": rate(oral),
                    "non_oral_accept_rate": rate(non_oral),
                    "oral_retake_rate": float((oral["decision"] == "retake").mean()) if not oral.empty else np.nan,
                    "non_oral_retake_rate": float((non_oral["decision"] == "retake").mean()) if not non_oral.empty else np.nan,
                }
            )
    df = pd.DataFrame(recs)
    return df.sort_values(["darkness", "blur"]).reset_index(drop=True)


def evaluate_grid(args) -> pd.DataFrame:
    images_root = Path(args.images_root).resolve()
    labels_path = Path(args.labels_csv).resolve()
    df = load_label_rows(images_root, labels_path)
    if args.max_images is not None:
        df = df.head(args.max_images)

    blur_levels = parse_levels(args.blur_levels)
    dark_levels = parse_levels(args.dark_levels)
    gatekeeper = OralGatekeeper(args.model_config)

    rows = []
    for _, row in df.iterrows():
        with Image.open(row["image_path"]) as im:
            base = im.convert("RGB")
        for blur in blur_levels:
            for dark in dark_levels:
                degraded = apply_condition(base.copy(), blur, dark)
                pred = gatekeeper.predict(degraded)
                rows.append(
                    {
                        "file": row["file"],
                        "label": row["label"],
                        "blur": float(blur),
                        "darkness": float(dark),
                        "decision": pred["decision"],
                        "score": float(pred["score"]),
                        "quality_issues": ";".join(pred.get("quality_issues", [])),
                    }
                )

    results = pd.DataFrame(rows)
    summary = build_summary(results, gatekeeper)
    return summary, results


def save_heatmap(summary: pd.DataFrame, output_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("matplotlib is required for heat-map output") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    blur_vals = sorted(summary["blur"].unique())
    dark_vals = sorted(summary["darkness"].unique(), reverse=True)

    oral_grid = summary.pivot(index="darkness", columns="blur", values="oral_accept_rate").reindex(index=dark_vals, columns=blur_vals)
    nonoral_grid = summary.pivot(index="darkness", columns="blur", values="non_oral_accept_rate").reindex(index=dark_vals, columns=blur_vals)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, grid, title in [
        (axes[0], oral_grid, "Oral accepted % by blur × darkness"),
        (axes[1], nonoral_grid, "Non-oral accepted % by blur × darkness"),
    ]:
        im = ax.imshow(grid.to_numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xticks(range(len(blur_vals)))
        ax.set_xticklabels([f"{x:g}" for x in blur_vals])
        ax.set_yticks(range(len(dark_vals)))
        ax.set_yticklabels([f"{x:g}" for x in dark_vals])
        ax.set_xlabel("blur radius")
        ax.set_ylabel("darkness factor")
        for i in range(len(dark_vals)):
            for j in range(len(blur_vals)):
                ax.text(j, i, f"{grid.to_numpy()[i, j]:.0%}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, ax=ax, label="acceptance rate")

    fig.savefig(output_dir / "combined_degradation_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Run a blur × darkness heat-map for the full oral gatekeeper app rule.")
    ap.add_argument("--images-root", default=str(_default_images_root()), help="Root containing the image files named in the labels CSV.")
    ap.add_argument("--labels-csv", default=str(_default_labels()), help="CSV with columns: file,label.")
    ap.add_argument("--blur-levels", default="0,1,2,3", help="Comma-separated blur radii to test.")
    ap.add_argument("--dark-levels", default="1.0,0.75,0.5,0.25,0.15", help="Comma-separated darkness factors to test.")
    ap.add_argument("--max-images", type=int, default=None, help="Optional cap for debugging/quick runs.")
    ap.add_argument("--model-config", default=str(REPO / "model" / "app_config.json"), help="Path to the app bundle config JSON.")
    ap.add_argument("--output-dir", default=str(REPO / "results" / "combined_degradation_grid"), help="Where to save the CSV and heat-map outputs.")
    args = ap.parse_args()

    summary, _ = evaluate_grid(args)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "combined_degradation_grid.csv"
    summary.to_csv(summary_path, index=False)
    save_heatmap(summary, out_dir)
    print(f"Saved summary to {summary_path}")
    print(f"Saved heat-map to {out_dir / 'combined_degradation_heatmap.png'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
