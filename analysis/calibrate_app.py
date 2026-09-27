"""
Calibrate the app's decision rule and measure it end to end.

Decision rule (items 1 and 2 of the improvement list):
  1. quality check fails (too dark / grainy / blurry)  -> RETAKE, with the reason
  2. score above the ACCEPT threshold                  -> ORAL
  3. score between the REJECT and ACCEPT thresholds    -> RETAKE (uncertain)
  4. otherwise                                         -> NOT ORAL

Calibration uses no test data:
  quality limits    percentiles of the TRAINING oral photos (clean)
  thresholds        quantiles of the CV non-oral scores: ACCEPT lets through
                    ACCEPT_FAR of them, REJECT the old 2%

Then every test image, clean and under each of the 18 degradations, goes
through the whole rule. Writes model/app_config.json and
v2_work/failure_report/app_decisions.csv.

    python calibrate_app.py [--accept-far 0.01] [--quality-pct 1]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import HERE, REPORT_DIR, ROBUST, WORK, load_bundle, no_power_throttling, scorer
from degrade import DEGRADATIONS

sys.path.insert(0, os.path.join(HERE, "..", "app"))
from quality import measure  # noqa: E402

CONFIG_OUT = os.path.join(HERE, "..", "model", "app_config.json")


def decide(score, q, t_accept, t_reject, lim):
    bad = (q["brightness"] < lim["min_brightness"]) | (q["noise"] > lim["max_noise"]) | (q["sharpness"] < lim["min_sharpness"])
    out = np.where(score > t_accept, "accept", np.where(score > t_reject, "retake_uncertain", "reject"))
    return np.where(bad, "retake_quality", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-far", type=float, default=0.01)
    ap.add_argument("--bundle", default=None,
                    help="a v3 bundle (v2_work/experiments/v3/bundle_X.joblib); default: the shipped v2 model")
    ap.add_argument("--quality-pct", type=float, default=1.0,
                    help="share (%%) of clean training oral photos each quality check may flag")
    args = ap.parse_args()
    no_power_throttling()
    t0 = time.time()

    import joblib
    b = joblib.load(args.bundle) if args.bundle else load_bundle()
    rep = b.get("features", "cls")
    score = scorer(b)
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    if args.bundle:
        from extract_v3 import v3
        load_feats = lambda name: (np.load(v3(f"{name}_cls.npy")) if rep == "cls" else
                                   np.hstack([np.load(v3(f"{name}_cls.npy")), np.load(v3(f"{name}_patch.npy"))]))
        X = load_feats("manifest")
        deg_feats = lambda name: load_feats(f"deg_{name}")
    else:
        X = np.load(os.path.join(WORK, "features.npy"))
        deg_feats = lambda name: np.load(os.path.join(ROBUST, f"features_dinov2_small_{name}.npy"))
    s_all = score(X)

    cv_neg = s_all[(m["role"] == "cv").values]
    t_reject = float(b["threshold"])                                  # 2% of CV non-oral
    t_accept = float(np.quantile(cv_neg, 1 - args.accept_far))
    print(f"thresholds: accept > {t_accept:+.4f} ({pct(args.accept_far)} CV FAR), "
          f"reject <= {t_reject:+.4f}", flush=True)

    train = m[m["role"] == "train"]
    qt = pd.DataFrame([measure(Image.open(p).convert("RGB")) for p in train["encoded"]])
    p = args.quality_pct
    lim = {"min_brightness": float(np.percentile(qt["brightness"], p)),
           "max_noise": float(np.percentile(qt["noise"], 100 - p)),
           "min_sharpness": float(np.percentile(qt["sharpness"], p))}
    flagged_train = ((qt["brightness"] < lim["min_brightness"]) | (qt["noise"] > lim["max_noise"])
                     | (qt["sharpness"] < lim["min_sharpness"])).mean()
    print(f"quality limits {lim}; flags {pct(flagged_train)} of clean training oral photos "
          f"({time.time() - t0:.0f}s)", flush=True)

    test = m[m["role"] == "test"].reset_index(drop=True)
    y = test["label"].values
    base = [Image.open(p).convert("RGB") for p in test["encoded"]]
    rows = []
    for name in ["original"] + list(DEGRADATIONS):
        if name == "original":
            ims, s = base, s_all[(m["role"] == "test").values]
        else:
            try:
                Xd = deg_feats(name)
            except FileNotFoundError:
                continue
            ims, s = [DEGRADATIONS[name][2](im) for im in base], score(Xd)
        q = pd.DataFrame([measure(im) for im in ims])
        d = decide(s, q, t_accept, t_reject, lim)
        old = s > t_reject
        row = {"condition": name, "group": "baseline" if name == "original" else DEGRADATIONS[name][0]}
        for lab, who in [(1, "oral"), (0, "non-oral")]:
            sel = y == lab
            for k in ["accept", "retake_quality", "retake_uncertain", "reject"]:
                row[f"{who} {k}"] = float((d[sel] == k).mean())
            row[f"{who} accepted (old rule)"] = float(old[sel].mean())
        rows.append(row)
        print(f"  {name:18s} oral accept {pct(row['oral accept'])} retake {pct(row['oral retake_quality'] + row['oral retake_uncertain'])} "
              f"| non-oral accept {pct(row['non-oral accept'], 2)} (old {pct(row['non-oral accepted (old rule)'], 2)})", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(REPORT_DIR, exist_ok=True)
    tag = "" if not args.bundle else "_" + os.path.splitext(os.path.basename(args.bundle))[0]
    df.to_csv(os.path.join(REPORT_DIR, f"app_decisions{tag}.csv"), index=False)

    clean = df.iloc[0]
    config = {
        "bundle": os.path.basename(args.bundle) if args.bundle else "oral_gatekeeper_v2.joblib",
        "features": rep,
        "accept_threshold": t_accept, "reject_threshold": t_reject,
        "accept_far_cv": args.accept_far, "reject_far_cv": float(b.get("target_far", 0.02)),
        "quality": lim, "quality_percentile": p,
        "calibrated_on": "thresholds: CV non-oral scores; quality: clean training oral photos",
        "test_clean": {k: clean[k] for k in df.columns if k not in ("condition", "group")},
    }
    out_path = CONFIG_OUT if not args.bundle else os.path.join(REPORT_DIR, f"app_config{tag}.json")
    with open(out_path, "w") as fh:
        json.dump(config, fh, indent=1)
    print(f"wrote {out_path} and app_decisions{tag}.csv in {time.time() - t0:.0f}s", flush=True)


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


if __name__ == "__main__":
    main()
