"""
Score the shipped v3 model on the LOL-simulated dim oral test photos
(made by lol_sim.py make) against the same photos at normal light.

The simulated files are already the 224x224 model input, so they are scored
as-is (no second resize); the clean versions are the cached model inputs.
Decisions use the app rule: quality check, then accept / retake / reject.

    python score_lol_sim.py
Output: V4/lowlight/lol_sim_oral/scores_test.csv and a printed summary.
"""

import os
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import quality                                    # noqa: E402
from predictor import OralGatekeeper               # noqa: E402

SIM = "E:/IISC/V4/lowlight/lol_sim_oral"
SETS = {"clean": None, "dark": "oral_test_dark", "autoexposed": "oral_test_autoexposed"}


def decide(g, im):
    ok, issues, _ = quality.check(im, g.limits)
    score = float(g.svm.decision_function(g.scaler.transform(g.embed(im))[:, g.top])[0])
    if score > g.accept_t:
        model = "accept"
    elif score > g.reject_t:
        model = "uncertain"
    else:
        model = "reject"
    app = "retake_quality" if not ok else {"accept": "accept", "uncertain": "retake_uncertain",
                                          "reject": "reject"}[model]
    return score, model, app, "+".join(issues)


def main():
    g = OralGatekeeper()
    idx = pd.read_csv(os.path.join(SIM, "index_test.csv"))
    rows = []
    for r in idx.itertuples():
        for name, folder in SETS.items():
            path = r.model_input if folder is None else os.path.join(SIM, folder, r.file)
            score, model, app, issues = decide(g, Image.open(path).convert("RGB"))
            rows.append({"file": r.file, "source": r.source, "lol_profile": r.lol_profile,
                         "set": name, "score": score, "model": model, "app": app,
                         "quality_issues": issues})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SIM, "scores_test.csv"), index=False)

    n = len(idx)
    print(f"{n} oral test photos\n")
    print(f"{'set':12s} {'model accepts':>14s} {'old rule (>0)':>14s} {'median score':>13s}"
          f" | app: {'accept':>7s} {'retake-q':>9s} {'retake-u':>9s} {'reject':>7s}")
    for name in SETS:
        d = df[df.set == name]
        a = d.app.value_counts(normalize=True)
        print(f"{name:12s} {(d.model == 'accept').mean():14.1%} {(d.score > 0).mean():14.1%}"
              f" {d.score.median():13.1f} | {a.get('accept', 0):12.1%} {a.get('retake_quality', 0):9.1%}"
              f" {a.get('retake_uncertain', 0):9.1%} {a.get('reject', 0):7.1%}")
    for name in ["dark", "autoexposed"]:
        d = df[(df.set == name) & (df.app == "retake_quality")]
        print(f"\n{name} quality issues:", d.quality_issues.str.split("+").explode().value_counts().to_dict())
        bad = df[(df.set == name) & (df.model == "reject")]
        print(f"{name} rejected by model ({len(bad)}):", bad.file.tolist()[:15])


if __name__ == "__main__":
    main()
