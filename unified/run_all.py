"""
Unified run: every system and every test condition the team has worked on,
on the same images, under the same app decision rule, in one command.

    cd Oral_C_Detector
    python -m unified.run_all              # full run (about 1.5-2 h on CPU; cached, resumes)
    python -m unified.run_all --quick 150  # 150 per class per set: a quick end-to-end check
    python -m unified.run_all --report     # rebuild results and report from the caches only

Stages
  1. features   make every model input (condition, then the app's JPEG q90),
                measure quality, extract DINOv2 / ConvNeXt features. Cached.
  2. models     load the shipped v3; fit ConvNeXt + LR; set every threshold
                from CV non-oral images; choose the "too dark" limit on
                development data. Nothing is fitted or tuned on the test set.
  3. evaluate   decisions for each system x condition; group-bootstrap CIs.
  4. usability  optional: compare with Sankirthan's 384 notebook's human labels.
  5. report     results/*.csv and unified_report.html in config.OUT.
"""

import argparse
import json
import os
import time

import numpy as np

from . import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", type=int, default=0, help="images per class per set (0 = all)")
    ap.add_argument("--report", action="store_true", help="skip feature extraction")
    a = ap.parse_args()
    if a.quick:
        C.OUT = os.path.join(C.OUT, f"quick{a.quick}")

    from . import features as F
    from . import images as I
    try:
        sys_path_common = os.path.join(C.REPO, "analysis")
        import sys
        sys.path.insert(0, sys_path_common)
        from common import no_power_throttling
        no_power_throttling()
    except Exception:
        pass

    t0 = time.time()
    sets = F.image_sets(a.quick)
    print("image sets:", {k: len(v) for k, v in sets.items()}, "->", C.OUT, flush=True)
    diff = F.verify_clean(sets)
    print(f"clean path vs cached pipeline inputs: max pixel difference {diff}", flush=True)

    tpath = C.out("cache", "templates.npz")
    if os.path.exists(tpath):
        templates = dict(np.load(tpath))
    else:
        print("building normalization templates from training oral photos ...", flush=True)
        tr = sets["train_oral"]
        templates = I.build_templates(I.apply_condition(I.crop224(p), "clean", p)[0] for p in tr.path)
        np.savez(tpath, **templates)

    from . import systems as S
    limits = S.app_config()["quality"]
    if not a.report:
        jobs = F.plan(sets)
        for i, (s, c, spec) in enumerate(jobs, 1):
            if F.done(s, c, spec):
                continue
            print(f"[{i}/{len(jobs)}] {s} / {c} / {spec}", flush=True)
            F.run_job(s, sets[s], c, spec, templates, limits)
        print(f"features done ({(time.time() - t0) / 60:.0f} min)", flush=True)

    print("models ...", flush=True)
    models = S.Models(sets)
    print("  thresholds:", {k: tuple(round(x, 3) for x in v) for k, v in models.thr.items()}, flush=True)
    print(f"  'too dark' limit: shipped {models.limits['min_brightness']:.3f} -> chosen {models.dark_limit:.3f}", flush=True)

    from . import evaluate as E
    res, tiers, per_image = E.run(models, sets)
    for frame, name in [(res, "outcomes.csv"), (tiers, "nonoral_by_type.csv"),
                        (per_image, "per_image_test.csv"), (models.dark_curve, "dark_limit_curve.csv")]:
        try:
            frame.to_csv(C.out("results", name), index=False)
        except PermissionError:      # open in Excel: keep going, the report does not need it
            print(f"  could not write results/{name} (is it open?); skipped", flush=True)
    with open(C.out("results", "thresholds.json"), "w") as fh:
        json.dump({"thresholds": models.thr, "dark_limit": models.dark_limit, "checks": models.notes,
                   "clean_path_max_pixel_diff": diff}, fh, indent=1)

    from . import usability as U
    usab = U.run(sets, models)

    from . import report as R
    meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "verify_diff": diff, "verify_n": 64,
            "mode": f"Quick check: {a.quick} images per class per set" if a.quick else "Full test set"}
    path = R.build(res, tiers, models, meta, usab)

    show = res[(res.set == "test") & res.condition.isin(["clean", "jpeg_q60_resave", "lol_auto", "dark_0.5"])]
    pv = show.pivot_table(index=["system"], columns=["condition", "label"], values="accept")
    print((100 * pv).round(1).to_string())
    print(f"\nreport: {path}\ntotal {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
