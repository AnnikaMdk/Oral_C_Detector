"""CLI entry point for the Gatekeeper pipeline.

Usage:
  python -m gatekeeper run                    # run entire pipeline (cached & resumable)
  python -m gatekeeper run --head mahalanobis # trial run: own config, app untouched
  python -m gatekeeper run --head mahalanobis --ship   # make it the shipped head
  python -m gatekeeper run --stage calibrate  # run one stage only
  python -m gatekeeper report                 # team comparison report (unified evaluation)
  python -m gatekeeper export                 # export ONNX model for Android
  python -m gatekeeper check                  # environment and dataset integrity check
"""

import argparse
import os
import sys

from . import config as C
from .heads import REGISTRY

if C.REPO not in sys.path:          # for pipeline/, unified/ and analysis/ imports
    sys.path.insert(0, C.REPO)


def cmd_check(args):
    print("=" * 70)
    print("GATEKEEPER: Environment and Data Integrity Check")
    print("=" * 70)
    import torch
    import torchvision
    import sklearn
    import joblib
    import pandas as pd
    from PIL import Image

    print(f"Python {sys.version.split()[0]}")
    try:
        from .stages.data import init_mediapipe
        init_mediapipe()
        print("  mediapipe: usable")
    except Exception as exc:
        print(f"  mediapipe: MISSING ({type(exc).__name__})")
        print("  Stages audit and crops need MediaPipe; the rest do not.")
        print("    pip install --upgrade mediapipe")

    print(f"  torch {torch.__version__}")
    print(f"  torchvision {torchvision.__version__}")
    skl_ver = sklearn.__version__
    if skl_ver == "1.7.1":
        print(f"  sklearn {skl_ver} (OK - matches shipped bundles)")
    else:
        print(f"  sklearn {skl_ver} (WARNING: expected exactly 1.7.1 for joblib pickle compatibility)")
    print(f"  pandas {pd.__version__}")
    print(f"  PIL {Image.__version__}")
    print(f"  joblib {joblib.__version__}")

    from .stages.data import collect, load_smartom

    print("\ndata:")
    counts = {
        "muhammadatef (train pos)": collect(C.MUHAMMADATEF_DIR),
        "zaidpy (TEST pos)": collect(C.ZAIDPY_DIR),
        "mendeley (train pos)": collect(C.MENDELEY_DIR),
        "smartom (train pos)": load_smartom(),
        "faces (negatives)": collect(C.FACE_DIR),
        "skin (negatives)": collect(C.SKIN_DIR),
    }
    for name, paths in counts.items():
        print(f"  {name:26s} {len(paths):6d}")

    def fingerprint(paths):
        return sum(1 for p in paths if not p.lower().endswith(".jfif"))

    print()
    expected = {"muhammadatef (train pos)": 1235, "zaidpy (TEST pos)": 1700}
    for name, want in expected.items():
        got = fingerprint(counts[name])
        extra = len(counts[name]) - got
        if got == want:
            tail = f", plus {extra} .jfif" if extra else ""
            print(f"  identity OK: {name} = {got}{tail}")
        else:
            print(f"  WARNING {name}: fingerprint {got}, expected {want}.")
            print("    The two local folder names are swapped relative to")
            print("    their contents. Verify which is which - getting this")
            print("    wrong silently inverts train and test.")

    manifest_p = C.work_path("manifest.csv")
    print("\ncached stages:")
    for stage, path in [
        ("dedup", "positives.csv"), ("crops", "negatives.csv"),
        ("manifest", "manifest.csv"), ("features", "features.npy"),
        ("cv", "cv_results.csv"), ("eval", "train_val_test.csv"),
    ]:
        print(f"  {stage:9s} {'done' if os.path.exists(C.work_path(path)) else '-'}")
    print(f"  unified feature cache: {'done' if os.path.exists(C.CACHE_DIR) else '-'}")
    print(f"  shipped bundle:        {'done' if os.path.exists(os.path.join(C.MODEL_DIR, 'oral_gatekeeper_v3.joblib')) else '-'}")


DATA_STAGES = ["dedup", "crops", "skin", "manifest", "encode"]


def run_data_stages(force):
    """dedup -> crops -> skin -> manifest -> encode, using pipeline/run_pipeline.py itself.

    A missing output is built. An existing split is NEVER rebuilt on its own, even
    if the pipeline's settings changed since: a new split changes which photos are
    test photos and invalidates every cached feature, threshold and result. Pass
    --force data (or a stage name) to rebuild on purpose.
    """
    sys.path.insert(0, os.path.join(C.REPO, "pipeline"))
    import pandas as pd
    import run_pipeline as rp

    sigs = rp.load_signatures()
    upstream_ran = False
    for stage in DATA_STAGES:
        cached = os.path.exists(rp.work(rp.CACHE[stage]))
        if stage == "encode" and cached:
            cached = "encoded" in pd.read_csv(rp.work("manifest.csv")).columns
        forced = stage in force or "data" in force
        if cached and not forced and sigs.get(stage) != rp.stage_signature(stage):
            print(f"  [kept] {stage} - cached output predates the current settings; "
                  "pass --force data to rebuild the split")
        if cached and not forced and not upstream_ran:
            print(f"  [skip] {stage} - cached")
            continue
        rp.RUNNERS[stage]()
        upstream_ran = True
        sigs[stage] = rp.stage_signature(stage)
        rp.save_signatures(sigs)
    return upstream_ran


def run_feature_jobs():
    """Every (image set, condition) the later stages read: make the model input under
    that condition, measure quality, extract features. Missing caches only."""
    import numpy as np
    from unified import features as F
    from unified import images as I
    from unified import systems as S

    sets = F.image_sets()
    diff = F.verify_clean(sets)
    print(f"  clean inputs vs cached pipeline inputs: max pixel difference {diff} (must be 0)")
    if diff:
        sys.exit("  The image path no longer reproduces the pipeline inputs; fix that first.")

    tpath = os.path.join(C.CACHE_DIR, "templates.npz")
    if os.path.exists(tpath):
        templates = dict(np.load(tpath))
    else:
        tr = sets["train_oral"]
        templates = I.build_templates(I.apply_condition(I.crop224(p), "clean", p)[0] for p in tr.path)
        np.savez(tpath, **templates)

    limits = S.app_config()["quality"]
    jobs = F.plan(sets)
    todo = [(s, c, spec) for s, c, spec in jobs if not F.done(s, c, spec)]
    print(f"  {len(jobs) - len(todo)} of {len(jobs)} feature jobs cached")
    for i, (s, c, spec) in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {s} / {c}")
        F.run_job(s, sets[s], c, spec, templates, limits)


def cmd_run(args):
    stages = ["data", "features", "select", "fit", "calibrate", "evaluate", "export"]
    stage_to_run = [args.stage] if args.stage else stages

    head_name = (args.head or C.DEFAULT_HEAD).lower().strip()
    if head_name not in REGISTRY:
        print(f"Error: head '{head_name}' not in registry: {list(REGISTRY.keys())}")
        sys.exit(1)
    # Only the shipped head, or an explicit --ship, may touch app_config.json and the Android assets.
    ships = head_name == C.DEFAULT_HEAD or args.ship
    config_name = "app_config.json" if ships else f"app_config_{head_name}.json"

    print("=" * 70)
    print(f"GATEKEEPER: Unified Pipeline (Head: {head_name.upper()})")
    print("=" * 70)
    if not ships:
        print(f"Trial run: writes model/{config_name}; the app and Android assets are left alone.")
        print(f"Add --ship to make {head_name} the shipped head.")

    # 1. Data stage
    if "data" in stage_to_run:
        print("\n[Stage 1/7] Data: dedup -> crops -> skin -> manifest -> encode")
        if run_data_stages(args.force):
            print("  Data changed: delete the feature cache "
                  f"({C.CACHE_DIR}) so features are rebuilt from the new splits.")

    # 2. Features stage (test conditions are applied here, before extraction)
    if "features" in stage_to_run:
        print("\n[Stage 2/7] Features: every image set x condition, DINOv2 CLS + mean patch (768)")
        run_feature_jobs()

    # 3. Model selection stage (slow: only with --select or --stage select)
    if "select" in stage_to_run and (args.select or args.stage == "select"):
        from .stages.select import run_cross_validation, run_never_seen_test
        print("\n[Stage 3/7] Model selection: grouped CV x seeds, never-seen test")
        run_cross_validation(heads=[head_name])
        run_never_seen_test()

    # 4. Fit stage. The shipped SVM is the original v3 bundle unless --force fit.
    bundle = None
    import joblib
    if any(s in stage_to_run for s in ["fit", "calibrate", "evaluate", "export"]):
        from .stages.fit import fit_head
        if head_name == "svm" and "fit" not in args.force:
            bundle_p = os.path.join(C.MODEL_DIR, "oral_gatekeeper_v3.joblib")
        else:
            bundle_p = os.path.join(C.MODEL_DIR, f"oral_gatekeeper_{head_name}.joblib")
        if os.path.exists(bundle_p) and "fit" not in args.force:
            print(f"\n[Stage 4/7] Fit: using {os.path.basename(bundle_p)}")
            bundle = joblib.load(bundle_p)
        else:
            print(f"\n[Stage 4/7] Fit: fitting the {head_name} head")
            bundle = fit_head(head_name=head_name, save_bundle=True)

    # 5. Calibrate stage
    app_cfg = None
    if "calibrate" in stage_to_run:
        from .stages.calibrate import calibrate
        print(f"\n[Stage 5/7] Calibrate: thresholds and quality limits -> model/{config_name}")
        app_cfg = calibrate(bundle, save_config=True, search_dark=args.search_dark, config_name=config_name)

    # 6. Evaluate stage
    if "evaluate" in stage_to_run:
        from .stages.evaluate import evaluate_test_set
        import json
        if app_cfg is None:
            cfg_p = os.path.join(C.MODEL_DIR, config_name)
            if not os.path.exists(cfg_p):
                sys.exit(f"  {config_name} not found: run the calibrate stage for this head first.")
            with open(cfg_p) as fh:
                app_cfg = json.load(fh)
        print("\n[Stage 6/7] Evaluate: test set, every condition")
        outcomes, tiers, _ = evaluate_test_set(bundle, app_cfg)
        clean_oral = outcomes[(outcomes.condition == "clean") & (outcomes.group == "oral")]["accept"].values[0]
        clean_nonoral = outcomes[(outcomes.condition == "clean") & (outcomes.group == "nonoral")]["accept"].values[0]
        print(f"  Test clean oral accepted: {clean_oral:.1%}")
        print(f"  Test clean non-oral accepted: {clean_nonoral:.2%}")
        print(f"  Results: {C.work_path('gatekeeper', bundle.get('head_type', 'svm'))}")

    # 7. Export stage: shipped head only, always with the parity check
    if "export" in stage_to_run:
        if ships:
            from .stages.export import export_onnx
            print("\n[Stage 7/7] Export: ONNX + oral_config.json for Android, with parity check")
            export_onnx(quantize=True, check_parity=True)
        else:
            print(f"\n[Stage 7/7] Export skipped: {head_name} is not the shipped head (use --ship).")

    print("\nPipeline run complete.")


def cmd_report(args):
    """The team comparison report (v3 SVM, ConvNeXt, both, normalisations) from the cached features."""
    sys.argv = ["unified.run_all", "--report"]
    from unified import run_all
    run_all.main()


def cmd_export(args):
    from .stages.export import export_onnx
    print("Exporting ONNX model and config...")
    export_onnx(quantize=True, check_parity=True)


def main():
    parser = argparse.ArgumentParser(prog="gatekeeper", description="Gatekeeper unified pipeline")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # run command
    p_run = subparsers.add_parser("run", help="Run the pipeline")
    p_run.add_argument("--head", choices=list(REGISTRY.keys()), default=C.DEFAULT_HEAD,
                       help="Classification head (default: svm)")
    p_run.add_argument("--stage", choices=["data", "features", "select", "fit", "calibrate", "evaluate", "export"],
                       help="Run only one stage")
    p_run.add_argument("--force", action="append", default=[],
                       help="Re-run a stage even if cached: data (or one of dedup/crops/skin/manifest/encode), fit")
    p_run.add_argument("--select", action="store_true", help="Include the slow CV selection grid")
    p_run.add_argument("--ship", action="store_true",
                       help="Make this head the shipped one: write app_config.json and export to Android")
    p_run.add_argument("--search-dark", action="store_true",
                       help="Choose the 'too dark' limit on development data and use it in the quality check")

    # report command
    subparsers.add_parser("report", help="Generate HTML report")

    # export command
    subparsers.add_parser("export", help="Export ONNX model for Android")

    # check command
    subparsers.add_parser("check", help="Check environment and datasets")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "report":
        cmd_report(args)
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "check":
        cmd_check(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

