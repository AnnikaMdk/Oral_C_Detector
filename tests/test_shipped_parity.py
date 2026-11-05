"""Verification tests for shipped numbers and swappable heads."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import joblib

from gatekeeper import config as C
from gatekeeper.heads import get_head, REGISTRY
from gatekeeper.stages.fit import fit_head
from gatekeeper.stages.calibrate import score_bundle, calibrate
from gatekeeper.stages.features import load_features, load_quality, get_image_sets
from gatekeeper.decision import compute_thresholds, decide, DecisionDetail


class TestShippedParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle_path = os.path.join(C.MODEL_DIR, "oral_gatekeeper_v3.joblib")
        cls.bundle_svm = joblib.load(cls.bundle_path)
        cls.sets = get_image_sets()
        cls.is_oral = (cls.sets["test"]["label"].values == 1)
        cls.is_nonoral = (cls.sets["test"]["label"].values == 0)
        with open(os.path.join(C.MODEL_DIR, "app_config.json")) as fh:
            cls.cfg = json.load(fh)
        cls.lim = cls.cfg["quality"]

    def test_shipped_thresholds(self):
        """Validates that calibration of shipped v3 model matches app_config.json thresholds."""
        X_cv = load_features("cv_nonoral", "clean", "none", "dino")
        s_cv = score_bundle(self.bundle_svm, X_cv)
        acc_t, rej_t = compute_thresholds(s_cv, 0.01, 0.02)

        self.assertAlmostEqual(acc_t, -160.6135, places=3)
        self.assertAlmostEqual(rej_t, -204.0016, places=3)

    def test_shipped_test_clean(self):
        """Validates that test clean oral acceptance is 95.6% and non-oral is 0.95% (26 images)."""
        s_te = score_bundle(self.bundle_svm, load_features("test", "clean", "none", "dino"))
        q_te = load_quality("test", "clean", "none")
        ok = ((q_te["brightness"] >= self.lim["min_brightness"]) &
              (q_te["noise"] <= self.lim["max_noise"]) &
              (q_te["sharpness"] >= self.lim["min_sharpness"])).values

        d = decide(s_te, ok, self.cfg["accept_threshold"], self.cfg["reject_threshold"])
        acc_oral = (d[self.is_oral] == "oral").mean()
        acc_nonoral = (d[self.is_nonoral] == "oral").mean()
        nonoral_count = int(round(acc_nonoral * self.is_nonoral.sum()))

        self.assertAlmostEqual(acc_oral, 0.95578, places=4)
        self.assertAlmostEqual(acc_nonoral, 0.00952, places=4)
        self.assertEqual(nonoral_count, 26)

    def test_shipped_lol_auto(self):
        """Validates that LOL auto-exposed oral acceptance is ~69.7%."""
        s = score_bundle(self.bundle_svm, load_features("test", "lol_auto", "none", "dino"))
        q = load_quality("test", "lol_auto", "none")
        ok = ((q["brightness"] >= self.lim["min_brightness"]) &
              (q["noise"] <= self.lim["max_noise"]) &
              (q["sharpness"] >= self.lim["min_sharpness"])).values

        d = decide(s, ok, self.cfg["accept_threshold"], self.cfg["reject_threshold"])
        acc_oral = (d[self.is_oral] == "oral").mean()
        self.assertAlmostEqual(acc_oral, 0.6975, places=3)

    def test_app_bundle_matches_v3(self):
        """The bundle app_config.json names gives the v3 decision on every test image."""
        app_bundle = joblib.load(os.path.join(C.MODEL_DIR, self.cfg["bundle"]))
        X = load_features("test", "clean", "none", "dino")
        ref, got = score_bundle(self.bundle_svm, X), score_bundle(app_bundle, X)
        a, r = self.cfg["accept_threshold"], self.cfg["reject_threshold"]
        band = lambda s: np.where(s > a, 2, np.where(s > r, 1, 0))
        self.assertLess(float(np.abs(ref - got).max()), 1e-3)
        self.assertTrue(np.array_equal(band(ref), band(got)))

    def test_app_loads_bundle(self):
        """The web app, started from app/, can unpickle every bundle in model/."""
        import subprocess
        app_dir = os.path.join(C.REPO, "app")
        code = ("import predictor, joblib, glob, os\n"
                "for p in glob.glob(os.path.join(predictor.MODEL_DIR, 'oral_gatekeeper_*.joblib')):\n"
                "    joblib.load(p)\n")
        env = dict(os.environ, PYTHONPATH="")
        out = subprocess.run([sys.executable, "-c", code], cwd=app_dir, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])

    def test_mahalanobis_head_numbers(self):
        """Validates Mahalanobis 64 numbers against the proposal measurements."""
        # Using shipped scaler and MI top 64 features to mirror mahal_on_v3.py exactly
        top64 = self.bundle_svm["feature_indices"][:64]
        sc = self.bundle_svm["scaler"]

        Xp = load_features("train_oral", "clean", "none", "dino")
        aug_cls = np.load(C.work_path("experiments", "v3", "aug_cls.npy"))
        aug_patch = np.load(C.work_path("experiments", "v3", "aug_patch.npy"))
        X_aug = np.hstack([aug_cls, aug_patch])

        Z_fit = np.vstack([sc.transform(Xp)[:, top64], sc.transform(X_aug)[:, top64]])
        head = get_head("mahalanobis").fit(Z_fit)

        b_mahal = {
            "scaler": sc,
            "feature_indices": top64,
            "head": head,
            "head_type": "mahalanobis"
        }

        s_cv = score_bundle(b_mahal, load_features("cv_nonoral", "clean", "none", "dino"))
        acc_t, rej_t = compute_thresholds(s_cv, 0.01, 0.02)

        # Test clean: Real mouths accepted ~89.3%, Non-oral accepted ~0.77% (21)
        s_te = score_bundle(b_mahal, load_features("test", "clean", "none", "dino"))
        q_te = load_quality("test", "clean", "none")
        ok = ((q_te["brightness"] >= self.lim["min_brightness"]) &
              (q_te["noise"] <= self.lim["max_noise"]) &
              (q_te["sharpness"] >= self.lim["min_sharpness"])).values
        d = decide(s_te, ok, acc_t, rej_t)

        acc_oral = (d[self.is_oral] == "oral").mean()
        acc_nonoral = (d[self.is_nonoral] == "oral").mean()
        nonoral_count = int(round(acc_nonoral * self.is_nonoral.sum()))

        self.assertAlmostEqual(acc_oral, 0.893, places=2)
        self.assertAlmostEqual(acc_nonoral, 0.0077, places=3)
        self.assertEqual(nonoral_count, 21)


if __name__ == "__main__":
    unittest.main()
