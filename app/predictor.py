"""
Oral image classifier inference - one image in, a decision out.

Replays the exact training path so a score here matches the score the model
gave during evaluation:

    shorter side 256 (bicubic) -> centre crop 224 -> JPEG q90 round trip
    -> ImageNet normalise -> DINOv2-small (CLS token, or CLS + mean patch token)
    -> StandardScaler -> MI-selected features -> One-Class SVM score

Decision rule (model/app_config.json, made by analysis/calibrate_app.py):
    quality check fails            -> "retake"  (too dark / grainy / blurry)
    score > accept_threshold       -> "oral"
    score > reject_threshold       -> "retake"  (uncertain)
    otherwise                      -> "not_oral"
"""

import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_WORK = os.environ.get("ORAL_WORK", os.path.join(REPO, "..", "Progress", "v2_work"))
os.environ.setdefault("KERAS_HOME", os.path.join(_WORK, ".keras"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_WORK, ".matplotlib"))

import joblib
import numpy as np
from PIL import Image, ImageOps

import quality

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "model")
CONFIG_PATH = os.path.join(MODEL_DIR, "app_config.json")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def shorter_side_center_crop(im, short, size):
    """Same as run_pipeline.shorter_side_center_crop."""
    w, h = im.size
    scale = short / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    im = im.resize((new_w, new_h), Image.BICUBIC)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    return im.crop((left, top, left + size, top + size))


class OralGatekeeper:
    def __init__(self, config_path=CONFIG_PATH):
        import torch
        from transformers import AutoModel

        with open(config_path) as fh:
            self.cfg = json.load(fh)
        b = joblib.load(os.path.join(MODEL_DIR, self.cfg.get("bundle", "oral_gatekeeper_v2.joblib")))
        pipe = b["config"]
        self.scaler = b["scaler"]
        self.top = b["feature_indices"]
        self.head = b.get("head", None)
        self.svm = b.get("model", None)
        if self.head is not None:
            self.scorer = lambda z: float(self.head.score(z)[0])
        elif self.svm is not None:
            self.scorer = lambda z: float(self.svm.decision_function(z)[0])
        else:
            raise ValueError("Bundle does not contain a recognizable head or model.")
        self.features = self.cfg.get("features", "cls")       # "cls" or "cls+patch"
        self.accept_t = float(self.cfg["accept_threshold"])
        self.reject_t = float(self.cfg["reject_threshold"])
        self.limits = self.cfg["quality"]
        self.short = pipe["RESIZE_SHORT"]
        self.size = pipe["IMG_SIZE"]
        self.jpeg_q = pipe["REENCODE_QUALITY"]

        self.torch = torch
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def preprocess(self, im):
        """PIL image -> the 224x224 image the model actually sees."""
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = shorter_side_center_crop(im, self.short, self.size)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=self.jpeg_q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def embed(self, im224):
        arr = (np.asarray(im224, dtype=np.float32) / 255.0 - MEAN) / STD
        x = self.torch.from_numpy(arr.transpose(2, 0, 1)[None].copy())
        with self.torch.inference_mode():
            h = self.backbone(pixel_values=x).last_hidden_state
        cls = h[:, 0].numpy()
        if self.features == "cls+patch":
            return np.hstack([cls, h[:, 1:].mean(1).numpy()])
        return cls

    def predict(self, im):
        im224 = self.preprocess(im)
        ok, issues, measured = quality.check(im224, self.limits)
        z = self.scaler.transform(self.embed(im224))[:, self.top]
        score = self.scorer(z)

        if not ok:
            decision, reason = "retake", " ".join(quality.MESSAGES[i] for i in issues)
        elif score > self.accept_t:
            decision, reason = "oral", ""
        elif score > self.reject_t:
            decision, reason = "retake", ("The model is unsure about this photo. Retake it with the mouth "
                                          "open, centred and filling most of the frame.")
        else:
            decision, reason = "not_oral", ""

        return {
            "decision": decision,
            "is_oral": decision == "oral",
            "reason": reason,
            "quality_issues": issues,
            "quality": measured,
            "score": score,
            "accept_threshold": self.accept_t,
            "reject_threshold": self.reject_t,
            "model_input": im224,
        }
