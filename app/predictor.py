"""
Oral image classifier inference - one image in, oral / not oral out.

Replays the exact training path from run_pipeline.py so a score here matches
the score the model gave during evaluation:

    shorter side 256 (bicubic) -> centre crop 224 -> JPEG q90 round trip
    -> ImageNet normalise -> DINOv2-small pooler_output
    -> StandardScaler -> MI-selected features -> One-Class SVM
    -> accept if decision_function > threshold (set at 2% false acceptance)
"""

import io
import os

import joblib
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(HERE, "..", "model", "oral_gatekeeper_v2.joblib")

# Decision bands from the held-out test scores (v2_work/test_predictions.csv).
# Non-oral scores pile up in a narrow strip just under the threshold (95% are
# below -6.48) while oral scores spread widely (95% are above -5.52), so the
# raw margin is not comparable on the two sides. Between these is borderline.
CLEAR_REJECT_BELOW = -6.48
CLEAR_ACCEPT_ABOVE = -5.52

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
    def __init__(self, bundle_path=DEFAULT_BUNDLE):
        import torch
        from transformers import AutoModel

        b = joblib.load(bundle_path)
        if b.get("backbone") != "dinov2_small":
            raise ValueError(f"expected a dinov2_small bundle, got {b.get('backbone')!r}")
        cfg = b["config"]
        self.scaler = b["scaler"]
        self.top = b["feature_indices"]
        self.svm = b["model"]
        self.threshold = float(b["threshold"])
        self.target_far = float(b.get("target_far", 0.02))
        self.short = cfg["RESIZE_SHORT"]
        self.size = cfg["IMG_SIZE"]
        self.quality = cfg["REENCODE_QUALITY"]

        self.torch = torch
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def preprocess(self, im):
        """PIL image -> the 224x224 image the model actually sees."""
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = shorter_side_center_crop(im, self.short, self.size)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def embed(self, im224):
        arr = (np.asarray(im224, dtype=np.float32) / 255.0 - MEAN) / STD
        x = self.torch.from_numpy(arr.transpose(2, 0, 1)[None].copy())
        with self.torch.no_grad():
            return self.backbone(pixel_values=x).pooler_output.numpy()

    def predict(self, im):
        im224 = self.preprocess(im)
        z = self.scaler.transform(self.embed(im224))[:, self.top]
        score = float(self.svm.decision_function(z)[0])
        clear = score < CLEAR_REJECT_BELOW or score > CLEAR_ACCEPT_ABOVE
        return {
            "is_oral": score > self.threshold,
            "confidence": "clear" if clear else "borderline",
            "score": score,
            "threshold": self.threshold,
            "margin": score - self.threshold,
            "target_far": self.target_far,
            "model_input": im224,
        }
