"""
Export the shipped model to one ONNX file for the Android app, and check it.

The graph goes from pixels straight to the One-Class SVM score:

    input  "pixels"  float32 [1, 224, 224, 3], RGB 0-255 (the 224x224 model input)
    -> /255, ImageNet normalise, NHWC -> NCHW
    -> DINOv2-small -> [CLS token, mean of patch tokens]   (768)
    -> StandardScaler -> the 128 selected features
    -> RBF One-Class SVM: sum_i a_i exp(-gamma |x - sv_i|^2) + b
    output "score"   float32 [1]

The app only has to prepare the 224x224 image, run the quality check, and
compare the score with the two thresholds in oral_config.json.

    python export_onnx.py              export fp32 + int8, check both on the test set
Outputs: mobile/android/app/src/main/assets/{oral_model.onnx, oral_config.json}
"""

import json
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = "E:\\IISC\\Progress\\v2_work\\.keras"
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "E:\\IISC\\Progress\\v2_work\\.matplotlib"

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import WORK, no_power_throttling  # noqa: E402

ASSETS = os.path.join(REPO, "mobile", "android", "app", "src", "main", "assets")
CONFIG = os.path.join(REPO, "model", "app_config.json")


class OralScore(torch.nn.Module):
    def __init__(self, backbone, bundle):
        super().__init__()
        self.backbone = backbone
        sc, top = bundle["scaler"], bundle["feature_indices"]
        top = np.asarray(top)
        f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
        self.register_buffer("mean", f32([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", f32([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)
        self.register_buffer("idx", torch.tensor(top, dtype=torch.long))
        self.register_buffer("mu", f32(sc.mean_[top]))
        self.register_buffer("sd", f32(sc.scale_[top]))

        if "head" in bundle and bundle["head"] is not None:
            self.head_module = bundle["head"].to_torch()
        elif "model" in bundle and bundle["model"] is not None:
            sys.path.insert(0, REPO)
            from gatekeeper.heads.svm import SVMHead
            self.head_module = SVMHead(model=bundle["model"]).to_torch()
        else:
            raise ValueError("No head found in bundle")

    def forward(self, pixels):
        x = (pixels.permute(0, 3, 1, 2) - self.mean) / self.std
        h = self.backbone(pixel_values=x).last_hidden_state
        f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        z = (f[:, self.idx] - self.mu) / self.sd
        return self.head_module(z)


def main():
    import joblib
    import onnxruntime as ort
    from transformers import AutoModel

    no_power_throttling()
    os.makedirs(ASSETS, exist_ok=True)
    cfg = json.load(open(CONFIG))
    bundle = joblib.load(os.path.join(REPO, "model", cfg["bundle"]))
    assert cfg["features"] == "cls+patch", "exporter expects the v3 cls+patch model"

    bb = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager").eval()
    model = OralScore(bb, bundle).eval()

    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    test = m[m["role"] == "test"].reset_index(drop=True)
    px = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)[None]

    # 1. The torch wrapper must reproduce the sklearn score.
    import sys as _s
    _s.path.insert(0, os.path.join(REPO, "app"))
    from predictor import OralGatekeeper
    g = OralGatekeeper()
    for p in test["encoded"].iloc[:5]:
        with torch.inference_mode():
            s_t = float(model(torch.from_numpy(px(p))))
        z = g.scaler.transform(g.embed(Image.open(p).convert("RGB")))[:, g.top]
        s_k = g.scorer(z)
        print(f"  torch {s_t:+.4f}  sklearn {s_k:+.4f}")
        assert abs(s_t - s_k) < 1e-2 * max(1, abs(s_k)), "wrapper does not match sklearn"

    # 2. Export.
    fp32 = os.path.join(ASSETS, "oral_model.onnx")
    t0 = time.time()
    torch.onnx.export(model, (torch.zeros(1, 224, 224, 3),), fp32, input_names=["pixels"],
                      output_names=["score"], opset_version=17, dynamo=False)
    print(f"exported {fp32} ({os.path.getsize(fp32) / 1e6:.1f} MB) in {time.time() - t0:.0f}s")

    int8 = os.path.join(ASSETS, "oral_model_int8.onnx")
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    print(f"quantized {int8} ({os.path.getsize(int8) / 1e6:.1f} MB)")

    # 3. Parity on the whole test set: scores and decisions vs the Python app.
    ref = []
    for p in test["encoded"]:
        z = g.scaler.transform(g.embed(Image.open(p).convert("RGB")))[:, g.top]
        ref.append(g.scorer(z))
    ref = np.array(ref)
    band = lambda s: np.where(s > cfg["accept_threshold"], 2, np.where(s > cfg["reject_threshold"], 1, 0))
    results = {}
    for name, path in [("fp32", fp32), ("int8", int8)]:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        t0 = time.time()
        s = np.array([float(sess.run(None, {"pixels": px(p)})[0][0]) for p in test["encoded"]])
        ms = (time.time() - t0) / len(s) * 1000
        agree = float((band(s) == band(ref)).mean())
        results[name] = {"max_abs_diff": float(np.abs(s - ref).max()), "decision_agreement": agree,
                         "ms_per_image_pc": ms, "mb": os.path.getsize(path) / 1e6}
        print(f"  {name}: max |score diff| {results[name]['max_abs_diff']:.4f}, "
              f"same decision {100 * agree:.2f}% of {len(s)}, {ms:.0f} ms/image on this PC")

    # Keep the smaller file only if it makes the same decisions (almost) everywhere.
    use = "int8" if results["int8"]["decision_agreement"] >= 0.995 else "fp32"
    if use == "int8":
        os.replace(int8, fp32)
    else:
        os.remove(int8)
    print(f"shipping {use} as oral_model.onnx")

    app_cfg = {"accept_threshold": cfg["accept_threshold"], "reject_threshold": cfg["reject_threshold"],
               "quality": cfg["quality"], "resize_short": 256, "size": 224, "jpeg_quality": 90,
               "model_precision": use, "parity": results, "model_note": cfg.get("model_note", "")}
    json.dump(app_cfg, open(os.path.join(ASSETS, "oral_config.json"), "w"), indent=1)
    np.save(os.path.join(HERE, "reference_scores.npy"), ref)
    print("wrote oral_config.json")


if __name__ == "__main__":
    main()
