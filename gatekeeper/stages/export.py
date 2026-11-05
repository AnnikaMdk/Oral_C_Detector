"""Export stage: ONNX model + config export for Android and parity validation."""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .. import config as C
from ..heads.svm import SVMHead
from .features import load_features, get_image_sets


class OralScore(torch.nn.Module):
    """End-to-end PyTorch graph from pixels [1, 224, 224, 3] to classification score."""

    def __init__(self, backbone, bundle):
        super().__init__()
        self.backbone = backbone
        sc = bundle["scaler"]
        top = np.asarray(bundle["feature_indices"])

        f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
        self.register_buffer("mean", f32([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", f32([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)
        self.register_buffer("idx", torch.tensor(top, dtype=torch.long))
        self.register_buffer("mu", f32(sc.mean_[top]))
        self.register_buffer("sd", f32(sc.scale_[top]))

        if "head" in bundle and bundle["head"] is not None:
            self.head_module = bundle["head"].to_torch()
        elif "model" in bundle and bundle["model"] is not None:
            svm_head = SVMHead(model=bundle["model"])
            self.head_module = svm_head.to_torch()
        else:
            raise ValueError("Bundle has neither 'head' nor 'model'.")

    def forward(self, pixels):
        x = (pixels.permute(0, 3, 1, 2) - self.mean) / self.std
        h = self.backbone(pixel_values=x).last_hidden_state
        f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        z = (f[:, self.idx] - self.mu) / self.sd
        return self.head_module(z)


def export_onnx(bundle_path=None, config_path=None, quantize=True, check_parity=True):
    """Exports ONNX model and oral_config.json to mobile assets."""
    import joblib
    import onnxruntime as ort
    from transformers import AutoModel

    os.makedirs(C.ASSETS_DIR, exist_ok=True)
    if config_path is None:
        config_path = os.path.join(C.MODEL_DIR, "app_config.json")
    with open(config_path) as fh:
        cfg = json.load(fh)

    if bundle_path is None:
        bundle_path = os.path.join(C.MODEL_DIR, cfg["bundle"])
    bundle = joblib.load(bundle_path)

    print("Building full end-to-end PyTorch graph...")
    bb = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager").eval()
    model = OralScore(bb, bundle).eval()

    fp32_path = os.path.join(C.ASSETS_DIR, "oral_model.onnx")
    t0 = time.time()
    torch.onnx.export(
        model,
        (torch.zeros(1, 224, 224, 3),),
        fp32_path,
        input_names=["pixels"],
        output_names=["score"],
        opset_version=17,
        dynamo=False
    )
    fp32_mb = os.path.getsize(fp32_path) / 1e6
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.1f} MB) in {time.time() - t0:.1f}s")

    int8_path = os.path.join(C.ASSETS_DIR, "oral_model_int8.onnx")
    if quantize:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        # Passing the loaded model makes onnxruntime do its shape-inference round trip in a temp
        # folder; given a path it writes "<name>-inferred.onnx" into assets/, which Windows can
        # keep locked (WinError 32).
        quantize_dynamic(onnx.load(fp32_path), int8_path, weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul"])
        int8_mb = os.path.getsize(int8_path) / 1e6
        print(f"Quantized INT8 ONNX: {int8_path} ({int8_mb:.1f} MB)")

    results = {}
    if check_parity:
        print("Checking parity on test set...")
        from .calibrate import score_bundle
        X_test = load_features("test", "clean", "none", "dino")
        ref = score_bundle(bundle, X_test)

        sets = get_image_sets()
        test_df = sets["test"]
        px = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)[None]

        accept_t = cfg["accept_threshold"]
        reject_t = cfg["reject_threshold"]
        band = lambda s: np.where(s > accept_t, 2, np.where(s > reject_t, 1, 0))

        targets = [("fp32", fp32_path)]
        if quantize and os.path.exists(int8_path):
            targets.append(("int8", int8_path))

        for name, path in targets:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            t0 = time.time()
            s = np.array([float(sess.run(None, {"pixels": px(p)})[0][0]) for p in test_df["encoded"]])
            ms = (time.time() - t0) / len(s) * 1000
            agree = float((band(s) == band(ref)).mean())
            max_diff = float(np.abs(s - ref).max())
            results[name] = {
                "max_abs_diff": max_diff,
                "decision_agreement": agree,
                "ms_per_image": ms,
                "mb": os.path.getsize(path) / 1e6
            }
            print(f"  {name}: max |score diff| {max_diff:.4f}, agreement {100 * agree:.2f}% ({agree * len(s):.0f}/{len(s)})")

        use = "int8" if (quantize and results.get("int8", {}).get("decision_agreement", 0) >= 0.995) else "fp32"
        if quantize and os.path.exists(int8_path):
            if use == "int8":
                os.replace(int8_path, fp32_path)
            else:
                os.remove(int8_path)
    else:
        use = "fp32"

    oral_cfg = {
        "accept_threshold": cfg["accept_threshold"],
        "reject_threshold": cfg["reject_threshold"],
        "quality": cfg["quality"],
        "resize_short": C.RESIZE_SHORT,
        "size": C.IMG_SIZE,
        "jpeg_quality": C.REENCODE_QUALITY,
        "model_precision": use,
        "parity": results,
        "model_note": cfg.get("model_note", "")
    }

    out_cfg = os.path.join(C.ASSETS_DIR, "oral_config.json")
    with open(out_cfg, "w") as fh:
        json.dump(oral_cfg, fh, indent=1)
    print(f"Wrote Android configuration: {out_cfg}")
    return oral_cfg

