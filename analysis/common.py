"""Shared paths and model helpers for the analysis scripts."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

# Pipeline outputs (manifest, features, encoded images). Not in the repo.
WORK = os.environ.get("ORAL_WORK", r"E:\IISC\Progress\v2_work")
ROBUST = os.path.join(WORK, "experiments", "robustness")
REPORT_DIR = os.path.join(WORK, "failure_report")
GENERATED_DIR = os.environ.get("ORAL_GENERATED", r"E:\IISC\Generated-images")
BUNDLE = os.path.join(HERE, "..", "model", "oral_gatekeeper_v2.joblib")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_bundle():
    import joblib
    return joblib.load(BUNDLE)


def no_power_throttling():
    """Opt this process out of Windows 11 EcoQoS / efficiency mode.

    Windows can throttle processes it treats as background work, and child
    processes inherit it. Here that made DINOv2 run about 8x slower
    (3 instead of 27 images/s).
    """
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    s = State(1, 0x1, 0)   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED, turned off
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))


def backbone():
    import torch
    from transformers import AutoModel
    no_power_throttling()
    # Physical cores; hyper-threads and a second job on the same cores slow it badly.
    torch.set_num_threads(int(os.environ.get("ORAL_THREADS", 10)))
    return AutoModel.from_pretrained("facebook/dinov2-small").eval()


def embed(model, images, batch=32):
    """List of 224x224 PIL images -> (n, 384) DINOv2-small pooler features."""
    import torch
    out = []
    with torch.inference_mode():
        for s in range(0, len(images), batch):
            a = np.stack([(np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
                          for im in images[s:s + batch]])
            x = torch.from_numpy(a.transpose(0, 3, 1, 2).copy())
            out.append(model(pixel_values=x).pooler_output.numpy())
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, 384), np.float32)


def scorer(bundle):
    sc, top, svm = bundle["scaler"], bundle["feature_indices"], bundle["model"]
    return lambda X: svm.decision_function(sc.transform(X)[:, top])
