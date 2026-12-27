"""What the numbers were measured on, and which device TabICLv2 runs on."""

import os
import platform
import subprocess
import time
from functools import cache
from importlib.metadata import version

import psutil

THREADS = min(4, os.cpu_count() or 1)
LIBRARIES = ("tabicl", "torch", "xgboost", "lightgbm", "scikit-learn", "numpy", "pandas")


def pick_device() -> str:
    """Apple's GPU (MPS) when PyTorch can use it, otherwise the CPU. Override with TABICL_DEVICE."""
    forced = os.environ.get("TABICL_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@cache
def device() -> str:
    return pick_device()


def describe_machine() -> dict[str, object]:
    return {
        "cpu": _cpu_name(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "threads_used": THREADS,
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "python": platform.python_version(),
        "tabicl_device": device(),
        **{name: version(name) for name in LIBRARIES},
        "device_check": compare_devices(),
    }


def compare_devices() -> dict[str, object]:
    """Time the same TabICLv2 regression on the CPU and on Apple's GPU, after one warm-up run."""
    import torch
    from sklearn.datasets import fetch_california_housing

    from .models import TabICL

    d = fetch_california_housing(as_frame=True)
    X, y = d.data, d.target
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    report: dict[str, object] = {"rows_train": 8000, "rows_test": 1000}
    for dev in devices:
        model = TabICL("regression", device=dev)
        model.fit_predict(X.iloc[:500], y.iloc[:500], X.iloc[20000:20100])  # warm-up
        start = time.perf_counter()
        model.fit_predict(X.iloc[:8000], y.iloc[:8000], X.iloc[20000:21000])
        report[f"{dev}_seconds"] = round(time.perf_counter() - start, 2)
    return report


def peak_memory_mb() -> float:
    """Highest memory this process has used so far, in MB."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if platform.system() == "Darwin" else peak / 1e3


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except OSError:
            pass
    return platform.processor() or platform.machine()
