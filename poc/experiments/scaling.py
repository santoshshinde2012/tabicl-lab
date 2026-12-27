"""How time and memory grow with the number of training rows, from 500 to 25,000."""

import gc
import logging
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import Experiment

SIZES = (500, 1000, 2000, 4000, 8000, 16000, 25000)
TEST_ROWS = 1000
REPEATS = 2
log = logging.getLogger(__name__)


class Scaling(Experiment):
    name = "04_scaling"

    def run(self) -> dict[str, Any]:
        runs = []
        for n in SIZES:
            for repeat in range(REPEATS):
                for model in ("TabICLv2", "XGBoost (default)"):
                    runs.append(measure_in_fresh_process(model, n, repeat))
            log.info("scaling %d rows done", n)
        return {
            "dataset": "adult",
            "test_rows": TEST_ROWS,
            "repeats": REPEATS,
            "sizes": list(SIZES),
            "runs": runs,
        }


def measure_in_fresh_process(model: str, n: int, repeat: int) -> dict[str, Any]:
    """Peak memory only ever goes up inside one process, so each measurement gets a fresh one."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "out.pickle"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "poc.experiments.scaling",
                model,
                str(n),
                str(repeat),
                str(target),
            ],
            check=True,
        )
        result: dict[str, Any] = pickle.loads(target.read_bytes())
    return result


def measure(model: str, n: int, repeat: int, data_folder: Path) -> dict[str, Any]:
    from ..data import PublicData
    from ..environment import device, peak_memory_mb
    from ..metrics import logloss

    data = PublicData(data_folder).adult()
    rng = np.random.default_rng(repeat)
    order = rng.permutation(len(data.X))
    train, test = order[:n], order[n : n + TEST_ROWS]
    # LightGBM is not timed here, so text columns become category codes that every model accepts.
    from .base import categories_to_codes

    X_all = categories_to_codes(data.X)
    X, y, X_test = X_all.iloc[train], data.y.iloc[train], X_all.iloc[test]
    gc.collect()
    before = peak_memory_mb()
    if model == "TabICLv2":
        import torch
        from tabicl import TabICLClassifier

        start = time.perf_counter()
        estimator = TabICLClassifier(device=device(), random_state=repeat)
        estimator.fit(X, y)
        fitted = time.perf_counter()
        prediction = estimator.predict_proba(X_test)
        if device() == "mps":
            torch.mps.synchronize()
        done = time.perf_counter()
    else:
        import xgboost as xgb

        start = time.perf_counter()
        booster = xgb.XGBClassifier(random_state=repeat, n_jobs=4, enable_categorical=False)
        booster.fit(X, y)
        fitted = time.perf_counter()
        prediction = booster.predict_proba(X_test)
        done = time.perf_counter()
    return {
        "model": model,
        "rows": n,
        "repeat": repeat,
        "fit_seconds": fitted - start,
        "predict_seconds": done - fitted,
        "total_seconds": done - start,
        "peak_memory_mb": peak_memory_mb(),
        "memory_before_mb": before,
        "log_loss": logloss(data.y.iloc[test], prediction),
    }


if __name__ == "__main__":
    model, n, repeat, target = sys.argv[1:5]
    root = Path(__file__).resolve().parents[2]
    Path(target).write_bytes(pickle.dumps(measure(model, int(n), int(repeat), root / "data")))
