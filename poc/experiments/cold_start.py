"""How well each model learns from a few rows: 50 up to 2,000 training rows."""

import logging
import time
from typing import Any

from ..data import Dataset
from ..models import Linear, TabICL, XGBoost, XGBoostTuned
from ..models.base import Task, main_metric, score
from .base import Experiment, split, subsample

SIZES = (50, 100, 250, 500, 1000, 2000)
SEEDS = (0, 1, 2)
TEST_ROWS = 2000
MODELS = (TabICL, XGBoost, XGBoostTuned, Linear)
log = logging.getLogger(__name__)


class ColdStart(Experiment):
    name = "02_cold_start"

    def run(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        tables: tuple[tuple[str, Dataset, Task], ...] = (
            ("california", self._data.california(), "regression"),
            ("adult", self._data.adult(), "binary"),
        )
        for name, data, task in tables:
            runs = []
            for seed in SEEDS:
                pool, test = split(data, seed, task, test_size=TEST_ROWS / len(data.X))
                for n in SIZES:
                    train = subsample(pool, n, seed, task)
                    for model_type in MODELS:
                        start = time.perf_counter()
                        pred = model_type(task, seed, self._threads).fit_predict(
                            train.X, train.y, test.X
                        )
                        runs.append(
                            {
                                "seed": seed,
                                "rows": n,
                                "model": model_type.label,
                                "seconds": time.perf_counter() - start,
                                **score(task, test.y, pred),
                            }
                        )
                log.info("cold start %s split %d done", name, seed + 1)
            out[name] = {
                "task": task,
                "metric": main_metric(task),
                "test_rows": len(test.y),
                "runs": runs,
            }
        return out
