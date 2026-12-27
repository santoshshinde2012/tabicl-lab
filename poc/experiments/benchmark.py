"""Head to head on five public tables: three classification, two regression, one of them messy."""

import logging
import time
from typing import Any

from ..models import LightGBM, Linear, TabICL, XGBoost, XGBoostTuned
from ..models.base import Task, main_metric, score
from .base import Experiment, split, subsample

SPLITS = 3
MODELS = (TabICL, XGBoost, XGBoostTuned, LightGBM, Linear)
log = logging.getLogger(__name__)


class Benchmark(Experiment):
    name = "03_benchmark"

    def run(self) -> dict[str, Any]:
        tables: list[tuple[str, Any, Task, int | None]] = [
            ("breast_cancer", self._data.breast_cancer(), "binary", None),
            ("wine", self._data.wine(), "multiclass", None),
            ("adult", self._data.adult(), "binary", 6000),
            ("california", self._data.california(), "regression", 6000),
            ("diabetes", self._data.diabetes(), "regression", None),
        ]
        out: dict[str, Any] = {}
        for name, data, task, cap in tables:
            runs = []
            for seed in range(SPLITS):
                table = subsample(data, cap, seed, task) if cap else data
                train, test = split(table, seed, task, test_size=0.25)
                for model_type in MODELS:
                    start = time.perf_counter()
                    pred = model_type(task, seed, self._threads).fit_predict(
                        train.X, train.y, test.X
                    )
                    runs.append(
                        {
                            "seed": seed,
                            "model": model_type.label,
                            "seconds": time.perf_counter() - start,
                            **score(task, test.y, pred),
                        }
                    )
                log.info("benchmark %s split %d done", name, seed + 1)
            missing = int(table.X.isna().sum().sum())
            out[name] = {
                "task": task,
                "metric": main_metric(task),
                "rows": len(table.X),
                "features": table.X.shape[1],
                "missing_cells": missing,
                "categorical_features": sum(str(t) == "category" for t in table.X.dtypes),
                "runs": runs,
            }
        return out
