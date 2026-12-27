"""Messy tables: missing values, features on very different scales, and useless extra columns."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..data import Dataset
from ..models import Linear, TabICL, XGBoost
from ..models.base import score
from .base import Experiment, take

TRAIN_ROWS = 3000
TEST_ROWS = 2000
SEEDS = (0, 1, 2)
MISSING_SHARE = 0.2
NOISE_COLUMNS = 20
MODELS = (TabICL, XGBoost, Linear)
log = logging.getLogger(__name__)


class Robustness(Experiment):
    name = "06_robustness"

    def run(self) -> dict[str, Any]:
        adult = self._data.adult()
        runs = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(adult.X))
            train = take(adult, order[:TRAIN_ROWS])
            test = take(adult, order[TRAIN_ROWS : TRAIN_ROWS + TEST_ROWS])
            for condition in ("as_recorded", "extra_missing", "rescaled", "noise_columns"):
                X_train, X_test = mess_up(condition, train, test, rng)
                for model_type in MODELS:
                    pred = model_type("binary", seed, self._threads).fit_predict(
                        X_train, train.y, X_test
                    )
                    runs.append(
                        {
                            "seed": seed,
                            "condition": condition,
                            "model": model_type.label,
                            **score("binary", test.y, pred),
                        }
                    )
            log.info("robustness split %d done", seed + 1)
        return {
            "dataset": "adult",
            "train_rows": TRAIN_ROWS,
            "test_rows": TEST_ROWS,
            "missing_share": MISSING_SHARE,
            "noise_columns": NOISE_COLUMNS,
            "runs": runs,
        }


def mess_up(
    condition: str, train: Dataset, test: Dataset, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train, X_test = train.X.copy(), test.X.copy()
    numeric = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    if condition == "extra_missing":
        for frame in (X_train, X_test):
            for c in numeric:
                holes = rng.random(len(frame)) < MISSING_SHARE
                frame[c] = frame[c].astype(float).mask(holes)
    elif condition == "rescaled":
        # Give each numeric column its own unit, from a millionth to a million.
        factors = 10.0 ** rng.integers(-6, 7, size=len(numeric))
        for c, f in zip(numeric, factors, strict=True):
            X_train[c] = X_train[c] * f
            X_test[c] = X_test[c] * f
    elif condition == "noise_columns":
        for k in range(NOISE_COLUMNS):
            X_train[f"noise_{k}"] = rng.normal(size=len(X_train))
            X_test[f"noise_{k}"] = rng.normal(size=len(X_test))
    return X_train, X_test
