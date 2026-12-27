"""Where test rows differ from training rows: beyond the training range, and across regions."""

from typing import Any

import numpy as np
import pandas as pd

from ..data import Dataset
from ..metrics import rmse
from ..models import Linear, TabICL, XGBoost
from .base import Experiment

TREND_TRAIN = 400
GRID = np.linspace(0, 20, 81)
CALIFORNIA_TRAIN = 8000
CALIFORNIA_TEST = 4000
MODELS = (TabICL, XGBoost, Linear)


class Shift(Experiment):
    name = "05_shift"

    def run(self) -> dict[str, Any]:
        return {
            "trend": trend(self._threads),
            "california_by_location": california_by_location(
                self._data.california(), self._threads
            ),
        }


def trend(threads: int) -> dict[str, Any]:
    """y = 3x plus noise, with x between 0 and 10. We then ask for x up to 20."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, TREND_TRAIN)
    y = 3 * x + rng.normal(0, 1, TREND_TRAIN)
    X = pd.DataFrame({"x": x})
    grid = pd.DataFrame({"x": GRID})
    predictions = {
        m.label: m("regression", 0, threads).fit_predict(X, pd.Series(y), grid).tolist()
        for m in MODELS
    }
    beyond = GRID > 10
    errors = {
        label: rmse(3 * GRID[beyond], np.array(p)[beyond]) for label, p in predictions.items()
    }
    inside = GRID <= 10
    errors_inside = {
        label: rmse(3 * GRID[inside], np.array(p)[inside]) for label, p in predictions.items()
    }
    return {
        "x": GRID.tolist(),
        "truth": (3 * GRID).tolist(),
        "predictions": predictions,
        "rmse_beyond_training_range": errors,
        "rmse_inside_training_range": errors_inside,
        "train_rows": TREND_TRAIN,
    }


def california_by_location(data: Dataset, threads: int) -> dict[str, Any]:
    """Train on districts in the south of California, test on districts further north.

    A random split would mix north and south in both parts. Here the test rows come from a
    different region, which is closer to predicting for places the model has not seen.
    """
    lat = data.X["latitude"].to_numpy()
    order = np.argsort(lat, kind="stable")
    south, north = order[:CALIFORNIA_TRAIN], order[-CALIFORNIA_TEST:]
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(len(lat))
    random_train, random_test = shuffled[:CALIFORNIA_TRAIN], shuffled[-CALIFORNIA_TEST:]
    out: dict[str, Any] = {
        "train_rows": CALIFORNIA_TRAIN,
        "test_rows": CALIFORNIA_TEST,
        "south_latitude_max": float(lat[south].max()),
        "north_latitude_min": float(lat[north].min()),
    }
    for setup, (tr, te) in {
        "random_split": (random_train, random_test),
        "north_south_split": (south, north),
    }.items():
        out[setup] = {
            m.label: rmse(
                data.y.iloc[te],
                m("regression", 0, threads).fit_predict(
                    data.X.iloc[tr], data.y.iloc[tr], data.X.iloc[te]
                ),
            )
            for m in MODELS
        }
    return out
