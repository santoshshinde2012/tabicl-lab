"""Why attention fades on big tables, and how multiplying by log(n) keeps it sharp."""

from typing import Any

import numpy as np
import pandas as pd

from ..icl.attention import entropy, softmax
from ..icl.stages import in_context_predict
from ..icl.tables import HOUSES, NEW_HOUSE, PRICES
from .base import Experiment

SIZES = (10, 30, 100, 300, 1000, 3000, 10000)
DIMENSION = 16
MATCH = 3.0  # how much more the query likes the one matching row than a random row, in logit units
REPEATS = 20


class AttentionScaling(Experiment):
    name = "01_qassmax"

    def run(self) -> dict[str, Any]:
        rows = []
        for n in SIZES:
            standard, scaled = [], []
            standard_entropy, scaled_entropy = [], []
            for seed in range(REPEATS):
                logits = needle_logits(n, seed)
                a, b = softmax(logits), softmax(logits * np.log(n))
                standard.append(a[0])
                scaled.append(b[0])
                standard_entropy.append(entropy(a))
                scaled_entropy.append(entropy(b))
            rows.append(
                {
                    "context_rows": n,
                    "standard_weight_on_match": float(np.mean(standard)),
                    "scaled_weight_on_match": float(np.mean(scaled)),
                    "standard_entropy": float(np.mean(standard_entropy)),
                    "scaled_entropy": float(np.mean(scaled_entropy)),
                }
            )
        trace = in_context_predict(HOUSES, PRICES, NEW_HOUSE[None])
        real = real_tabicl_on_houses()
        return {
            "setup": {
                "dimension": DIMENSION,
                "match_logit": MATCH,
                "repeats": REPEATS,
                "task": "one matching training row hidden among random rows",
            },
            "curve": rows,
            "houses": {
                "features": HOUSES.tolist(),
                "prices": PRICES.tolist(),
                "new_house": NEW_HOUSE.tolist(),
                "weights": trace.weights.tolist(),
                "prediction": trace.prediction,
                **real,
            },
        }


def needle_logits(n: int, seed: int) -> np.ndarray:
    """Scores of one query against n rows. Row 0 is the match; the others point anywhere."""
    rng = np.random.default_rng(seed)
    query = np.zeros(DIMENSION)
    query[0] = 1.0
    keys = rng.normal(size=(n, DIMENSION))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    keys[0] = query
    logits: np.ndarray = keys @ query * MATCH
    return logits


def real_tabicl_on_houses() -> dict[str, Any]:
    """The real TabICLv2 on the same six houses, plus a leave-one-out check."""
    from ..models import TabICL, XGBoost

    frame = pd.DataFrame(HOUSES)
    prices = pd.Series(PRICES)
    new = pd.DataFrame(NEW_HOUSE[None])
    out: dict[str, Any] = {
        "tabicl_prediction": float(TabICL("regression", 42, 4).fit_predict(frame, prices, new)[0]),
        "xgboost_prediction": float(
            XGBoost("regression", 42, 4).fit_predict(frame, prices, new)[0]
        ),
    }
    loo: dict[str, list[float]] = {"tabicl": [], "xgboost": [], "scratch": []}
    for i in range(len(HOUSES)):
        rest = np.delete(np.arange(len(HOUSES)), i)
        X, y = frame.iloc[rest], prices.iloc[rest]
        held = frame.iloc[[i]]
        loo["tabicl"].append(float(TabICL("regression", 42, 4).fit_predict(X, y, held)[0]))
        loo["xgboost"].append(float(XGBoost("regression", 42, 4).fit_predict(X, y, held)[0]))
        loo["scratch"].append(
            in_context_predict(HOUSES[rest], PRICES[rest], HOUSES[i][None]).prediction
        )
    out["leave_one_out"] = loo
    out["leave_one_out_rmse"] = {
        k: float(np.sqrt(np.mean((np.array(v) - PRICES) ** 2))) for k, v in loo.items()
    }
    return out
