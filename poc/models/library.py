"""One adapter per library. Each turns a table into predictions the same way."""

import time
import warnings
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .base import Model, Task, main_metric, score

TUNING_TRIALS = 12


def _numeric_codes(X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM and the linear models get category codes; missing stays missing."""
    out = X.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].cat.codes.astype(float).replace(-1.0, np.nan)
    return out


class TabICL(Model):
    """TabICLv2 with its default settings. `fit` stores the rows; the work happens in `predict`."""

    label: ClassVar[str] = "TabICLv2"

    def __init__(
        self, task: Task, seed: int = 42, threads: int = 4, device: str | None = None
    ) -> None:
        super().__init__(task, seed, threads)
        self._device = device

    def _estimator(self) -> Any:
        from tabicl import TabICLClassifier, TabICLRegressor

        from ..environment import device

        cls = TabICLRegressor if self.task == "regression" else TabICLClassifier
        return cls(device=self._device or device(), random_state=self.seed)

    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        model = self._estimator()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
            if self.task == "regression":
                return np.asarray(model.predict(X_test), dtype=float)
            return np.asarray(model.predict_proba(X_test))


class XGBoost(Model):
    label: ClassVar[str] = "XGBoost (default)"

    def _estimator(self, **extra: Any) -> Any:
        common = {
            "random_state": self.seed,
            "n_jobs": self.threads,
            "enable_categorical": True,
            "tree_method": "hist",
            **extra,
        }
        if self.task == "regression":
            return xgb.XGBRegressor(**common)
        return xgb.XGBClassifier(**common)

    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        model = self._estimator()
        model.fit(X, y)
        if self.task == "regression":
            return np.asarray(model.predict(X_test), dtype=float)
        return np.asarray(model.predict_proba(X_test))


def tuning_candidates(
    rng: np.random.Generator, trials: int = TUNING_TRIALS
) -> list[dict[str, Any]]:
    """Random XGBoost settings. The first is the default, so tuning never starts behind it."""
    draws: list[dict[str, Any]] = [{}]
    for _ in range(trials - 1):
        draws.append(
            {
                "learning_rate": float(10 ** rng.uniform(-1.7, -0.5)),
                "max_depth": int(rng.integers(2, 9)),
                "min_child_weight": float(10 ** rng.uniform(-0.3, 1.7)),
                "subsample": float(rng.uniform(0.5, 1.0)),
                "colsample_bytree": float(rng.uniform(0.5, 1.0)),
                "reg_lambda": float(10 ** rng.uniform(-2, 1.5)),
                "n_estimators": 3000,
                "early_stopping_rounds": 50,
            }
        )
    return draws


class XGBoostTuned(XGBoost):
    """Picks settings on a validation part, then refits the winner on all training rows."""

    label: ClassVar[str] = "XGBoost (tuned)"

    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        from sklearn.model_selection import train_test_split

        if valid is None:
            stratify = y if self.task != "regression" else None
            a, b = train_test_split(
                np.arange(len(X)), test_size=0.25, random_state=self.seed, stratify=stratify
            )
            fit_X, fit_y, val_X, val_y = X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]
        else:
            fit_X, fit_y = X, y
            val_X, val_y = valid
        metric = main_metric(self.task)
        rng = np.random.default_rng(1000 + self.seed)
        best: tuple[float, dict[str, Any], int | None] | None = None
        for candidate in tuning_candidates(rng):
            model = self._estimator(**candidate)
            if candidate:
                model.fit(fit_X, fit_y, eval_set=[(val_X, val_y)], verbose=False)
                rounds = int(model.best_iteration) + 1
            else:
                model.fit(fit_X, fit_y)
                rounds = None
            loss = self._loss(metric, val_y, model, val_X)
            if best is None or loss < best[0]:
                best = (loss, candidate, rounds)
        assert best is not None
        _, candidate, rounds = best
        final = dict(candidate)
        final.pop("early_stopping_rounds", None)
        if rounds is not None:
            final["n_estimators"] = rounds
        # Tuned on the validation rows, then refitted on every training row, so it learns
        # from as many rows as the default model when no separate validation set is given.
        if valid is None:
            model = self._estimator(**final)
            model.fit(X, y)
        else:
            model = self._estimator(**final)
            model.fit(pd.concat([fit_X, val_X]), pd.concat([fit_y, val_y]))
        if self.task == "regression":
            return np.asarray(model.predict(X_test), dtype=float)
        return np.asarray(model.predict_proba(X_test))

    def _loss(self, metric: str, y: pd.Series, model: Any, X: pd.DataFrame) -> float:
        pred = model.predict(X) if self.task == "regression" else model.predict_proba(X)
        return score(self.task, y, np.asarray(pred))[metric]


class LightGBM(Model):
    """Default LightGBM, trained in a separate process (see lightgbm_worker)."""

    label: ClassVar[str] = "LightGBM (default)"

    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        import pickle
        import subprocess
        import sys
        import tempfile

        job = {
            "regression": self.task == "regression",
            "seed": self.seed,
            "threads": self.threads,
            "X": _numeric_codes(X),
            "y": y,
            "X_test": _numeric_codes(X_test),
        }
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.pickle", Path(folder) / "out.pickle"
            source.write_bytes(pickle.dumps(job))
            subprocess.run(
                [sys.executable, "-m", "poc.models.lightgbm_worker", str(source), str(target)],
                check=True,
                capture_output=True,
            )
            prediction: np.ndarray = pickle.loads(target.read_bytes())
        return prediction


class Linear(Model):
    """Ridge regression or logistic regression, with missing values filled by the median."""

    label: ClassVar[str] = "Linear model"

    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        nums = [c for c in X.columns if c not in cats]
        prep = ColumnTransformer(
            [
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                (
                    "cat",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                    cats,
                ),
            ]
        )
        est = Ridge() if self.task == "regression" else LogisticRegression(max_iter=2000)
        model = make_pipeline(prep, est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
            if self.task == "regression":
                return np.asarray(model.predict(X_test), dtype=float)
            return np.asarray(model.predict_proba(X_test))


def timed(
    model: Model, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    pred = model.fit_predict(X, y, X_test)
    return pred, time.perf_counter() - start
