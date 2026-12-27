"""What changes between predicting a number and predicting a class, and the model interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd

from ..metrics import accuracy, auc, logloss, rmse

Task = Literal["regression", "binary", "multiclass"]


def task_of(y: pd.Series) -> Task:
    classes = y.nunique()
    if not pd.api.types.is_integer_dtype(y) or classes > 20:
        return "regression"
    return "binary" if classes == 2 else "multiclass"


def score(task: Task, y: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    """Main score first. For regression and log loss lower is better; for AUC higher is better."""
    if task == "regression":
        return {"rmse": rmse(y, prediction)}
    labels = prediction.argmax(axis=1) if task == "multiclass" else (prediction[:, 1] > 0.5)
    out = {"log_loss": logloss(y, prediction), "accuracy": accuracy(y, labels)}
    if task == "binary":
        out["auc"] = auc(y, prediction)
    return out


def main_metric(task: Task) -> str:
    return "rmse" if task == "regression" else "log_loss"


@dataclass
class Trained:
    predict: Any
    fit_seconds: float
    predict_seconds: float


class Model(ABC):
    label: ClassVar[str]

    def __init__(self, task: Task, seed: int, threads: int) -> None:
        self.task, self.seed, self.threads = task, seed, threads

    @abstractmethod
    def fit_predict(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_test: pd.DataFrame,
        valid: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> np.ndarray:
        """Learn from X, y and predict X_test. Numbers for regression, probabilities otherwise."""
