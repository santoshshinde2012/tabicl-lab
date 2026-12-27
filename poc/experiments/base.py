"""The contract every experiment follows, and helpers for splitting tables."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..data import Dataset, DataSource
from ..models.base import Task


class Experiment(ABC):
    """Asks one question. Knows nothing about files, charts or the command line."""

    name: ClassVar[str]  # also the name of the results file

    def __init__(self, data: DataSource, threads: int) -> None:
        self._data, self._threads = data, threads

    @abstractmethod
    def run(self) -> Any:
        """Return JSON-friendly results."""


def take(data: Dataset, rows: np.ndarray) -> Dataset:
    return Dataset(
        data.X.iloc[rows].reset_index(drop=True), data.y.iloc[rows].reset_index(drop=True)
    )


def subsample(data: Dataset, rows: int, seed: int, task: Task) -> Dataset:
    """A random subset of the rows, keeping the class balance for classification."""
    if rows >= len(data.X):
        return data
    keep, _ = train_test_split(
        np.arange(len(data.X)),
        train_size=rows,
        random_state=seed,
        stratify=data.y if task != "regression" else None,
    )
    return take(data, np.sort(keep))


def split(data: Dataset, seed: int, task: Task, test_size: float = 0.25) -> tuple[Dataset, Dataset]:
    train, test = train_test_split(
        np.arange(len(data.X)),
        test_size=test_size,
        random_state=seed,
        stratify=data.y if task != "regression" else None,
    )
    return take(data, train), take(data, test)


def categories_to_codes(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].cat.codes.astype(float).replace(-1.0, np.nan)
    return out
