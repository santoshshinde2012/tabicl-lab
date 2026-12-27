"""Scores."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score


def rmse(y: ArrayLike, prediction: ArrayLike) -> float:
    return float(np.sqrt(mean_squared_error(y, prediction)))


def logloss(y: ArrayLike, probability: ArrayLike) -> float:
    return float(log_loss(y, probability))


def auc(y: ArrayLike, probability: ArrayLike) -> float:
    p = np.asarray(probability)
    if p.ndim == 2 and p.shape[1] == 2:
        p = p[:, 1]
    return float(roc_auc_score(y, p))


def accuracy(y: ArrayLike, prediction: ArrayLike) -> float:
    return float(accuracy_score(y, prediction))
