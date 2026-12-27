"""The six houses from the XGBoost example, plus one house whose price we want to guess."""

import numpy as np

from .attention import Floats

FEATURE_NAMES = ("floor area (m²)", "rooms", "age (years)")
HOUSES: Floats = np.array(
    [
        [50, 2, 30],
        [60, 2, 5],
        [70, 3, 20],
        [100, 4, 25],
        [110, 4, 2],
        [120, 5, 15],
    ],
    dtype=float,
)
PRICES: Floats = np.array([10, 12, 11, 20, 22, 21], dtype=float)
NEW_HOUSE: Floats = np.array([105, 4, 10], dtype=float)
