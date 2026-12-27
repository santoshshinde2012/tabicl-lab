"""A tiny, untrained picture of TabICLv2's three stages, written so every step can be printed.

The real model has about 28 million learned numbers. Here every weight is chosen by hand
and written down, so the arithmetic is small enough to follow. The stages are the same:

1. column-wise embedding: turn each cell into a short list of numbers, and add the price
   to the training rows (target-aware embedding);
2. row-wise aggregation: squeeze each row's cells into one row vector;
3. dataset-wise in-context attention: the new row looks at the training rows, and the
   prediction is a weighted average of their prices.
"""

from dataclasses import dataclass

import numpy as np

from .attention import Floats, attention

# Stage 1. Each cell becomes [its own value, the next column, the column three ahead],
# the (0, 1, 3) grouping from the TabICLv2 paper, then a fixed linear map to 4 numbers.
GROUP_SHIFTS = (0, 1, 3)
EMBED_WEIGHTS: Floats = np.array(
    [
        [1.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.5],
    ]
)
TARGET_WEIGHTS: Floats = np.array([0.0, 0.0, 0.0, 1.0])  # the price is added to the 4th number

# Stage 2. Four learned "summary" vectors (CLS tokens) read the row's cells by attention.
SUMMARY_QUERIES: Floats = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def standardize(train: Floats, *others: Floats) -> tuple[Floats, ...]:
    """Center and scale every column using the training rows only."""
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return tuple((table - mean) / std for table in (train, *others))


def grouped_cells(table: Floats) -> Floats:
    """Repeated feature grouping: group j holds columns j, j+1 and j+3, wrapping around."""
    m = table.shape[1]
    groups = [np.stack([table[:, (j + s) % m] for s in GROUP_SHIFTS], axis=-1) for j in range(m)]
    return np.stack(groups, axis=1)  # (rows, groups, 3)


def column_embedding(table: Floats, targets: Floats | None = None) -> Floats:
    """Stage 1. Returns one 4-number embedding per cell, shape (rows, columns, 4)."""
    embedded = grouped_cells(table) @ EMBED_WEIGHTS
    if targets is not None:
        embedded = embedded + targets[:, None, None] * TARGET_WEIGHTS
    return embedded


def row_aggregation(cells: Floats) -> tuple[Floats, Floats]:
    """Stage 2. Summary vectors attend to the cells of their own row, then line up in one vector."""
    rows = []
    weights = []
    for row in cells:
        out, w = attention(SUMMARY_QUERIES, row, row)
        rows.append(out.reshape(-1))
        weights.append(w)
    return np.stack(rows), np.stack(weights)


@dataclass(frozen=True)
class Trace:
    """Everything the three stages produced, so a reader can inspect each step."""

    train_cells: Floats
    test_cells: Floats
    train_rows: Floats
    test_rows: Floats
    weights: Floats
    prediction: float


def in_context_predict(train: Floats, targets: Floats, test: Floats) -> Trace:
    """Run all three stages for one new row."""
    z_train, z_test = standardize(train, test)
    y_mean, y_std = targets.mean(), targets.std()
    z_targets = (targets - y_mean) / y_std

    train_cells = column_embedding(z_train, z_targets)
    test_cells = column_embedding(z_test)
    train_rows, _ = row_aggregation(train_cells)
    test_rows, _ = row_aggregation(test_cells)

    # Stage 3. Keys come from the training rows without their prices, values are the prices.
    keys, _ = row_aggregation(column_embedding(z_train))
    out, weights = attention(test_rows, keys, z_targets[:, None])
    prediction = float(out[0, 0] * y_std + y_mean)
    return Trace(train_cells, test_cells, train_rows, test_rows, weights[0], prediction)
