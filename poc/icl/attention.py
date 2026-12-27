"""Attention: turning similarity scores into weights that add up to 1."""

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]


def softmax(logits: Floats) -> Floats:
    """Standard softmax. Subtracting the largest logit keeps exp() from overflowing."""
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights: Floats = shifted / shifted.sum(axis=-1, keepdims=True)
    return weights


def scaled_softmax(logits: Floats, n_context: int) -> Floats:
    """Scalable softmax (SSMax): multiply every logit by log(n) before the softmax.

    n_context is the number of rows being attended to. With n = e (about 2.7) the
    factor is 1 and nothing changes; for larger n the logits spread out and the
    weights get sharper.
    """
    return softmax(logits * np.log(n_context))


def query_aware_scaled_softmax(logits: Floats, n_context: int, base: float, gate: float) -> Floats:
    """A toy stand-in for QASSMax.

    The real QASSMax replaces the single number log(n) with a small network of log(n),
    and multiplies by a gate 1 + tanh(...) between 0 and 2 that depends on the query.
    Here `base` and `gate` are plain numbers so the effect of each part is visible.
    """
    if not 0.0 < gate < 2.0:
        raise ValueError("the gate 1 + tanh(...) always lies between 0 and 2")
    return softmax(logits * base * np.log(n_context) * gate)


def entropy(weights: Floats) -> float:
    """How spread out the weights are, from 0 (all on one row) to 1 (equal on every row)."""
    p = weights[weights > 0]
    n = weights.shape[-1]
    if n <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(n))


def attention(
    queries: Floats, keys: Floats, values: Floats, *, scale: float = 1.0
) -> tuple[Floats, Floats]:
    """One attention step: compare each query with every key, then average the values.

    Returns the outputs and the attention weights, one row of weights per query.
    """
    logits = queries @ keys.T / np.sqrt(keys.shape[-1]) * scale
    weights = softmax(logits)
    return weights @ values, weights
