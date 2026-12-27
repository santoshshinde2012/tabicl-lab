"""The from-scratch three-stage picture and the attention math."""

import numpy as np
import pytest

from poc.experiments.qassmax import needle_logits
from poc.icl import HOUSES, NEW_HOUSE, PRICES, entropy, in_context_predict, softmax
from poc.icl.attention import query_aware_scaled_softmax, scaled_softmax
from poc.icl.stages import column_embedding, grouped_cells, row_aggregation, standardize


def test_softmax_weights_are_positive_and_sum_to_one():
    w = softmax(np.array([1.0, 2.0, 3.0, -5.0]))
    assert np.all(w > 0)
    assert w.sum() == pytest.approx(1.0)
    assert np.argmax(w) == 2


def test_softmax_is_stable_for_large_scores():
    w = softmax(np.array([1000.0, 1001.0]))
    assert np.isfinite(w).all()
    assert w.sum() == pytest.approx(1.0)


def test_log_n_scaling_sharpens_attention_as_context_grows():
    plain, scaled = [], []
    for n in (10, 100, 1000, 10000):
        logits = np.mean([needle_logits(n, s) for s in range(5)], axis=0)[:n]
        plain.append(np.mean([softmax(needle_logits(n, s))[0] for s in range(5)]))
        scaled.append(np.mean([scaled_softmax(needle_logits(n, s), n)[0] for s in range(5)]))
        assert len(logits) == n
    assert plain[0] > plain[-1]
    assert plain[-1] < 0.01
    assert min(scaled) > 0.9


def test_entropy_is_zero_for_one_hot_and_one_for_uniform():
    assert entropy(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0)
    assert entropy(np.full(7, 1 / 7)) == pytest.approx(1.0)


def test_query_aware_gate_must_be_between_zero_and_two():
    with pytest.raises(ValueError):
        query_aware_scaled_softmax(np.array([1.0, 0.0]), 100, base=1.0, gate=2.0)
    w = query_aware_scaled_softmax(np.array([1.0, 0.0]), 100, base=1.0, gate=1.0)
    assert w == pytest.approx(scaled_softmax(np.array([1.0, 0.0]), 100))


def test_repeated_feature_grouping_uses_shifts_0_1_3():
    table = np.arange(12, dtype=float).reshape(2, 6)
    groups = grouped_cells(table)
    assert groups.shape == (2, 6, 3)
    assert groups[0, 4].tolist() == [table[0, 4], table[0, 5], table[0, 1]]


def test_standardize_uses_training_statistics():
    z, other = standardize(HOUSES, NEW_HOUSE[None])
    assert z.mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-12)
    assert other.shape == (1, 3)


def test_three_stages_produce_expected_shapes():
    (z,) = standardize(HOUSES)
    cells = column_embedding(z, PRICES)
    assert cells.shape == (6, 3, 4)
    rows, weights = row_aggregation(cells)
    assert rows.shape == (6, 16)
    assert weights.shape == (6, 4, 3)


def test_target_aware_embedding_changes_only_training_cells():
    (z,) = standardize(HOUSES)
    without = column_embedding(z)
    with_target = column_embedding(z, PRICES)
    assert np.array_equal(without[..., :3], with_target[..., :3])
    assert not np.array_equal(without[..., 3], with_target[..., 3])


def test_in_context_prediction_is_a_weighted_average_of_prices():
    trace = in_context_predict(HOUSES, PRICES, NEW_HOUSE[None])
    assert trace.weights.sum() == pytest.approx(1.0)
    assert trace.prediction == pytest.approx(float(trace.weights @ PRICES))
    assert PRICES.min() <= trace.prediction <= PRICES.max()
    # the new house is large, so the three large houses get most of the weight
    assert trace.weights[3:].sum() > 0.8
