"""Price a new house by looking at six sold houses. Run it with: python examples/by_hand.py

This uses our small picture of TabICLv2 from poc/icl, so you can open the code and
see where each printed number comes from. At the end it asks the real TabICLv2 too.
"""

import numpy as np

from poc.icl import HOUSES, NEW_HOUSE, PRICES
from poc.icl.attention import entropy, softmax
from poc.icl.stages import column_embedding, in_context_predict, row_aggregation, standardize

np.set_printoptions(precision=2, suppress=True, sign=" ")

print("Six sold houses (area m², rooms, age) and their prices:")
for house, price in zip(HOUSES, PRICES, strict=True):
    print(f"   {house}  ->  {price:g}")
print(f"New house: {NEW_HOUSE}")

trace = in_context_predict(HOUSES, PRICES, NEW_HOUSE[None])

print("\nStage 1. Column-wise embedding: each cell becomes 4 numbers.")
print("The new house, one row per feature:")
print(trace.test_cells[0])

print("\nStage 2. Row-wise aggregation: each row becomes one vector of 16 numbers.")
print("The new house:")
print(trace.test_rows[0])

(z_train,) = standardize(HOUSES)
keys, _ = row_aggregation(column_embedding(z_train))
similarity = trace.test_rows @ keys.T / np.sqrt(keys.shape[1])
print("\nStage 3. In-context attention: compare the new house with each sold house.")
print("Similarity scores: ", similarity[0])
print("Weights (softmax): ", trace.weights)
print("Prices:            ", PRICES)
blend = " + ".join(f"{w:.3f}×{p:g}" for w, p in zip(trace.weights, PRICES, strict=True))
print(f"Prediction = {blend}")
print(f"           = {trace.prediction:.2f}")

print("\nWhy attention is scaled by log(n) on big tables:")
print("rows | standard softmax: weight on the match | scaled by log(n)")
from poc.experiments.qassmax import needle_logits  # noqa: E402

for n in (10, 100, 1000, 10000):
    logits = needle_logits(n, seed=0)
    plain = softmax(logits)
    scaled = softmax(logits * np.log(n))
    print(
        f"{n:5d} | {plain[0]:.3f} (spread {entropy(plain):.2f})"
        f"                  | {scaled[0]:.3f} (spread {entropy(scaled):.2f})"
    )

try:
    import pandas as pd

    from poc.models import TabICL

    real = TabICL("regression", 42, 4).fit_predict(
        pd.DataFrame(HOUSES), pd.Series(PRICES), pd.DataFrame(NEW_HOUSE[None])
    )
    print(f"\nThe real TabICLv2 predicts {real[0]:.2f} for the new house.")
except ImportError:
    pass
