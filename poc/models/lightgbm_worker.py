"""Runs LightGBM in its own process.

On macOS, PyTorch and LightGBM load two different copies of the OpenMP runtime. Once
PyTorch is loaded, training LightGBM in the same process crashes it. A fresh process
that never imports PyTorch avoids the clash, and keeps LightGBM's own thread settings.

Usage: python -m poc.models.lightgbm_worker input.pickle output.pickle
"""

import pickle
import sys
import warnings

import lightgbm as lgb
import numpy as np


def main(source: str, target: str) -> None:
    with open(source, "rb") as f:
        job = pickle.load(f)
    cls = lgb.LGBMRegressor if job["regression"] else lgb.LGBMClassifier
    model = cls(random_state=job["seed"], n_jobs=job["threads"], verbose=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(job["X"], job["y"])
        if job["regression"]:
            prediction = np.asarray(model.predict(job["X_test"]), dtype=float)
        else:
            prediction = np.asarray(model.predict_proba(job["X_test"]))
    with open(target, "wb") as f:
        pickle.dump(prediction, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
