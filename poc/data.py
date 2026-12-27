"""Public datasets, reused from the XGBoost project when present and checked by SHA-256."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

GCS = "https://storage.googleapis.com"


@dataclass(frozen=True)
class Dataset:
    X: pd.DataFrame
    y: pd.Series


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    sha256: str

    def fetch(self, folders: tuple[Path, ...]) -> Path:
        for folder in folders:
            path = folder / self.name
            if path.exists():
                break
        else:
            folder = folders[0]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / self.name
            partial = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(self.url, partial)
            partial.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{path}: checksum {digest} does not match {self.sha256}")
        return path


CALIFORNIA = RemoteFile(
    "california_housing.npz",
    f"{GCS}/tensorflow/tf-keras-datasets/california_housing.npz",
    "1a2e3a52e0398de6463aebe6f4a8da34fb21fbb6b934cf88c3425e766f2a1a6f",
)
ADULT = (
    RemoteFile(
        "adult.data.csv",
        f"{GCS}/cloud-samples-data/ai-platform/census/data/adult.data.csv",
        "df25a4e32ed6f1bd4b3910d21a7bd661a09061eced7cb45555a519d9667cc87b",
    ),
    RemoteFile(
        "adult.test.csv",
        f"{GCS}/cloud-samples-data/ai-platform/census/data/adult.test.csv",
        "8d333150b660cd37ced023c2041b326c4ac66287a6c0336e4dd4b5ad7d39b8b9",
    ),
)


class DataSource(Protocol):
    """What experiments need. Tests can pass a small in-memory stand-in."""

    def california(self) -> Dataset: ...

    def adult(self) -> Dataset: ...

    def breast_cancer(self) -> Dataset: ...

    def wine(self) -> Dataset: ...

    def diabetes(self) -> Dataset: ...


class PublicData:
    """The real datasets. Looks in data/ here, then in the XGBoost project's data/."""

    def __init__(self, folder: Path) -> None:
        self._folders = (folder, folder.parent.parent / "xgboost" / "data")

    def california(self) -> Dataset:
        """20,640 California districts, 8 numeric features. Target in $100,000s."""
        names = [
            "longitude",
            "latitude",
            "age",
            "rooms",
            "bedrooms",
            "population",
            "households",
            "income",
        ]
        with np.load(CALIFORNIA.fetch(self._folders)) as d:
            return Dataset(
                pd.DataFrame(d["x"], columns=names), pd.Series(d["y"] / 1e5, name="value")
            )

    def adult(self) -> Dataset:
        """Census income. 6 numeric and 8 text features, some missing. Target: income > $50K."""
        names = [
            "age",
            "workclass",
            "fnlwgt",
            "education",
            "education_num",
            "marital",
            "occupation",
            "relationship",
            "race",
            "sex",
            "capital_gain",
            "capital_loss",
            "hours",
            "country",
            "y",
        ]
        X = pd.concat(
            [
                pd.read_csv(
                    f.fetch(self._folders), names=names, skipinitialspace=True, na_values="?"
                )
                for f in ADULT
            ],
            ignore_index=True,
        )
        y = (X.pop("y") == ">50K").astype(int)
        text = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
        return Dataset(X.astype({c: "category" for c in text}), y)

    def breast_cancer(self) -> Dataset:
        """569 tumors, 30 cell measurements. Target: 1 = benign."""
        d = load_breast_cancer(as_frame=True)
        return Dataset(d.data, d.target.astype(int))

    def wine(self) -> Dataset:
        """178 wines, 13 chemical measurements. Target: one of 3 cultivars."""
        d = load_wine(as_frame=True)
        return Dataset(d.data, d.target.astype(int))

    def diabetes(self) -> Dataset:
        """442 patients, 10 baseline measurements. Target: disease progression one year later."""
        d = load_diabetes(as_frame=True)
        return Dataset(d.data, d.target)
