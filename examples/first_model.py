"""Your first TabICLv2 model, next to XGBoost. Run it with: python examples/first_model.py

The question: can we tell a harmless breast tumor from a harmful one, using 30
measurements of its cells? The data comes with scikit-learn, so nothing is downloaded.
The first run downloads the TabICLv2 model file (about 100 MB) once.
"""

import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier
from xgboost import XGBClassifier

# 1. Load the data and keep 20% of the rows aside as the final exam.
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

# 2. TabICLv2: "fit" only stores the training rows. Nothing is trained.
device = "mps" if torch.backends.mps.is_available() else "cpu"
tabicl = TabICLClassifier(device=device)
tabicl.fit(X_train, y_train)
tabicl_right = (tabicl.predict(X_test) == y_test).sum()

# 3. XGBoost with its default settings: this one really trains trees.
xgboost = XGBClassifier()
xgboost.fit(X_train, y_train)
xgboost_right = (xgboost.predict(X_test) == y_test).sum()

# 4. Compare both with always guessing the most common answer.
always_guess = max((y_test == 0).sum(), (y_test == 1).sum())
print(f"Test rows:             {len(y_test)}")
print(f"TabICLv2 got right:    {tabicl_right} of {len(y_test)}")
print(f"XGBoost got right:     {xgboost_right} of {len(y_test)}")
print(f"Guessing would get:    {always_guess} of {len(y_test)}")
