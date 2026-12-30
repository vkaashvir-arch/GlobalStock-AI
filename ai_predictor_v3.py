import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from ai_predictor_v2 import features


def evaluate(history):

    h = history.copy()

    if "Date" in h:
        h = h.sort_values("Date").drop_duplicates("Date")

    h = h.reset_index(drop=True)

    X, close = features(h)
    future = close.shift(-1)

    valid = X.notna().all(axis=1) & future.notna() & close.notna()

    X = X.loc[valid].reset_index(drop=True)
    y = (future.loc[valid] > close.loc[valid]).astype(int)
    y = y.reset_index(drop=True)

    if len(X) < 300:
        raise ValueError("Insufficient historical data.")

    cut = int(len(X) * 0.8)

    X_dev = X.iloc[:cut-1]
    y_dev = y.iloc[:cut-1]

    X_test = X.iloc[cut:]
    y_test = y.iloc[cut:]

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=0.1)
        ),

        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=5,
            l2_regularization=5,
            learning_rate=0.03,
            random_state=42
        )
    }

    cv = TimeSeriesSplit(n_splits=4, gap=1)

    results = {}

    for name, model in models.items():

        train_scores = []
        validation_scores = []
        baseline_scores = []

        for train, val in cv.split(X_dev):

            yt = y_dev.iloc[train]

            if yt.nunique() < 2:
                continue

            model.fit(X_dev.iloc[train], yt)

            train_scores.append(
                accuracy_score(
                    yt, model.predict(X_dev.iloc[train])
                )
            )

            validation_scores.append(
                accuracy_score(
                    y_dev.iloc[val],
                    model.predict(X_dev.iloc[val])
                )
            )

            baseline_scores.append(
                accuracy_score(
                    y_dev.iloc[val],
                    np.full(len(val), int(yt.mean() >= 0.5))
                )
            )

        if not validation_scores:
            continue

        results[name] = {
            "training": float(np.mean(train_scores)),
            "validation": float(np.mean(validation_scores)),
            "baseline": float(np.mean(baseline_scores))
        }

    if not results:
        raise ValueError("Not enough valid training data.")

    best = max(
        results,
        key=lambda k: results[k]["validation"]
                      - results[k]["baseline"]
    )

    model = models[best]
    model.fit(X_dev, y_dev)

    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)

    baseline = accuracy_score(
        y_test,
        np.full(len(y_test), int(y_dev.mean() >= 0.5))
    )

    gap = (
        results[best]["training"]
        - results[best]["validation"]
    )

    if gap > 0.10:
        diagnosis = "Possible overfitting"
    elif results[best]["validation"] <= results[best]["baseline"]:
        diagnosis = "Weak predictive signal"
    else:
        diagnosis = "Promising; further testing needed"

    return {
        "model": best,
        "accuracy": float(accuracy),
        "baseline": float(baseline),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, pred)
        ),
        "training": results[best]["training"],
        "validation": results[best]["validation"],
        "gap": float(gap),
        "diagnosis": diagnosis,
        "test_n": len(y_test),
        "details": results
    }
