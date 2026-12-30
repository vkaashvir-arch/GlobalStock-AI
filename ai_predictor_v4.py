import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def build_features(history):
    df = history.copy()

    close = df["Close"].astype(float)
    returns = close.pct_change()

    X = pd.DataFrame(index=df.index)

    X["return_1"] = returns
    X["return_5"] = close.pct_change(5)
    X["return_10"] = close.pct_change(10)

    X["volatility_10"] = returns.rolling(10).std()
    X["volatility_20"] = returns.rolling(20).std()

    X["trend_20"] = close / close.rolling(20).mean() - 1

    future = close.shift(-1)
    y = (future > close).astype(int)

    valid = (
        X.notna().all(axis=1)
        & future.notna()
        & np.isfinite(X).all(axis=1)
    )

    return X.loc[valid], y.loc[valid]


def create_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=0.01,
            max_iter=2000,
            random_state=42
        ))
    ])


def evaluate_v4(history):
    X, y = build_features(history)

    if len(X) < 150:
        return {"error": "Insufficient historical data"}

    split = int(len(X) * 0.8)

    X_dev = X.iloc[:split - 1]
    y_dev = y.iloc[:split - 1]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    cv = TimeSeriesSplit(n_splits=4, gap=1)

    scores = []

    for train_idx, val_idx in cv.split(X_dev):
        model = create_model()

        model.fit(
            X_dev.iloc[train_idx],
            y_dev.iloc[train_idx]
        )

        pred = model.predict(X_dev.iloc[val_idx])

        scores.append(accuracy_score(
            y_dev.iloc[val_idx], pred
        ))

    model = create_model()
    model.fit(X_dev, y_dev)

    test_pred = model.predict(X_test)

    majority = int(y_dev.mean() >= 0.5)
    baseline = np.full(len(y_test), majority)

    return {
        "model": model,
        "validation_accuracy": float(np.mean(scores)),
        "fold_scores": scores,
        "training_accuracy": accuracy_score(
            y_dev, model.predict(X_dev)
        ),
        "test_accuracy": accuracy_score(
            y_test, test_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, test_pred
        ),
        "baseline_accuracy": accuracy_score(
            y_test, baseline
        )
    }
