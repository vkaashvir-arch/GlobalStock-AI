import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit


def features(history):
    c = pd.to_numeric(history["Close"], errors="coerce")
    r = c.pct_change(fill_method=None)

    x = pd.DataFrame(index=history.index)

    for n in [1, 2, 3, 5, 10, 20, 60]:
        x[f"return_{n}"] = c.pct_change(n, fill_method=None)

    for n in [5, 10, 20, 50, 100]:
        x[f"trend_{n}"] = c / c.rolling(n).mean() - 1
        x[f"volatility_{n}"] = r.rolling(n).std()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()

    x["rsi"] = 100 - 100 / (1 + gain / (loss + 1e-10))

    if "Volume" in history:
        v = pd.to_numeric(history["Volume"], errors="coerce")
        x["volume_ratio"] = v / (v.rolling(20).mean() + 1e-10)

    return x.replace([np.inf, -np.inf], np.nan), c


def evaluate(history):
    h = history.copy()

    if "Date" in h:
        h = h.sort_values("Date").drop_duplicates("Date")

    h = h.reset_index(drop=True)
    x, close = features(h)
    future = close.shift(-1)

    valid = x.notna().all(axis=1) & close.notna() & future.notna()

    X = x.loc[valid].reset_index(drop=True)
    y = (future.loc[valid] > close.loc[valid]).astype(int)
    y = y.reset_index(drop=True)

    if len(X) < 300:
        raise ValueError("At least 300 complete observations required.")

    # Reserve final 20% for a separate evaluation.
    cut = int(len(X) * 0.8)
    X_dev, y_dev = X.iloc[:cut-1], y.iloc[:cut-1]

    models = {
        "Logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_leaf_nodes=7,
            learning_rate=0.05,
            random_state=42
        )
    }

    results = {}
    cv = TimeSeriesSplit(n_splits=4, gap=1)

    for name, model in models.items():
        scores = []

        for train, val in cv.split(X_dev):
            model.fit(X_dev.iloc[train], y_dev.iloc[train])

            pred = model.predict(X_dev.iloc[val])
            scores.append(
                accuracy_score(y_dev.iloc[val], pred)
            )

        results[name] = float(np.mean(scores))

    best = max(results, key=results.get)
    model = models[best]
    model.fit(X_dev, y_dev)

    X_test, y_test = X.iloc[cut:], y.iloc[cut:]
    accuracy = accuracy_score(y_test, model.predict(X_test))

    majority = int(y_dev.mean() >= 0.5)
    baseline = accuracy_score(
        y_test, np.full(len(y_test), majority)
    )

    return {
        "accuracy": float(accuracy),
        "baseline": float(baseline),
        "test_n": len(y_test),
        "model": best,
        "cv_scores": results
    }
