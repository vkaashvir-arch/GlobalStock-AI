"""Experimental daily direction research. Not a trading signal."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def features(history):
    close = pd.to_numeric(history['Close'], errors='coerce')
    volume = pd.to_numeric(history.get('Volume', pd.Series(0, index=history.index)), errors='coerce')
    r = close.pct_change(fill_method=None)
    x = pd.DataFrame({'return_1': r, 'return_5': close.pct_change(5, fill_method=None),
                      'return_10': close.pct_change(10, fill_method=None),
                      'volatility_10': r.rolling(10).std(),
                      'trend_20': close / close.rolling(20).mean() - 1,
                      'volume_change': volume.pct_change(fill_method=None)})
    return x.replace([np.inf, -np.inf], np.nan), close


def evaluate(history):
    if 'Close' not in history or len(history) < 150:
        raise ValueError('Load at least 150 daily bars (for example, 2 years).')
    h = history.copy()
    if 'Date' in h:
        h = h.sort_values('Date').drop_duplicates('Date')
    h = h.reset_index(drop=True)
    x, close = features(h)
    next_close = close.shift(-1)
    valid = x.notna().all(axis=1) & close.notna() & next_close.notna()
    X = x.loc[valid]
    y = (next_close.loc[valid] > close.loc[valid]).astype(int)
    if len(X) < 100:
        raise ValueError('Not enough complete daily observations, including volume.')
    split = int(len(X) * .8)
    # Purge the last training observation: its label uses the next close.
    train_x, test_x = X.iloc[:split-1], X.iloc[split:]
    train_y, test_y = y.iloc[:split-1], y.iloc[split:]
    if train_y.nunique() < 2:
        raise ValueError('Training period needs both up and non-up sessions.')
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(train_x, train_y)
    accuracy = accuracy_score(test_y, model.predict(test_x))
    baseline = accuracy_score(test_y, np.full(len(test_y), int(train_y.mean() >= .5)))
    # Refit only after measuring held-out performance.
    model.fit(X, y)
    last = x.iloc[[-1]]
    if last.isna().any().any():
        raise ValueError('Latest bar has missing features.')
    probability = float(model.predict_proba(last)[0, 1])
    return {'accuracy': float(accuracy), 'baseline': float(baseline), 'test_n': len(test_y),
            'probability': probability, 'direction': 'Rise' if probability >= .5 else 'Fall or flat',
            'last_date': str(h['Date'].iloc[-1]) if 'Date' in h else 'last available bar'}
