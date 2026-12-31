"""Walk-forward test: will a stock beat SPY over the next 5 trading days?
  pip install yfinance pandas scikit-learn lightgbm
      python train_walkforward.py
"""
import numpy as np
import pandas as pd
import yfinance as yf
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TICKERS = """AAPL MSFT AMZN GOOGL META NVDA JPM BAC WFC GS V MA JNJ PFE MRK UNH
ABBV LLY XOM CVX COP PG KO PEP WMT COST HD MCD NKE DIS CMCSA VZ T INTC CSCO
ORCL IBM CAT BA GE""".split()
HORIZON = 5

data = yf.download(TICKERS + ["SPY", "^VIX"], start="2012-01-01", auto_adjust=True)
close, volume = data["Close"], data["Volume"]
close = close.dropna(subset=["SPY"])
volume = volume.reindex(close.index)
spy, vix = close["SPY"], close["^VIX"].ffill()

frames = []
for t in TICKERS:
    p = close[t]
    daily = p.pct_change(fill_method=None)
    f = pd.DataFrame(index=close.index)
    for n in (1, 5, 20):
        f[f"ret_{n}"] = p.pct_change(n, fill_method=None)
        f[f"rel_{n}"] = f[f"ret_{n}"] - spy.pct_change(n)
    f["volatility_20"] = daily.rolling(20).std()
    f["volume_ratio"] = volume[t] / volume[t].rolling(20).mean()
    f["vix"] = vix
    f["vix_change_5"] = vix.pct_change(5)
    future = p.shift(-HORIZON) / p - spy.shift(-HORIZON) / spy
    f["target"] = (future > 0).astype(float).where(future.notna())
    f["date"] = f.index
    f["ticker"] = t
    frames.append(f)

df = pd.concat(frames, ignore_index=True)
df = df.replace([np.inf, -np.inf], np.nan).dropna()
features = [c for c in df.columns if c not in ("target", "date", "ticker")]
dates = np.sort(df["date"].unique())

models = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
    "lightgbm": lambda: LGBMClassifier(n_estimators=200, learning_rate=0.01, max_depth=3,
                                       num_leaves=7, min_child_samples=500, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8,
                                       reg_lambda=10, random_state=42, verbose=-1),
}

results = []
splitter = TimeSeriesSplit(n_splits=5, gap=HORIZON)  # split by date, not by row
for fold, (tr, te) in enumerate(splitter.split(dates), 1):
    train, test = df[df["date"].isin(dates[tr])], df[df["date"].isin(dates[te])]
    majority = train["target"].mode()[0]
    for name, build in models.items():
        model = build().fit(train[features], train["target"])
        prob = model.predict_proba(test[features])[:, 1]
        pred = (prob > 0.5).astype(float)
        for group, mask in (("all", np.ones(len(test), bool)),
                            ("AAPL", (test["ticker"] == "AAPL").to_numpy())):
            y = test["target"].to_numpy()[mask]
            results.append({
                "model": name, "group": group, "fold": fold,
                "accuracy": accuracy_score(y, pred[mask]),
                "baseline": (y == majority).mean(),
                "balanced": balanced_accuracy_score(y, pred[mask]),
                "auc": roc_auc_score(y, prob[mask]),
            })

res = pd.DataFrame(results)
print(res.round(3).to_string(index=False))
print("\nAverage across folds")
print(res.groupby(["model", "group"])[["accuracy", "baseline", "balanced", "auc"]].mean().round(3))
