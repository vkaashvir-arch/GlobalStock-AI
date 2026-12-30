"""Market direction model: will the price be higher `horizon` trading days from now?"""
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(ticker, period="10y"):
    df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data for ticker '{ticker}'")
    df.index = df.index.tz_localize(None).normalize()
    # Drop today's bar: it may still be incomplete
    return df[df.index < pd.Timestamp(date.today())]


def build_features(ticker, horizon):
    df = load(ticker)
    close, ret = df["Close"], df["Close"].pct_change()
    X = pd.DataFrame(index=df.index)

    for n in (1, 5, 10, 20, 60):
        X[f"ret_{n}"] = close.pct_change(n)
    for n in (10, 50, 200):
        X[f"sma_{n}"] = close / close.rolling(n).mean() - 1
    for n in (10, 60):
        X[f"vol_{n}"] = ret.rolling(n).std()

    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = -delta.clip(upper=0).rolling(14).mean()
    X["rsi"] = 100 * up / (up + down)
    X["range"] = (df["High"] - df["Low"]) / close
    X["volume"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # US market context, lagged one day so non-US tickers can't see the future
    spx = load("^GSPC")["Close"]
    vix = load("^VIX")["Close"]
    market = pd.DataFrame({
        "spx_ret_1": spx.pct_change(),
        "spx_ret_5": spx.pct_change(5),
        "vix": vix,
        "vix_chg_5": vix.pct_change(5),
    }).shift(1)
    X = X.join(market.reindex(X.index, method="ffill"))
    X = X.replace([np.inf, -np.inf], np.nan).iloc[200:]

    future = close.shift(-horizon) / close - 1
    y = (future > 0).astype(float).where(future.notna()).reindex(X.index)
    return X, y


def candidates():
    return {
        "logistic": make_pipeline(
            SimpleImputer(), StandardScaler(),
            LogisticRegression(C=0.05, max_iter=2000)),
        "random_forest": make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(n_estimators=300, max_depth=4,
                                   min_samples_leaf=50, random_state=42, n_jobs=-1)),
    }


def train_and_evaluate(ticker="^GSPC", horizon=5, test_days=252):
    X, y = build_features(ticker, horizon)
    known = y.notna()
    X_known, y_known = X[known], y[known].astype(int)

    if len(X_known) < 1000:
        raise ValueError("Not enough history for this ticker (need about 5+ years)")

    # Final year is kept untouched; the gap stops labels leaking across the split
    X_dev, y_dev = X_known.iloc[:-test_days - horizon], y_known.iloc[:-test_days - horizon]
    X_test, y_test = X_known.iloc[-test_days:], y_known.iloc[-test_days:]

    # Pick the model using walk-forward validation on older data only
    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    scores = {}
    for name, model in candidates().items():
        aucs = []
        for tr, va in cv.split(X_dev):
            model.fit(X_dev.iloc[tr], y_dev.iloc[tr])
            prob = model.predict_proba(X_dev.iloc[va])[:, 1]
            aucs.append(roc_auc_score(y_dev.iloc[va], prob))
        scores[name] = float(np.mean(aucs))
    best = max(scores, key=scores.get)

    model = candidates()[best].fit(X_dev, y_dev)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob > 0.5).astype(int)
    majority = int(y_dev.mean() > 0.5)

    metrics = {
        "model": best,
        "accuracy": accuracy_score(y_test, pred),
        "baseline_accuracy": accuracy_score(y_test, np.full(len(y_test), majority)),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "auc": roc_auc_score(y_test, prob),
    }

    # Refit on all labelled data for the live prediction
    final = candidates()[best].fit(X_known, y_known)
    metrics["prob_up"] = float(final.predict_proba(X.iloc[[-1]])[0, 1])
    metrics["as_of"] = X.index[-1].date()
    return metrics


def render():
    import streamlit as st

    st.subheader("Market direction predictor")
    ticker = st.text_input("Ticker (Yahoo Finance symbol)", "^GSPC")
    horizon = st.selectbox("Days ahead (trading days)", [1, 5, 10, 20], index=1)

    if st.button("Train and check accuracy"):
        try:
            with st.spinner("Training..."):
                m = train_and_evaluate(ticker.strip(), horizon)
        except Exception as e:
            st.error(str(e))
            return
        st.metric("Test accuracy (last ~1 year)", f"{m['accuracy']:.1%}",
                  f"{(m['accuracy'] - m['baseline_accuracy']) * 100:+.1f} pts vs baseline")
        st.write(f"Baseline: {m['baseline_accuracy']:.1%} | "
                 f"Balanced accuracy: {m['balanced_accuracy']:.1%} | "
                 f"AUC: {m['auc']:.3f} | Model: {m['model']}")
        st.metric(f"Chance of rise, from {m['as_of']} close", f"{m['prob_up']:.0%}")
        st.caption("Experimental. Not financial advice.")


if __name__ == "__main__":
    render()
