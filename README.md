# GlobalStock-AI
AI-based stock market prediction dashboard
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib

st.set_page_config(
page_title="GlobalStock AI",
page_icon="📈",
layout="wide"
)

st.title("🌍 GlobalStock AI")
st.subheader("AI-Based NIFTY 50 Prediction Dashboard")

st.info("Educational research prototype. Predictions are uncertain.")

Load trained model

@st.cache_resource
def load_model():
model = joblib.load("nifty_v2_model.pkl")
features = joblib.load("nifty_v2_features.pkl")
return model, features

Download latest available daily data

@st.cache_data(ttl=900)
def get_data():
data = yf.download(
"^NSEI",
period="1y",
auto_adjust=True,
progress=False
)

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data[~data.index.duplicated(keep="first")]
return data.dropna()

Calculate model features

def add_features(data):
data = data.copy()

data["SMA_20"] = data["Close"].rolling(20).mean()
data["SMA_50"] = data["Close"].rolling(50).mean()
data["EMA_20"] = data["Close"].ewm(span=20).mean()

data["Daily_Return"] = data["Close"].pct_change()

delta = data["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)
data["RSI"] = 100 - (100 / (1 + rs))

ema12 = data["Close"].ewm(span=12).mean()
ema26 = data["Close"].ewm(span=26).mean()

data["MACD"] = ema12 - ema26
data["Volatility"] = data["Daily_Return"].rolling(20).std()
data["Price_Change"] = data["Close"].pct_change(5)
data["Momentum"] = data["Close"].pct_change(10)

data["Price_vs_SMA20"] = data["Close"] / data["SMA_20"] - 1
data["Price_vs_SMA50"] = data["Close"] / data["SMA_50"] - 1
data["Price_vs_EMA20"] = data["Close"] / data["EMA_20"] - 1

return data.replace([np.inf, -np.inf], np.nan)

Main dashboard

try:
model, features = load_model()

data = get_data()
data = add_features(data)

latest = data.dropna(subset=features).iloc[[-1]]
X = latest[features]

prediction = int(model.predict(X)[0])
probabilities = model.predict_proba(X)[0]

class_position = list(model.classes_).index(prediction)
score = probabilities[class_position] * 100

st.success("AI model loaded successfully!")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "NIFTY 50 Close",
        f"{latest['Close'].iloc[0]:,.2f}"
    )

with col2:
    st.metric(
        "Estimated Direction",
        "UP" if prediction == 1 else "DOWN"
    )

with col3:
    st.metric(
        "Model Score",
        f"{score:.1f}%"
    )

st.caption(
    f"Latest data date: {latest.index[0].date()}"
)

st.subheader("Technical Indicators")

st.write("RSI:", round(float(latest["RSI"].iloc[0]), 2))
st.write("MACD:", round(float(latest["MACD"].iloc[0]), 2))

st.write(
    "Momentum:",
    round(float(latest["Momentum"].iloc[0]) * 100, 2),
    "%"
)

st.subheader("Model Performance")

st.metric("Walk-forward accuracy", "52.04%")
st.metric("Baseline accuracy", "50.51%")

except Exception as e:
st.error(f"Something went wrong: {e}")

st.caption(
"Experimental predictions only. Model scores are not "
"calibrated probabilities and are not financial advice."
)
