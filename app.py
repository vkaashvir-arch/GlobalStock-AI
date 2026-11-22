import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(
    page_title="GlobalStock AI",
    page_icon="📈",
    layout="wide"
)

st.title("🌍 GlobalStock AI")
st.success("VERSION 3 - MULTI MARKET DASHBOARD")

st.info(
    "Educational research prototype. Predictions are experimental "
    "and should not be used alone for financial decisions."
)

# -----------------------------
# MARKET SELECTION
# -----------------------------
market = st.sidebar.selectbox(
    "🌎 Select Market",
    ["NIFTY 50", "S&P 500"]
)

if market == "NIFTY 50":
    ticker = "^NSEI"
    model_file = "nifty_v2_model.pkl"
    features_file = "nifty_v2_features.pkl"
    baseline = 50.51
    accuracy = 52.04

else:
    ticker = "^GSPC"
    model_file = "sp500_v2_model.pkl"
    features_file = "sp500_v2_features.pkl"
    baseline = 51.70
    accuracy = 50.50

st.subheader(f"AI-Based {market} Prediction Dashboard")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model(model_path, features_path):

    model = joblib.load(model_path)
    features = joblib.load(features_path)

    return model, features


# -----------------------------
# DOWNLOAD DATA
# -----------------------------
@st.cache_data(ttl=900)
def get_data(symbol):

    data = yf.download(
        symbol,
        period="5y",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("Market data could not be downloaded.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[~data.index.duplicated(keep="first")]

    return data.dropna()


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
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

    data["Price_vs_SMA20"] = (
        data["Close"] / data["SMA_20"] - 1
    )

    data["Price_vs_SMA50"] = (
        data["Close"] / data["SMA_50"] - 1
    )

    data["Price_vs_EMA20"] = (
        data["Close"] / data["EMA_20"] - 1
    )

    return data.replace([np.inf, -np.inf], np.nan)


# -----------------------------
# MAIN DASHBOARD
# -----------------------------
try:

    model, features = load_model(
        model_file,
        features_file
    )

    data = get_data(ticker)

    data = add_features(data)

    valid_data = data.dropna(subset=features)

    if valid_data.empty:
        st.error("Not enough valid data.")
        st.stop()

    latest = valid_data.iloc[[-1]]

    X = latest[features]

    prediction = int(model.predict(X)[0])

    probabilities = model.predict_proba(X)[0]

    class_position = list(model.classes_).index(prediction)

    score = probabilities[class_position] * 100

    # -----------------------------
    # STATUS
    # -----------------------------
    st.success(f"{market} AI model loaded successfully!")

    st.caption(
        f"Latest available data: {latest.index[0].date()}"
    )

    # -----------------------------
    # MAIN METRICS
    # -----------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            f"{market} Close",
            f"{latest['Close'].iloc[0]:,.2f}"
        )

    with col2:
        st.metric(
            "Estimated Direction",
            "UP ↑" if prediction == 1 else "DOWN ↓"
        )

    with col3:
        st.metric(
            "Model Score",
            f"{score:.1f}%"
        )

    st.caption(
        "Model Score is a raw Random Forest class score, "
        "not a calibrated probability or guarantee."
    )

    # -----------------------------
    # PRICE CHART
    # -----------------------------
    st.subheader(f"📊 {market} Price Chart")

    chart_data = data[["Close"]].tail(90)

    st.line_chart(chart_data)

    # -----------------------------
    # TECHNICAL INDICATORS
    # -----------------------------
    st.subheader("📉 Technical Indicators")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "RSI",
            round(float(latest["RSI"].iloc[0]), 2)
        )

    with col2:
        st.metric(
            "MACD",
            round(float(latest["MACD"].iloc[0]), 2)
        )

    with col3:
        st.metric(
            "Momentum",
            f"{float(latest['Momentum'].iloc[0]) * 100:.2f}%"
        )

    st.subheader("Moving Averages")

    st.write(
        "SMA 20:",
        round(float(latest["SMA_20"].iloc[0]), 2)
    )

    st.write(
        "SMA 50:",
        round(float(latest["SMA_50"].iloc[0]), 2)
    )

    st.write(
        "EMA 20:",
        round(float(latest["EMA_20"].iloc[0]), 2)
    )

    # -----------------------------
    # MODEL PERFORMANCE
    # -----------------------------
    st.subheader("🤖 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Walk-forward Accuracy",
            f"{accuracy:.2f}%"
        )

    with col2:
        st.metric(
            "Baseline Accuracy",
            f"{baseline:.2f}%"
        )

    st.caption(
        "Historical validation results. They do not guarantee "
        "future prediction accuracy."
    )

    # -----------------------------
    # FEATURES
    # -----------------------------
    with st.expander("View all model input features"):

        st.dataframe(
            X.T.rename(columns={X.index[0]: "Latest Value"})
        )

except Exception as e:

    st.error("The dashboard encountered an error.")

    st.code(str(e))


st.divider()

st.caption(
    "GlobalStock AI | Experimental educational project | "
    "Not financial advice."
)
