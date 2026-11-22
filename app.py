import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
from pathlib import Path

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(
    page_title="GlobalStock AI",
    page_icon="📈",
    layout="wide"
)

st.title("🌍 GlobalStock AI")
st.success("VERSION 4 - MULTI MARKET DASHBOARD + PREDICTION HISTORY")

st.info(
    "Educational research prototype. Predictions are experimental "
    "and should not be used alone for financial decisions."
)

# -----------------------------
# PREDICTION HISTORY SETTINGS
# -----------------------------
HISTORY_FILE = Path("prediction_history.csv")
HISTORY_COLUMNS = [
    "Date", "Market", "Horizon", "Predicted", "Actual", "Correct"
]
HORIZON = "1-day"


# -----------------------------
# HISTORY FUNCTIONS
# -----------------------------
def load_history():
    """Load prediction history, or create an empty history table."""
    if not HISTORY_FILE.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    history = pd.read_csv(HISTORY_FILE)

    # Add any missing columns so older CSV files remain compatible.
    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = ""

    return history[HISTORY_COLUMNS].fillna("")


def save_history(history):
    """Save the history table to the app's local CSV file."""
    history = history.reindex(columns=HISTORY_COLUMNS)
    history.to_csv(HISTORY_FILE, index=False)


def save_prediction(date, market_name, predicted):
    """Record one prediction and prevent duplicate records."""
    history = load_history()
    date_text = str(date)
    predicted_text = "UP" if int(predicted) == 1 else "DOWN"

    duplicate = history[
        (history["Date"].astype(str) == date_text)
        & (history["Market"].astype(str) == str(market_name))
        & (history["Horizon"].astype(str) == HORIZON)
    ]

    if not duplicate.empty:
        return False

    new_record = pd.DataFrame([{
        "Date": date_text,
        "Market": str(market_name),
        "Horizon": HORIZON,
        "Predicted": predicted_text,
        "Actual": "",
        "Correct": ""
    }])

    history = pd.concat([history, new_record], ignore_index=True)
    save_history(history)
    return True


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
# DOWNLOAD DASHBOARD DATA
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
# DOWNLOAD HISTORY EVALUATION DATA
# -----------------------------
@st.cache_data(ttl=900)
def get_evaluation_data(symbol):
    data = yf.download(
        symbol,
        period="max",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            f"Could not download evaluation data for {symbol}."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[~data.index.duplicated(keep="first")]
    return data.dropna(subset=["Close"])


# -----------------------------
# EVALUATE COMPLETED PREDICTIONS
# -----------------------------
def evaluate_predictions(history):
    """Compare pending predictions with the next available trading close."""
    if history.empty:
        return history

    ticker_by_market = {
        "NIFTY 50": "^NSEI",
        "S&P 500": "^GSPC"
    }

    for market_name, symbol in ticker_by_market.items():
        market_rows = history[
            (history["Market"].astype(str) == market_name)
            & (history["Horizon"].astype(str) == HORIZON)
        ]

        pending_indices = [
            idx for idx in market_rows.index
            if str(history.at[idx, "Actual"]).strip() == ""
            or pd.isna(history.at[idx, "Actual"])
        ]

        if not pending_indices:
            continue

        try:
            market_data = get_evaluation_data(symbol)
            trading_dates = [date.strftime("%Y-%m-%d")
                             for date in pd.to_datetime(market_data.index)]
            closing_prices = market_data["Close"].astype(float).to_numpy()

            date_to_position = {
                date_text: position
                for position, date_text in enumerate(trading_dates)
            }

            for idx in pending_indices:
                prediction_date = str(history.at[idx, "Date"])[:10]

                if prediction_date not in date_to_position:
                    continue

                position = date_to_position[prediction_date]

                # Wait until the next trading session is available.
                if position + 1 >= len(closing_prices):
                    continue

                actual = (
                    "UP"
                    if closing_prices[position + 1] > closing_prices[position]
                    else "DOWN"
                )

                predicted = str(history.at[idx, "Predicted"]).upper()
                history.at[idx, "Actual"] = actual
                history.at[idx, "Correct"] = (
                    "Yes" if predicted == actual else "No"
                )

        except Exception as error:
            # Leave records pending if data cannot be downloaded.
            st.warning(
                f"Could not evaluate {market_name} history right now: "
                f"{error}"
            )

    return history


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

    data["Price_vs_SMA20"] = data["Close"] / data["SMA_20"] - 1
    data["Price_vs_SMA50"] = data["Close"] / data["SMA_50"] - 1
    data["Price_vs_EMA20"] = data["Close"] / data["EMA_20"] - 1

    return data.replace([np.inf, -np.inf], np.nan)


# -----------------------------
# MAIN DASHBOARD
# -----------------------------
try:
    model, features = load_model(model_file, features_file)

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
    # RECORD PREDICTION
    # -----------------------------
    prediction_date = latest.index[0].strftime("%Y-%m-%d")

    if st.button("📝 Record This Prediction"):
        was_saved = save_prediction(
            prediction_date,
            market,
            prediction
        )

        if was_saved:
            st.success("Prediction recorded in history!")
        else:
            st.info(
                "A prediction for this market and date is already recorded."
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

except Exception as error:
    st.error("The dashboard encountered an error.")
    st.exception(error)


# -----------------------------
# GLOBAL PREDICTION HISTORY
# -----------------------------
st.divider()
st.subheader("📚 Global Prediction History")

try:
    history = load_history()
    history = evaluate_predictions(history)
    save_history(history)

    if history.empty:
        st.info(
            "No predictions recorded yet. Use the "
            "'Record This Prediction' button above."
        )
    else:
        st.dataframe(history, use_container_width=True)

        completed = history[
            history["Correct"].astype(str).isin(["Yes", "No"])
        ]

        total_predictions = len(history)
        completed_predictions = len(completed)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Recorded Predictions", total_predictions)

        with col2:
            st.metric("Evaluated Predictions", completed_predictions)

        with col3:
            if completed_predictions > 0:
                correct_count = (
                    completed["Correct"].astype(str) == "Yes"
                ).sum()
                tracked_accuracy = (
                    correct_count / completed_predictions
                ) * 100
                st.metric(
                    "Tracked Accuracy",
                    f"{tracked_accuracy:.1f}%"
                )
            else:
                st.metric("Tracked Accuracy", "Not available yet")

        csv_data = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

except Exception as error:
    st.error("Could not load or update prediction history.")
    st.exception(error)


# -----------------------------
# FOOTER
# -----------------------------
st.divider()
st.caption(
    "GlobalStock AI | Experimental educational project | "
    "Not financial advice."
)
