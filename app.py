import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="GlobalStock AI V5", page_icon="📈", layout="wide")
st.title("🌍 GlobalStock AI — V5 Multi-Asset Research Dashboard")
st.info(
    "Educational research prototype only. Outputs are experimental and uncertain, "
    "not calibrated probabilities, investment advice, or tools for real-money trading."
)

GITHUB_RELEASE_API = (
    "https://api.github.com/repos/vkaashvir-arch/GlobalStock-AI-Models/"
  "releases/tags/v5.0-models"

)
MODEL_ASSET_NAME = "models_v5.1.zip"
CACHE_DIR = Path("/tmp/globalstock_ai_v5")
ZIP_PATH = CACHE_DIR / MODEL_ASSET_NAME

ASSETS = {
    "India": {
        "Reliance Industries": "RELIANCE.NS", "TCS": "TCS.NS",
        "Infosys": "INFY.NS", "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS", "State Bank of India": "SBIN.NS",
        "ITC": "ITC.NS", "Tata Motors Passenger Vehicles": "TMPV.NS",
        "Tata Motors Commercial Vehicles": "TMCV.NS", "Bharti Airtel": "BHARTIARTL.NS",
        "Larsen & Toubro": "LT.NS", "Wipro": "WIPRO.NS",
        "Axis Bank": "AXISBANK.NS", "Maruti Suzuki": "MARUTI.NS",
        "Sun Pharma": "SUNPHARMA.NS", "Tata Steel": "TATASTEEL.NS",
        "Hindustan Unilever": "HINDUNILVR.NS", "Bajaj Finance": "BAJFINANCE.NS",
        "Asian Paints": "ASIANPAINT.NS", "Kotak Mahindra Bank": "KOTAKBANK.NS",
        "ONGC": "ONGC.NS",
    },
    "United States": {
        "Apple": "AAPL", "Microsoft": "MSFT", "Amazon": "AMZN",
        "Alphabet": "GOOGL", "NVIDIA": "NVDA", "Tesla": "TSLA",
        "Meta": "META", "Walmart": "WMT", "JPMorgan Chase": "JPM", "AMD": "AMD",
    },
    "Other": {"NIFTY 50": "^NSEI", "S&P 500": "^GSPC", "Gold Futures": "GC=F"},
}

FEATURES_DEFAULT = [
    "Daily_Return", "RSI", "MACD", "Volatility", "Price_Change",
    "Momentum", "Price_vs_SMA20", "Price_vs_SMA50", "Price_vs_EMA20"
]
HISTORY_FILE = Path("v5_prediction_history.csv")
HISTORY_COLS = [
    "Date", "Asset", "Ticker", "Horizon",
    "Predicted_Class", "Actual_Class", "Correct"
]


@st.cache_resource(show_spinner="Downloading the V5 model package from GitHub...")
def get_model_zip():
    """Find and download the ZIP through GitHub's Releases API."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 1000:
        try:
            with zipfile.ZipFile(ZIP_PATH) as archive:
                pkl_count = sum(name.lower().endswith(".pkl") for name in archive.namelist())
                if pkl_count >= 68:
                    return str(ZIP_PATH)
        except zipfile.BadZipFile:
            ZIP_PATH.unlink(missing_ok=True)

    api_request = urllib.request.Request(
        GITHUB_RELEASE_API,
        headers={
            "User-Agent": "GlobalStock-AI-Streamlit",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(api_request, timeout=30) as response:
            release = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            "Could not read GitHub release metadata. Check that the repository "
            "is public and release tag 'v5.0-models' exists. GitHub response: "
            + str(exc)
        ) from exc

    assets = release.get("assets", [])
    asset = next(
        (item for item in assets if item.get("name") == MODEL_ASSET_NAME),
        None,
    )
    if asset is None:
        available = ", ".join(item.get("name", "(unnamed)") for item in assets)
        raise FileNotFoundError(
            f"Release found, but '{MODEL_ASSET_NAME}' was not listed. "
            f"GitHub assets: {available or 'none'}."
        )

    download_url = asset.get("browser_download_url")
    if not download_url:
        raise RuntimeError("GitHub did not provide a download URL for the ZIP asset.")

    download_request = urllib.request.Request(
        download_url,
        headers={"User-Agent": "GlobalStock-AI-Streamlit"},
    )
    try:
        with urllib.request.urlopen(download_request, timeout=120) as response:
            content = response.read()
    except Exception as exc:
        raise RuntimeError(
            "GitHub found the release asset, but downloading it failed: " + str(exc)
        ) from exc

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            bad_member = archive.testzip()
            pkl_count = sum(name.lower().endswith(".pkl") for name in archive.namelist())
            if bad_member is not None:
                raise ValueError(f"ZIP integrity check failed at: {bad_member}")
            if pkl_count < 68:
                raise ValueError(f"Expected at least 68 model files; found {pkl_count}.")
    except zipfile.BadZipFile as exc:
        raise ValueError(
            "GitHub returned a file that is not a valid ZIP archive. "
            "Check the release asset."
        ) from exc

    temp_path = ZIP_PATH.with_suffix(".download")
    temp_path.write_bytes(content)
    temp_path.replace(ZIP_PATH)
    return str(ZIP_PATH)


@st.cache_resource(show_spinner="Loading the selected model...")
def load_model(zip_path, filename):
    with zipfile.ZipFile(zip_path) as archive:
        matches = [n for n in archive.namelist() if Path(n).name == filename]
        if not matches:
            raise FileNotFoundError(f"{filename} is missing from models_v5.zip.")
        package = joblib.load(io.BytesIO(archive.read(matches[0])))
    if not isinstance(package, dict) or "model" not in package:
        raise ValueError("Unexpected model file format.")
    return package["model"], list(package.get("features", FEATURES_DEFAULT))


@st.cache_data(ttl=900, show_spinner="Downloading recent market data...")
def get_data(ticker):
    data = yf.download(
        ticker, period="5y", interval="1d", auto_adjust=True,
        progress=False, threads=False
    )
    if data.empty:
        raise ValueError(f"No market data returned for {ticker}.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Close" not in data.columns:
        raise ValueError("Downloaded data has no Close column.")
    return data[~data.index.duplicated(keep="first")].sort_index().dropna(subset=["Close"])


def add_features(data):
    d = data.copy()
    d["SMA_20"] = d["Close"].rolling(20).mean()
    d["SMA_50"] = d["Close"].rolling(50).mean()
    d["EMA_20"] = d["Close"].ewm(span=20).mean()
    d["Daily_Return"] = d["Close"].pct_change()
    delta = d["Close"].diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain, avg_loss = gain.rolling(14).mean(), loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d["MACD"] = d["Close"].ewm(span=12).mean() - d["Close"].ewm(span=26).mean()
    d["Volatility"] = d["Daily_Return"].rolling(20).std()
    d["Price_Change"] = d["Close"].pct_change(5)
    d["Momentum"] = d["Close"].pct_change(10)
    d["Price_vs_SMA20"] = d["Close"] / d["SMA_20"] - 1
    d["Price_vs_SMA50"] = d["Close"] / d["SMA_50"] - 1
    d["Price_vs_EMA20"] = d["Close"] / d["EMA_20"] - 1
    return d.replace([np.inf, -np.inf], np.nan)


def load_history():
    if not HISTORY_FILE.exists():
        return pd.DataFrame(columns=HISTORY_COLS)
    h = pd.read_csv(HISTORY_FILE)
    for c in HISTORY_COLS:
        if c not in h.columns:
            h[c] = ""
    return h[HISTORY_COLS].fillna("")


def save_history(h):
    h.reindex(columns=HISTORY_COLS).to_csv(HISTORY_FILE, index=False)


def record_prediction(date, asset, ticker, horizon, prediction):
    h = load_history()
    duplicate = h[
        (h["Date"].astype(str) == date)
        & (h["Ticker"].astype(str) == ticker)
        & (h["Horizon"].astype(str) == horizon)
    ]
    if not duplicate.empty:
        return False
    row = pd.DataFrame([{
        "Date": date, "Asset": asset, "Ticker": ticker, "Horizon": horizon,
        "Predicted_Class": "UP" if int(prediction) == 1 else "DOWN",
        "Actual_Class": "", "Correct": ""
    }])
    save_history(pd.concat([h, row], ignore_index=True))
    return True


def evaluate_history(h, ticker):
    pending = h[
        (h["Ticker"].astype(str) == ticker)
        & (h["Actual_Class"].astype(str).str.strip() == "")
    ]
    if pending.empty:
        return h
    try:
        d = get_data(ticker)
        dates = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in d.index]
        closes = d["Close"].astype(float).to_numpy()
        positions = {date: i for i, date in enumerate(dates)}
        for idx in pending.index:
            saved_date = str(h.at[idx, "Date"])[:10]
            steps = 1 if str(h.at[idx, "Horizon"]).lower() == "1-day" else 5
            if saved_date not in positions:
                continue
            pos = positions[saved_date]
            if pos + steps >= len(closes):
                continue
            actual = "UP" if closes[pos + steps] > closes[pos] else "DOWN"
            h.at[idx, "Actual_Class"] = actual
            h.at[idx, "Correct"] = (
                "Yes" if str(h.at[idx, "Predicted_Class"]).upper() == actual else "No"
            )
    except Exception as exc:
        st.warning(f"Could not update history evaluation: {exc}")
    return h


# Sidebar
st.sidebar.header("Research settings")
region = st.sidebar.selectbox("Market group", list(ASSETS))
asset = st.sidebar.selectbox("Asset", list(ASSETS[region]))
ticker = ASSETS[region][asset]
horizon = st.sidebar.selectbox("Prediction horizon", ["1-day", "5-day"])
safe_ticker = ticker.replace("^", "").replace("=", "_")
horizon_code = "1D" if horizon == "1-day" else "5D"
model_file = f"{safe_ticker}_{horizon_code}.pkl"

st.subheader(f"{asset} — {horizon} research view")
st.caption(f"Ticker: {ticker} | Model artifact: {model_file}")

try:
    zip_path = get_model_zip()
    model, features = load_model(zip_path, model_file)
    data = add_features(get_data(ticker))
    valid = data.dropna(subset=features)
    if valid.empty:
        st.error("Not enough valid data to calculate model inputs.")
        st.stop()

    latest = valid.iloc[[-1]]
    X = latest[features]
    prediction = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    score = float(probs[list(model.classes_).index(prediction)]) * 100
    date_text = pd.Timestamp(latest.index[0]).strftime("%Y-%m-%d")

    st.success("Selected V5 research model loaded.")
    st.caption(f"Latest available data date: {date_text}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest adjusted close", f"{float(latest['Close'].iloc[0]):,.2f}")
    c2.metric("Model classification", "UPWARD CLASS" if prediction == 1 else "DOWNWARD CLASS")
    c3.metric("Raw class score", f"{score:.1f}%")
    st.caption("Raw class score is not a calibrated probability or a guarantee.")

    if st.button("Record this research output"):
        if record_prediction(date_text, asset, ticker, horizon, prediction):
            st.success("Output recorded in the local history file.")
        else:
            st.info("An output for this asset, date, and horizon is already recorded.")

    st.divider()
    st.subheader("Historical price chart")
    st.line_chart(data[["Close"]].tail(120))

    st.subheader("Technical indicator snapshot")
    a, b, c = st.columns(3)
    a.metric("RSI", f"{float(latest['RSI'].iloc[0]):.2f}")
    b.metric("MACD", f"{float(latest['MACD'].iloc[0]):.2f}")
    c.metric("Momentum", f"{float(latest['Momentum'].iloc[0]) * 100:.2f}%")

    with st.expander("Moving averages"):
        st.write("SMA 20:", round(float(latest["SMA_20"].iloc[0]), 2))
        st.write("SMA 50:", round(float(latest["SMA_50"].iloc[0]), 2))
        st.write("EMA 20:", round(float(latest["EMA_20"].iloc[0]), 2))
    with st.expander("Model input features"):
        st.dataframe(X.T.rename(columns={X.index[0]: "Latest value"}), use_container_width=True)

except Exception as exc:
    st.error("The V5 dashboard could not load the selected asset/model.")
    st.exception(exc)

# Validation context
st.divider()
st.subheader("V5 research validation context")
st.warning(
    "Across 340 walk-forward folds, average model accuracy was 50.00% versus "
    "a 51.57% majority-class baseline. No asset/horizon combination beat the "
    "baseline in all five folds. These results are exploratory, not evidence "
    "of a reliable forecasting edge."
)
shortlist = pd.DataFrame([
    ["Tata Motors Commercial Vehicles", "1-day", 4, 54.71, 47.06, 7.65],
    ["AMD", "5-day", 4, 50.00, 45.10, 4.90],
    ["Kotak Mahindra Bank", "1-day", 4, 52.28, 47.51, 4.77],
    ["ITC", "1-day", 4, 51.88, 48.53, 3.35],
    ["Microsoft", "1-day", 4, 52.60, 49.40, 3.20],
    ["TCS", "5-day", 4, 50.05, 47.11, 2.94],
], columns=[
    "Exploratory candidate", "Horizon", "Folds beating baseline",
    "Average fold accuracy (%)", "Average baseline (%)",
    "Average improvement (percentage points)"
])
with st.expander("V5.11 exploratory shortlist"):
    st.dataframe(shortlist, use_container_width=True)
    st.caption("Historical research statistics only; not recommendations.")

# History
st.divider()
st.subheader("Research output history")
try:
    history = evaluate_history(load_history(), ticker)
    save_history(history)
    if history.empty:
        st.info("No research outputs recorded yet.")
    else:
        st.dataframe(history, use_container_width=True)
        done = history[history["Correct"].astype(str).isin(["Yes", "No"])]
        c1, c2, c3 = st.columns(3)
        c1.metric("Recorded outputs", len(history))
        c2.metric("Evaluated outputs", len(done))
        if done.empty:
            c3.metric("Tracked historical match rate", "Not available")
        else:
            rate = 100 * (done["Correct"].astype(str) == "Yes").sum() / len(done)
            c3.metric("Tracked historical match rate", f"{rate:.1f}%")
        st.download_button(
            "Download research history CSV",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="v5_prediction_history.csv",
            mime="text/csv"
        )
        st.caption("Streamlit Cloud local files may reset. Download the CSV periodically.")
except Exception as exc:
    st.error(f"Could not load research history: {exc}")

st.divider()
st.caption(
    "GlobalStock AI V5 | Experimental educational project | "
    "Not investment advice; not for real-money trading decisions."
)
