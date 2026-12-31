import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

st.set_page_config(
    page_title="GlobalStock AI V8",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
    )
from supabase import create_client

def get_auth_client():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )

if not st.session_state.get("user_email"):
    st.title("GlobalStock AI V8")
    login, signup = st.tabs(["Login", "Create Account"])

    with login:
        with st.form("user_login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

        if submit:
            try:
                client = get_auth_client()
                result = client.auth.sign_in_with_password({
                    "email": email,
                    "password": password
                })
                if result.user and result.session:
                    st.session_state.user_email = result.user.email
                    st.rerun()
            except Exception:
                st.error("Login failed. Check your credentials.")

    with signup:
        with st.form("user_signup"):
            new_email = st.text_input("Registration email")
            new_password = st.text_input(
                "Create password", type="password"
            )
            register = st.form_submit_button("Create Account")

    if register:
            try:
                client = get_auth_client()
                client.auth.sign_up({
                    "email": new_email,
                    "password": new_password
                })
                st.success("Check your email for confirmation.")

            except Exception as e:
                st.error("Registration failed.")
                print("Registration error type:", type(e).__name__)
                print("Registration error code:", getattr(e, "code", "unknown"))

    st.stop()

# Initialize per-session research preferences after login.
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "profile" not in st.session_state:
    st.session_state.profile = ""
if "refresh" not in st.session_state:
    st.session_state.refresh = 15

st.sidebar.write("Logged in:", st.session_state.user_email)

if st.sidebar.button("Log out"):
    st.session_state.clear()
    st.rerun()
# ==============================
# DEMONSTRATION DATA
# ==============================

@st.cache_data
def generate_data():

    rng = np.random.default_rng(42)

    dates = pd.date_range(
        end=datetime.now(),
        periods=120,
        freq="h"
    )

    prices = 22000 + np.cumsum(
        rng.normal(0, 35, 120)
    )

    return pd.DataFrame({
        "Time": dates,
        "Price": prices,
        "Volume": rng.integers(
            10000, 150000, 120
        )
    })

market = generate_data()

# ==============================
# NAVIGATION MENU
# ==============================

st.sidebar.title("GlobalStock AI")

page = st.sidebar.radio(
    "Main Menu",
    [
        "📡 NSE Market Feed",
        "🌍 Global Markets",
        "🏠 Home",
        "📈 Stock Charts",
        "⛓️ Option Chain",
        "⚡ Volume Scanner",
        "🤖 AI Prediction",
        "⭐ Watchlist",
        "📚 Historical Data",
        "👤 Account Profile",
        "⚙️ Settings"
    ]
)

# ==============================
# VOLUME CLASSIFICATION
# ==============================

def volume_signal(change):

    if change >= 30:
        return "🟢 Rapid Increase"

    elif change >= 10:
        return "🟡 Moderate Increase"

    elif change <= -30:
        return "🟠 Rapid Decrease"

    else:
        return "⚪ Normal"


def highlight_volume(value):

    if value >= 30:
        return "background-color: #16803c; color: white"

    elif value >= 10:
        return "background-color: #eab308; color: black"

    elif value <= -30:
        return "background-color: #ea580c; color: white"

    return ""


# ==============================
# OPTION CHAIN DEMO
# ==============================

@st.cache_data
def option_chain():

    rng = np.random.default_rng(123)

    strikes = np.arange(
        21800, 22300, 50
    )

    df = pd.DataFrame({
        "CE OI": rng.integers(
            10000, 90000, len(strikes)
        ),

        "CE Volume": rng.integers(
            1000, 50000, len(strikes)
        ),

        "CE Volume Change %": rng.integers(
            -60, 80, len(strikes)
        ),

        "Strike Price": strikes,

        "PE Volume Change %": rng.integers(
            -60, 80, len(strikes)
        ),

        "PE Volume": rng.integers(
            1000, 50000, len(strikes)
        ),

        "PE OI": rng.integers(
            10000, 90000, len(strikes)
        )
    })

    return df

chain = option_chain()


# Shared global research selection (session only).
if "global_symbol" not in st.session_state:
    st.session_state.global_symbol = "AAPL"
if "global_period" not in st.session_state:
    st.session_state.global_period = "1mo"

if page == "🏠 Home":
    st.header("Market Overview")
    st.write("Selected global research symbol:", st.session_state.global_symbol)
    st.caption("Open Global Markets to select a symbol. Data may be delayed.")
    history = st.session_state.get("global_history")
    if history is not None and not history.empty:
        st.metric("Latest available close", f"{float(history['Close'].iloc[-1]):,.2f}")
        st.caption(f"{st.session_state.get('global_history_symbol', '')} · last loaded history, not a live quote")
    else:
        st.info("Load a symbol in Global Markets to see its overview here.")
    quotes = pd.DataFrame(st.session_state.get("nse_quotes", []))
    if not quotes.empty:
        st.subheader("Last received NSE quotes")
        st.dataframe(quotes, hide_index=True)

elif page == "📈 Stock Charts":
    st.header("Stock Charts")
    source = st.radio("Chart source", ["Global history", "NSE quote snapshot"])
    if source == "Global history":
        history = st.session_state.get("global_history")
        if history is None or history.empty:
            st.info("Load a symbol in Global Markets first.")
        else:
            symbol = st.session_state.get("global_history_symbol", "")
            date_col = "Date" if "Date" in history.columns else history.columns[0]
            st.subheader(symbol)
            st.plotly_chart(px.line(history, x=date_col, y="Close", title="Closing price"), use_container_width=True)
            if "Volume" in history.columns:
                st.plotly_chart(px.bar(history, x=date_col, y="Volume", title="Volume"), use_container_width=True)
            st.caption("Last loaded history; may be delayed.")
    else:
        df = pd.DataFrame(st.session_state.get("nse_quotes", []))
        if df.empty or "Price" not in df.columns:
            st.info("Open NSE Market Feed and refresh quotes first.")
        else:
            df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
            df = df.dropna(subset=["Price"])
            if not df.empty:
                st.plotly_chart(px.bar(df, x="Symbol", y="Price"), use_container_width=True)
                st.dataframe(df, hide_index=True)
            else:
                st.warning("No valid NSE prices received.")
            st.caption("Quote snapshot only — not historical prices.")

# ==============================
# PAGE 3 — OPTION CHAIN
# ==============================

elif page == "⛓️ Option Chain":
    st.header("Option Chain — research")
    st.caption("Yahoo Finance coverage is limited; data may be delayed. Not an NSE live feed.")
    import yfinance as yf
    symbol = st.text_input("Underlying ticker", "AAPL").strip().upper()
    if st.button("Load expirations"):
        try:
            dates = list(yf.Ticker(symbol).options)
            st.session_state["option_dates"] = (symbol, dates)
        except Exception:
            st.warning("Could not load expirations.")
    saved = st.session_state.get("option_dates")
    if saved and saved[0] == symbol and saved[1]:
        expiry = st.selectbox("Expiration", saved[1])
        if st.button("Load option chain"):
            try:
                chain_data = yf.Ticker(symbol).option_chain(expiry)
                st.session_state["option_snapshot"] = (symbol, expiry, chain_data.calls, chain_data.puts)
            except Exception:
                st.warning("Option chain unavailable.")
    snap = st.session_state.get("option_snapshot")
    if snap and snap[0] == symbol and saved and saved[0] == symbol and snap[1] in saved[1]:
        st.caption(f"Snapshot: {snap[0]} · {snap[1]}")
        for label, frame in [("Calls", snap[2]), ("Puts", snap[3])]:
            st.subheader(label)
            cols = [c for c in ["strike", "lastPrice", "volume", "openInterest", "impliedVolatility", "lastTradeDate"] if c in frame]
            st.dataframe(frame[cols], hide_index=True, use_container_width=True)
    elif saved and saved[0] == symbol and not saved[1]:
        st.info("No expirations available for this ticker.")

elif page == "⚡ Volume Scanner":
    st.header("Volume Scanner")
    st.caption("Compares the last two available daily bars, not live intraday acceleration.")
    raw = st.text_input("Tickers separated by commas", "AAPL, MSFT, NVDA, GC=F")
    if st.button("Scan volume"):
        from global_market_data import get_global_history
        rows = []
        for symbol in list(dict.fromkeys(s.strip().upper() for s in raw.split(",") if s.strip()))[:12]:
            try:
                h = get_global_history(symbol, "5d")
                v = pd.to_numeric(h["Volume"], errors="coerce").dropna()
                if len(v) < 2 or v.iloc[-2] <= 0:
                    raise ValueError("Insufficient volume")
                change = (v.iloc[-1] / v.iloc[-2] - 1) * 100
                rows.append({"Symbol": symbol, "Volume": v.iloc[-1], "Change %": round(change, 2), "Signal": volume_signal(change), "Bar date": str(h.iloc[-1, 0])})
            except Exception:
                rows.append({"Symbol": symbol, "Signal": "Unavailable"})
        st.session_state["volume_scan"] = pd.DataFrame(rows)
    if "volume_scan" in st.session_state:
        st.dataframe(st.session_state["volume_scan"], hide_index=True, use_container_width=True)
    st.caption("Green ≥30% increase · yellow ≥10% increase · orange ≥30% decrease. Other changes")

# ==============================
# PAGE 5 — AI PREDICTION
# ==============================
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


# ==============================
# PAGE 6 — WATCHLIST
# ==============================

elif page == "⭐ Watchlist":

    st.header("⭐ Research Watchlist")

    if "watchlist" not in st.session_state:
        st.session_state.watchlist = []

    symbol = st.text_input(
        "Add stock symbol"
    ).strip().upper()

    if st.button("Add to watchlist"):

        if symbol and symbol not in st.session_state.watchlist:
            st.session_state.watchlist.append(symbol)
            st.success("Added to watchlist")

        elif symbol in st.session_state.watchlist:
            st.info("Already in watchlist")

    if st.session_state.watchlist:

        st.subheader("Saved symbols")

        st.dataframe(
            {"Symbol": st.session_state.watchlist},
            hide_index=True,
            use_container_width=True
        )

        remove = st.selectbox(
            "Select symbol to remove",
            st.session_state.watchlist
        )

        if st.button("Remove selected"):
            st.session_state.watchlist.remove(remove)
            st.rerun()

    else:
        st.info("Your watchlist is empty.")

# ==============================
# PAGE 8 — ACCOUNT PROFILE
# ==============================

elif page == "👤 Account Profile":

    st.header("Research Profile")

    name = st.text_input(
        "Display name",
        st.session_state.profile
    )

    if st.button("Save profile"):

        st.session_state.profile = name

        st.success("Profile updated")

    st.info(
        "Research profile only. "
        "Do not enter brokerage passwords, "
        "demat credentials, PINs or OTPs."
    )


# ==============================
# PAGE 9 — SETTINGS
# ==============================

elif page == "⚙️ Settings":

    st.header("Application Settings")

    st.session_state.refresh = st.selectbox(
        "Preferred refresh interval",
        [5, 10, 15, 30, 60],
        index=2
    )

    st.write(
        "Refresh interval preference:",
        st.session_state.refresh,
        "seconds"
    )

    st.caption(
        "Automatic live refresh will activate "
        "after the market-data integration."
    )

    st.success("Non-blinking highlights enabled")


# ==============================
# FOOTER
# ==============================

st.sidebar.divider()

st.sidebar.caption(
    "GlobalStock AI V8 | Research Edition"
)


# ==============================
# NSE MARKET FEED
# ==============================

if page == "📡 NSE Market Feed":

    st.header("📡 NSE Market Feed")

    symbols = st.multiselect(
        "Select stocks",
        ["RELIANCE", "TCS", "INFY", "HDFCBANK",
         "ICICIBANK", "SBIN", "ITC"],
        default=["RELIANCE", "TCS", "INFY"]
    )

    if st.button("Refresh NSE Quotes"):

        if not symbols:
            st.warning("Select at least one stock.")

        else:
            with st.spinner("Connecting to NSE..."):
                try:
                    from nse_market_data import get_quotes
                    quotes = get_quotes(symbols)
                    st.session_state["nse_quotes"] = quotes
                except Exception:
                    st.error("NSE connection failed.")

    if "nse_quotes" in st.session_state:

        df = pd.DataFrame(st.session_state["nse_quotes"])

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.caption("Quote provider: nse_market_data — check source and timestamps.")


# GLOBAL MARKETS — read-only research
if page == "🌍 Global Markets":
    from global_market_data import MARKET_GROUPS, get_global_history
    st.header("Global Markets")
    st.caption("Unofficial Yahoo Finance data; may be delayed or unavailable. Research only.")
    group = st.selectbox("Market category", list(MARKET_GROUPS))
    ticker = st.selectbox("Ticker", MARKET_GROUPS[group])
    custom = st.text_input("Or enter another ticker (optional)").strip().upper()
    symbol = custom or ticker
    period = st.selectbox("History period", ["5d", "1mo", "3mo", "6mo", "1y", "5y"], index=1)
    if st.button("Load market data"):
        try:
            with st.spinner("Loading market data..."):
                history = get_global_history(symbol, period)
            st.session_state["global_history"] = history
            st.session_state["global_history_symbol"] = symbol
            st.subheader(symbol)
            st.metric("Latest available close", f"{float(history['Close'].iloc[-1]):,.2f}")
            date_col = "Date" if "Date" in history.columns else history.columns[0]
            st.caption(f"Latest bar: {history[date_col].iloc[-1]}")
            st.plotly_chart(px.line(history, x=date_col, y="Close", title=f"{symbol} — closing price"), use_container_width=True)
            if "Volume" in history.columns:
                st.plotly_chart(px.bar(history, x=date_col, y="Volume", title="Volume"), use_container_width=True)
            st.dataframe(history, hide_index=True, use_container_width=True)
            st.download_button("Download history CSV", history.to_csv(index=False), file_name="market_history.csv", mime="text/csv")
            if st.button("Add to research watchlist"):
                if symbol not in st.session_state.watchlist:
                    st.session_state.watchlist.append(symbol)
                st.success("Added to session watchlist.")
        except Exception as exc:
            st.warning(f"Data unavailable for {symbol}: {exc}")
