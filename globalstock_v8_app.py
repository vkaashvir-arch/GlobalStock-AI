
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
                st.success("Account created. Check your email for confirmation.")
            except Exception:
                st.error("Registration failed. Please try again.")

    st.stop()

st.sidebar.write("Logged in:", st.session_state.user_email)

if st.sidebar.button("Log out"):
    st.session_state.clear()
    st.rerun()
    st.session_state:
    st.session_state.watchlist = [
        "RELIANCE", "TCS", "INFY", "HDFCBANK"
    ]

if "profile" not in st.session_state:
    st.session_state.profile = "Research User"

if "refresh" not in st.session_state:
    st.session_state.refresh = 15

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


# ==============================
# PAGE 1 — HOME
# ==============================

if page == "🏠 Home":

    st.header("Market Overview")

    a, b, c = st.columns(3)

    a.metric(
        "Demo Index",
        f"{market.Price.iloc[-1]:,.2f}"
    )

    b.metric(
        "Demo Volume",
        f"{market.Volume.iloc[-1]:,}"
    )

    c.metric(
        "AI Model",
        "Not connected"
    )

    fig = px.line(
        market,
        x="Time",
        y="Price",
        title="Market Price Chart"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==============================
# PAGE 2 — STOCK CHARTS
# ==============================

elif page == "📈 Stock Charts":

    st.header("Interactive Charts")

    symbol = st.selectbox(
        "Select stock",
        st.session_state.watchlist
    )

    st.caption(
        f"Showing synthetic example chart for {symbol}"
    )

    fig = px.line(
        market,
        x="Time",
        y="Price",
        title=f"{symbol} — Demo Price"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.bar(
        market,
        x="Time",
        y="Volume",
        title="Volume Chart"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==============================
# PAGE 3 — OPTION CHAIN
# ==============================

elif page == "⛓️ Option Chain":

    st.header("Option Chain")

    st.caption(
        "Synthetic CE and PE volume data"
    )

    styled = chain.style.map(
        highlight_volume,
        subset=[
            "CE Volume Change %",
            "PE Volume Change %"
        ]
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Green: rapid increase | "
        "Yellow: moderate increase | "
        "Orange: rapid decrease"
    )


# ==============================
# PAGE 4 — VOLUME SCANNER
# ==============================

elif page == "⚡ Volume Scanner":

    st.header("Volume Acceleration Scanner")

    scan = chain.copy()

    scan["CE Signal"] = scan[
        "CE Volume Change %"
    ].apply(volume_signal)

    scan["PE Signal"] = scan[
        "PE Volume Change %"
    ].apply(volume_signal)

    st.dataframe(
        scan.style.map(
            highlight_volume,
            subset=[
                "CE Volume Change %",
                "PE Volume Change %"
            ]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Rapid Volume Changes")

    changes = scan[
        (scan["CE Volume Change %"].abs() >= 30)
        |
        (scan["PE Volume Change %"].abs() >= 30)
    ]

    st.dataframe(
        changes,
        use_container_width=True,
        hide_index=True
    )


# ==============================
# PAGE 5 — AI PREDICTION
# ==============================

elif page == "🤖 AI Prediction":

    st.header("AI Market Direction")

    st.info(
        "Research model connection pending. "
        "No genuine forecast is available yet."
    )

    predictions = pd.DataFrame({
        "Market": [
            "NIFTY 50",
            "BANK NIFTY",
            "SENSEX"
        ],

        "Predicted Direction": [
            "Unavailable",
            "Unavailable",
            "Unavailable"
        ],

        "Model Confidence": [
            "—", "—", "—"
        ],

        "Model Status": [
            "Not connected",
            "Not connected",
            "Not connected"
        ]
    })

    st.dataframe(
        predictions,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Prediction categories")

    st.write("🟢 Rise")
    st.write("🔴 Fall")
    st.write("⚪ Uncertain")


# ==============================
# PAGE 6 — WATCHLIST
# ==============================

elif page == "⭐ Watchlist":

    st.header("Research Watchlist")

    symbol = st.text_input(
        "Add stock symbol"
    ).strip().upper()

    if st.button("Add to watchlist"):

        if symbol and symbol not in st.session_state.watchlist:

            st.session_state.watchlist.append(
                symbol
            )

            st.success("Added to watchlist")

    st.write(st.session_state.watchlist)

    remove = st.selectbox(
        "Remove stock",
        st.session_state.watchlist
    )

    if st.button("Remove selected"):

        if len(st.session_state.watchlist) > 1:

            st.session_state.watchlist.remove(
                remove
            )

            st.rerun()


# ==============================
# PAGE 7 — HISTORICAL DATA
# ==============================

elif page == "📚 Historical Data":

    st.header("Historical Market Data")

    st.dataframe(
        market,
        use_container_width=True
    )

    st.download_button(
        "Export demo CSV",
        market.to_csv(index=False),
        "market_history.csv",
        "text/csv"
    )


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

    st.info(
        "Read-only market quotes. "
        "Check source timestamps for freshness."
    )

    symbols = st.multiselect(
        "Select stocks",
        ["RELIANCE", "TCS", "INFY",
         "HDFCBANK", "ICICIBANK", "SBIN", "ITC"],
        default=["RELIANCE", "TCS", "INFY"]
    )

    if st.button("Refresh NSE Quotes"):

        try:
            from nse_market_data import get_quotes

            with st.spinner("Requesting market data..."):
                quotes = get_quotes(symbols)

            st.session_state["nse_quotes"] = quotes

        except Exception as e:
            st.error(f"Connection failed: {e}")

    if "nse_quotes" in st.session_state:

        st.dataframe(
            pd.DataFrame(st.session_state["nse_quotes"]),
            use_container_width=True
        )

    st.caption(
        "Public redistribution requires appropriate "
        "market-data permission."
    )
