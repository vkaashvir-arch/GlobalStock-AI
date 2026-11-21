import streamlit as st

st.set_page_config(
    page_title="GlobalStock AI",
    page_icon="📈",
    layout="wide"
)

st.title("🌍 GlobalStock AI")
st.subheader("AI-Based Stock Market Prediction Dashboard")

st.info("Educational research prototype. Predictions are uncertain.")

col1, col2 = st.columns(2)

with col1:
    st.metric("Market", "NIFTY 50")

with col2:
    st.metric("Model", "Random Forest V2")

st.header("🤖 AI Prediction")
st.write("Our prediction system will appear here.")

st.header("📊 Model Performance")

st.metric("Walk-forward accuracy", "52.04%")
st.metric("Baseline accuracy", "50.51%")

st.caption(
    "Historical testing does not guarantee future performance."
)
