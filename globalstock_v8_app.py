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
