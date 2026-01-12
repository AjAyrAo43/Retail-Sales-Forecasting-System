"""
Rossmann Store Sales Prediction - Streamlit Frontend
A beautiful UI for predicting daily store sales using ML models.
"""

import os
import streamlit as st
import requests
from datetime import date

# ======================================================
# Configuration
# ======================================================
API_URL = os.environ.get("API_URL", "http://localhost:8000/predict")

# ======================================================
# Page Config
# ======================================================
st.set_page_config(
    page_title="Rossmann Sales Predictor",
    page_icon="📊",
    layout="centered"
)

# ======================================================
# Custom CSS
# ======================================================
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        font-size: 1.2rem;
    }
    .stSelectbox, .stNumberInput, .stDateInput {
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ======================================================
# Header
# ======================================================
st.markdown("<h1 class='main-header'>📊 Rossmann Store Sales Prediction</h1>", unsafe_allow_html=True)
st.markdown("""
<p style='text-align: center; color: #666;'>
    Predict <strong>daily sales</strong> for a Rossmann store using trained ML models.
</p>
""", unsafe_allow_html=True)

st.divider()

# ======================================================
# Model (XGBoost Only)
# ======================================================
model_type = "xgb"
st.info("🤖 Using **XGBoost** model for predictions")

# ======================================================
# Input Form
# ======================================================
st.subheader("📝 Store Information")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        Store = st.number_input("Store ID", min_value=1, value=1, help="Unique store identifier")
        Date = st.date_input("Date", value=date(2015, 7, 31))
        CompetitionDistance = st.number_input(
            "Competition Distance (m)",
            min_value=0.0,
            value=1270.0,
            help="Distance to nearest competitor"
        )
        CompetitionOpenSinceMonth = st.selectbox(
            "Competition Open Since Month",
            list(range(1, 13)),
            index=8
        )
        CompetitionOpenSinceYear = st.number_input(
            "Competition Open Since Year",
            min_value=1900,
            max_value=2100,
            value=2008
        )
        Promo = st.radio(
            "Promo Active?",
            options=[1, 0],
            format_func=lambda x: "✅ Yes" if x == 1 else "❌ No",
            horizontal=True
        )

    with col2:
        Promo2 = st.radio(
            "Promo2 Active?",
            options=[1, 0],
            format_func=lambda x: "✅ Yes" if x == 1 else "❌ No",
            horizontal=True
        )
        Promo2SinceWeek = st.number_input(
            "Promo2 Since Week",
            min_value=1,
            max_value=52,
            value=13
        )
        Promo2SinceYear = st.number_input(
            "Promo2 Since Year",
            min_value=2000,
            max_value=2100,
            value=2010
        )
        StateHoliday = st.selectbox(
            "State Holiday",
            options=["0", "a", "b", "c"],
            format_func=lambda x: {
                "0": "🏢 No Holiday",
                "a": "🎉 Public Holiday",
                "b": "🐰 Easter Holiday",
                "c": "🎄 Christmas"
            }[x]
        )
        SchoolHoliday = st.radio(
            "School Holiday?",
            options=[1, 0],
            format_func=lambda x: "✅ Yes" if x == 1 else "❌ No",
            horizontal=True
        )
        StoreType = st.selectbox(
            "Store Type",
            options=["a", "b", "c", "d"],
            format_func=lambda x: f"Type {x.upper()}"
        )
        Assortment = st.selectbox(
            "Assortment",
            options=["a", "b", "c"],
            format_func=lambda x: {
                "a": "Basic",
                "b": "Extra",
                "c": "Extended"
            }[x]
        )

    submitted = st.form_submit_button("🔮 Predict Sales", use_container_width=True)

# ======================================================
# API Call & Results
# ======================================================
if submitted:
    payload = {
        "Store": Store,
        "Date": Date.strftime("%Y-%m-%d"),
        "CompetitionDistance": CompetitionDistance,
        "CompetitionOpenSinceMonth": CompetitionOpenSinceMonth,
        "CompetitionOpenSinceYear": CompetitionOpenSinceYear,
        "Promo": Promo,
        "Promo2": Promo2,
        "Promo2SinceWeek": Promo2SinceWeek,
        "Promo2SinceYear": Promo2SinceYear,
        "StateHoliday": StateHoliday,
        "SchoolHoliday": SchoolHoliday,
        "StoreType": StoreType,
        "Assortment": Assortment
    }

    try:
        with st.spinner("🔄 Predicting sales..."):
            response = requests.post(
                API_URL,
                params={"model_type": model_type},
                json=payload,
                timeout=30
            )

        if response.status_code == 200:
            result = response.json()

            st.success("✅ Prediction Successful!")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Predicted Sales", f"€{result['predicted_sales']:,.2f}")
            with col2:
                st.metric("Store ID", result['store_id'])
            with col3:
                st.metric("Model", "XGBoost" if result['model_used'] == "xgb" else "Decision Tree")

            st.balloons()

        else:
            st.error(f"❌ API Error: {response.status_code}")
            try:
                st.json(response.json())
            except:
                st.text(response.text)

    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API server. Is it running?")
        st.info(f"Expected API URL: {API_URL}")
        st.code("uvicorn app:app --host 0.0.0.0 --port 8000", language="bash")

    except requests.exceptions.Timeout:
        st.error("⏳ API request timed out. Please try again.")

    except Exception as e:
        st.error(f"❌ Unexpected error: {str(e)}")

# ======================================================
# Footer
# ======================================================
st.divider()
st.markdown("""
<p style='text-align: center; color: #888; font-size: 0.9rem;'>
    Rossmann Sales Prediction • FastAPI + Streamlit<br>
    <a href='/docs' target='_blank'>API Documentation</a>
</p>
""", unsafe_allow_html=True)
