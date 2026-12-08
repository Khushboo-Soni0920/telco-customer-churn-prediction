import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
BANNER_PATH = Path("telecom_banner.png")
MODEL_PATH = Path("tuned_random_forest_model.joblib")

st.set_page_config(
    page_title="Telco Customer Churn | Prediction Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Light-theme styling
# --------------------------------
st.markdown(
    """
    <style>
      :root { color-scheme: light; }
      .stApp { background: #f5f8fc; color: #172b4d; }
      [data-testid="stHeader"] { background: rgba(245,248,252,0.92); }
      [data-testid="stToolbar"] { right: 1rem; }
      .block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1200px; }
      h1, h2, h3 { color: #17365d !important; }
      p, label, .stMarkdown { color: #344563; }
      .hero {
        background: linear-gradient(115deg, #e8f2ff 0%, #f4f8ff 55%, #ffffff 100%);
        border: 1px solid #d8e6f7; border-radius: 18px;
        padding: 1.5rem 1.8rem; margin-bottom: 1.25rem;
      }
      .eyebrow { color: #2873c8; font-size: .78rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .35rem; }
      .hero-title { color: #17365d; font-size: 2rem; line-height: 1.2;
        font-weight: 750; margin: 0; }
      .hero-copy { color: #526581; font-size: 1rem; margin-top: .55rem; margin-bottom: 0; }
      .section-intro { color: #61738d; margin-top: -.35rem; margin-bottom: 1rem; }
      div[data-testid="stForm"] {
        background: #ffffff; border: 1px solid #e0e8f2;
        border-radius: 16px; padding: 1.25rem 1.35rem;
        box-shadow: 0 5px 18px rgba(35, 65, 105, .045);
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border-color: #e0e8f2; border-radius: 16px;
      }
      div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: #246fc1; color: white; border: 1px solid #246fc1;
        border-radius: 9px; padding: .58rem 1.2rem; font-weight: 650;
      }
      div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: #185a9f; color: white; border-color: #185a9f;
      }
      div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        border-radius: 8px; background: #fbfdff;
      }
      .result-label { color: #64748b; font-size: .85rem; font-weight: 650;
        text-transform: uppercase; letter-spacing: .06em; }
      .result-value { color: #17365d; font-size: 1.7rem; font-weight: 750; }
      .footnote { color: #718096; font-size: .82rem; }
      hr { border-color: #e1e9f2; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Ensure tuned_random_forest_model.joblib is uploaded "
            "to the same GitHub repository folder as app.py."
        )
    return joblib.load(MODEL_PATH)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
if BANNER_PATH.exists():
    st.image(str(BANNER_PATH), use_container_width=True)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">IIT Roorkee · Machine Learning Capstone</div>
      <div class="hero-title">📡 Telco Customer Churn Prediction</div>
      <p class="hero-copy">Estimate the likelihood of customer churn using account, contract,
      and subscribed-service information.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Input form
# ------------------------------------------------------------
st.subheader("Customer profile")
st.markdown(
    '<p class="section-intro">Enter the customer details below, then select Predict churn to view the model estimate.</p>',
    unsafe_allow_html=True,
)

with st.form("customer_form", border=False):
    st.markdown("#### 1 · Account information")
    account1, account2, account3 = st.columns(3)
    with account1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    with account2:
        monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=1.0)
    with account3:
        total_charges = st.number_input("Total charges", min_value=0.0, value=840.0, step=10.0)

    st.divider()
    st.markdown("#### 2 · Personal information")
    personal1, personal2, personal3, personal4 = st.columns(4)
    with personal1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with personal2:
        senior_citizen = st.selectbox(
            "Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )
    with personal3:
        partner = st.selectbox("Has partner?", ["Yes", "No"])
    with personal4:
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])

    st.divider()
    st.markdown("#### 3 · Subscribed services")
    service1, service2, service3 = st.columns(3)
    with service1:
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    with service2:
        online_security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
    with service3:
        tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])

    st.divider()
    st.markdown("#### 4 · Contract and billing")
    billing1, billing2, billing3 = st.columns(3)
    with billing1:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with billing2:
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
    with billing3:
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    submitted = st.form_submit_button("🔍  Predict churn", type="primary", use_container_width=True)

# ------------------------------------------------------------
# Prediction result
# ------------------------------------------------------------
if submitted:
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    try:
        model = load_model()
        prediction = int(model.predict(input_data)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_data)[0, 1])

        st.divider()
        st.subheader("Prediction result")
        with st.container(border=True):
            if prediction == 1:
                st.error("**The model predicts that this customer may churn.**")
                st.markdown("Review the customer's service experience and consider appropriate retention support.")
            else:
                st.success("**The model predicts that this customer may stay.**")
                st.markdown("The model does not currently classify this customer as likely to churn.")

            if probability is not None:
                st.markdown('<div class="result-label">Estimated churn probability</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="result-value">{probability:.1%}</div>', unsafe_allow_html=True)
                st.progress(max(0.0, min(1.0, probability)))
                st.caption("The bar represents the model-estimated probability of churn.")

        st.markdown(
            '<p class="footnote">This is a model estimate based on historical training data. '
            'It is not a guarantee of future customer behaviour and should support, not replace, business judgement.</p>',
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error("The prediction could not be completed. Please check the model file and app logs.")
        st.exception(exc)

st.divider()
footer_left, footer_right = st.columns([3, 1])
with footer_left:
    st.caption("Telco Customer Churn Prediction · IIT Roorkee Capstone Project")
with footer_right:
    st.caption("Built with Python & Streamlit")
