import streamlit as st
import pandas as pd
import joblib

# ======================================
# Load Model and Preprocessor
# ======================================


preprocessor = joblib.load("preprocessor.pkl")
model = joblib.load("xgboost_model.pkl")

# ======================================
# Page Configuration
# ======================================

st.set_page_config(
    page_title="Credit Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================
# Custom Styling
# ======================================
# Design tokens for a clean fintech-risk look — deep navy ink on a cool
# neutral background, a single teal accent, and a dedicated 3-color scale
# reserved strictly for risk (green / amber / red) so it never gets
# confused with the brand accent.

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">

<style>
    :root {
        --bg: #F3F6F9;
        --surface: #FFFFFF;
        --ink: #12203A;
        --muted: #5B6B7E;
        --border: #E2E8F0;
        --primary: #0E7C86;
        --primary-dark: #0A5D65;
        --risk-low: #1F9D55;
        --risk-med: #D89614;
        --risk-high: #D6483F;
    }

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background: var(--bg);
    }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.01em;
    }

    /* ---- Hero header ---- */
    .app-hero {
        background: linear-gradient(135deg, #12203A 0%, #0E3B45 100%);
        border-radius: 16px;
        padding: 2rem 2.25rem;
        margin-bottom: 1.75rem;
        color: #F3F6F9;
    }
    .app-hero .eyebrow {
        text-transform: uppercase;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        color: #7FD8CE;
        margin-bottom: 0.4rem;
    }
    .app-hero h1 {
        color: #FFFFFF !important;
        font-size: 1.9rem;
        margin: 0 0 0.5rem 0;
    }
    .app-hero p {
        color: #C7D3DE;
        font-size: 0.95rem;
        max-width: 640px;
        margin: 0;
    }

    /* ---- Section cards ---- */
    .section-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.5rem 1.6rem 0.6rem 1.6rem;
        margin-bottom: 1.4rem;
    }
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 1.05rem;
        color: var(--ink);
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.9rem;
    }
    .section-title .tag {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--primary);
        background: rgba(14,124,134,0.09);
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: #0F1E33;
    }
    section[data-testid="stSidebar"] * {
        color: #E7ECF2 !important;
    }
    section[data-testid="stSidebar"] .stNumberInput input,
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background: #16283F !important;
        border: 1px solid #274259 !important;
        color: #F3F6F9 !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }
    .sidebar-eyebrow {
        text-transform: uppercase;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        color: #7FD8CE;
        margin-bottom: 0.15rem;
    }

    /* ---- Inputs (main area) ---- */
    .stNumberInput input {
        border-radius: 8px !important;
        border: 1px solid var(--border) !important;
    }
    .stSelectbox div[data-baseweb="select"] > div {
        border-radius: 8px !important;
        border: 1px solid var(--border) !important;
    }
    label, .stNumberInput label p, .stSelectbox label p {
        color: var(--muted) !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: var(--surface);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: var(--muted);
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.4rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: var(--primary) !important;
        color: #FFFFFF !important;
    }

    /* ---- Predict button ---- */
    .stButton > button {
        background: var(--primary);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.4rem;
        font-weight: 600;
        font-size: 0.95rem;
        letter-spacing: 0.01em;
        width: 100%;
        transition: background 0.15s ease;
    }
    .stButton > button:hover {
        background: var(--primary-dark);
        color: #FFFFFF;
    }

    /* ---- Result card ---- */
    .result-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin-top: 0.5rem;
    }
    .result-grid {
        display: flex;
        gap: 2.5rem;
        align-items: center;
        flex-wrap: wrap;
    }
    .prob-number {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        line-height: 1;
        color: var(--ink);
    }
    .prob-label {
        color: var(--muted);
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    .gauge-track {
        position: relative;
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--risk-low) 0%, var(--risk-low) 30%, var(--risk-med) 30%, var(--risk-med) 70%, var(--risk-high) 70%, var(--risk-high) 100%);
        margin: 0.9rem 0 0.3rem 0;
    }
    .gauge-marker {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 20px;
        background: var(--ink);
        border-radius: 2px;
        transform: translateX(-2px);
    }
    .gauge-scale {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: var(--muted);
    }
    .risk-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.45rem 0.9rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .risk-pill.low { background: rgba(31,157,85,0.12); color: var(--risk-low); }
    .risk-pill.med { background: rgba(216,150,20,0.14); color: var(--risk-med); }
    .risk-pill.high { background: rgba(214,72,63,0.12); color: var(--risk-high); }

    .verdict-banner {
        margin-top: 1.2rem;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        font-weight: 500;
        font-size: 0.92rem;
    }
    .verdict-banner.ok {
        background: rgba(31,157,85,0.09);
        color: #146239;
        border: 1px solid rgba(31,157,85,0.25);
    }
    .verdict-banner.warn {
        background: rgba(214,72,63,0.09);
        color: #942F28;
        border: 1px solid rgba(214,72,63,0.25);
    }

    #MainMenu, footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ======================================
# Hero Header
# ======================================

st.markdown("""
<div class="app-hero">
    <div class="eyebrow">Credit Risk Tool</div>
    <h1>💳 Credit Card Default Prediction</h1>
    <p>Estimate the likelihood that a customer misses their next credit card
    payment. Enter the customer's profile and repayment history, then run
    the model to get a default probability and risk level.</p>
</div>
""", unsafe_allow_html=True)

# ======================================
# Customer Information — Sidebar
# ======================================

with st.sidebar:
    st.markdown('<div class="sidebar-eyebrow">Customer Profile</div>', unsafe_allow_html=True)
    st.header("Customer Information")

    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0.0,
        value=100000.0
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    sex = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    education = st.selectbox(
        "Education",
        ["UG", "PG", "High School", "Others"]
    )

    marriage = st.selectbox(
        "Marriage",
        ["Single", "Married", "Others"]
    )

    st.divider()
    st.caption("These details feed directly into the model along with the repayment history entered on the right.")

# ======================================
# Repayment History — Tabs
# ======================================

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown(
    '<div class="section-title">📅 Repayment History '
    '<span class="tag">Last 6 months</span></div>',
    unsafe_allow_html=True
)

tab_status, tab_bills, tab_payments = st.tabs([
    "Payment Status", "Bill Amounts", "Payment Amounts"
])

with tab_status:
    pcol1, pcol2, pcol3 = st.columns(3)

    with pcol1:
        pay_status_sep = st.number_input("Pay Status Sep", value=0)

        pay_status_aug = st.number_input("Pay Status Aug", value=0)

    with pcol2:
        pay_status_jul = st.number_input("Pay Status Jul", value=0)

        pay_status_june = st.number_input("Pay Status June", value=0)

    with pcol3:
        pay_status_may = st.number_input("Pay Status May", value=0)

        pay_status_april = st.number_input("Pay Status April", value=0)

with tab_bills:
    b1, b2, b3 = st.columns(3)

    with b1:
        bill_amnt_sep = st.number_input("Bill Amount Sep", value=5000.0)

        bill_amnt_aug = st.number_input("Bill Amount Aug", value=5000.0)

    with b2:
        bill_amnt_july = st.number_input("Bill Amount July", value=5000.0)

        bill_amnt_june = st.number_input("Bill Amount June", value=5000.0)

    with b3:
        bill_amnt_may = st.number_input("Bill Amount May", value=5000.0)

        bill_amnt_april = st.number_input("Bill Amount April", value=5000.0)

with tab_payments:
    pa1, pa2, pa3 = st.columns(3)

    with pa1:
        pay_amnt_sep = st.number_input("Payment Amount Sep", value=1000.0)

        pay_amnt_aug = st.number_input("Payment Amount Aug", value=1000.0)

    with pa2:
        pay_amnt_july = st.number_input("Payment Amount July", value=1000.0)

        pay_amnt_june = st.number_input("Payment Amount June", value=1000.0)

    with pa3:
        pay_amnt_may = st.number_input("Payment Amount May", value=1000.0)

        pay_amnt_april = st.number_input("Payment Amount April", value=1000.0)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# Predict
# ======================================

predict_clicked = st.button("Predict Risk", use_container_width=True)

if predict_clicked:

    pay_status_list = [
        pay_status_sep,
        pay_status_aug,
        pay_status_jul,
        pay_status_june,
        pay_status_may,
        pay_status_april
    ]

    avg_pay_delay = sum(pay_status_list) / len(pay_status_list)

    max_pay_delay = max(pay_status_list)

    credit_utilization = (
        bill_amnt_sep / limit_bal
        if limit_bal > 0
        else 0
    )

    input_df = pd.DataFrame({
        "Limit_Bal": [limit_bal],
        "Sex": [sex],
        "Education": [education],
        "Marriage": [marriage],
        "Age": [age],

        "pay_status_sep": [pay_status_sep],
        "pay_status_aug": [pay_status_aug],
        "pay_status_jul": [pay_status_jul],
        "pay_status_june": [pay_status_june],
        "pay_status_may": [pay_status_may],
        "pay_status_april": [pay_status_april],

        "bill_amnt_sep": [bill_amnt_sep],
        "bill_amnt_aug": [bill_amnt_aug],
        "bill_amnt_july": [bill_amnt_july],
        "bill_amnt_june": [bill_amnt_june],
        "bill_amnt_may": [bill_amnt_may],
        "bill_amnt_april": [bill_amnt_april],

        "pay_amnt_sep": [pay_amnt_sep],
        "pay_amnt_aug": [pay_amnt_aug],
        "pay_amnt_july": [pay_amnt_july],
        "pay_amnt_june": [pay_amnt_june],
        "pay_amnt_may": [pay_amnt_may],
        "pay_amnt_april": [pay_amnt_april],

        "avg_pay_delay": [avg_pay_delay],
        "max_pay_delay": [max_pay_delay],
        "credit_utilization": [credit_utilization]
    })

    processed_data = preprocessor.transform(input_df)

    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(processed_data)[0][1]

    # ---- Result presentation ----

    if probability < 0.30:
        risk_level = "🟢 Low Risk"
        risk_class = "low"
    elif probability < 0.70:
        risk_level = "🟠 Medium Risk"
        risk_class = "med"
    else:
        risk_level = "🔴 High Risk"
        risk_class = "high"

    marker_position = min(max(probability * 100, 0), 100)

    st.markdown(f"""
    <div class="result-card">
        <div class="section-title">📊 Prediction Result</div>
        <div class="result-grid">
            <div style="min-width:180px;">
                <div class="prob-number">{probability:.1%}</div>
                <div class="prob-label">Default probability</div>
            </div>
            <div style="flex:1; min-width:260px;">
                <div class="gauge-track">
                    <div class="gauge-marker" style="left:{marker_position}%;"></div>
                </div>
                <div class="gauge-scale">
                    <span>0%</span><span>30%</span><span>70%</span><span>100%</span>
                </div>
            </div>
            <div>
                <span class="risk-pill {risk_class}">{risk_level}</span>
            </div>
        </div>
        <div class="verdict-banner {'warn' if prediction == 1 else 'ok'}">
            {'⚠️ Customer is likely to default next month.' if prediction == 1 else '✅ Customer is unlikely to default next month.'}
        </div>
    </div>
    """, unsafe_allow_html=True)