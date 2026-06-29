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
    layout="wide"
)

st.title("💳 Credit Card Default Prediction")

st.markdown("""
Predict whether a customer is likely to default on their next credit card payment.

Fill in the customer details below and click **Predict Risk**.
""")

# ======================================
# Customer Information
# ======================================

st.header("Customer Information")

col1, col2 = st.columns(2)

with col1:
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

with col2:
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

# ======================================
# Payment Status
# ======================================

st.header("Payment Status History")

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

# ======================================
# Bill Amounts
# ======================================

st.header("Bill Amounts")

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

# ======================================
# Payment Amounts
# ======================================

st.header("Payment Amounts")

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

# ======================================
# Prediction
# ======================================

if st.button("Predict Risk"):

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

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        "Default Probability",
        f"{probability:.2%}"
    )

    st.progress(float(probability))

    if probability < 0.30:
        risk_level = "🟢 Low Risk"
    elif probability < 0.70:
        risk_level = "🟠 Medium Risk"
    else:
        risk_level = "🔴 High Risk"

    st.write(f"### Risk Level: {risk_level}")

    if prediction == 1:
        st.error("Customer is likely to default next month.")
    else:
        st.success("Customer is unlikely to default next month.")