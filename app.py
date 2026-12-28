import streamlit as st
import pandas as pd
import joblib
import json
from tensorflow.keras.models import load_model


# -----------------------------------
# Load saved model and preprocessing
# -----------------------------------

model = load_model("upi_fraud_ann.keras")
preprocessor = joblib.load("preprocessor.pkl")

with open("config.json", "r") as f:
    config = json.load(f)

threshold = config["threshold"]


# -----------------------------------
# Streamlit page
# -----------------------------------

st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="🔐",
    layout="centered"
)

st.title("🔐 UPI Fraud Detection System")

st.write(
    "Enter the transaction details below to check whether "
    "the transaction is potentially fraudulent."
)


# -----------------------------------
# Transaction inputs
# -----------------------------------

transaction_type = st.selectbox(
    "Transaction Type",
    ["P2P", "P2M", "Bill Payment", "Recharge"]
)

amount_inr = st.number_input(
    "Transaction Amount (₹)",
    min_value=0.0,
    value=1000.0
)

location = st.selectbox(
    "Location",
    ["Delhi", "Mumbai", "Bangalore", "Hyderabad",
     "Chennai", "Kolkata", "Pune", "Other"]
)

device_type = st.selectbox(
    "Device Type",
    ["Android", "iOS", "Web"]
)

network_type = st.selectbox(
    "Network Type",
    ["4G", "5G", "WiFi"]
)

hour = st.slider(
    "Transaction Hour",
    min_value=0,
    max_value=23,
    value=14
)

is_new_device = st.selectbox(
    "Is New Device?",
    [0, 1]
)

is_new_beneficiary = st.selectbox(
    "Is New Beneficiary?",
    [0, 1]
)

failed_attempts = st.number_input(
    "Failed Attempts",
    min_value=0,
    value=0
)

account_age_days = st.number_input(
    "Account Age (Days)",
    min_value=0,
    value=365
)

transactions_last_24h = st.number_input(
    "Transactions in Last 24 Hours",
    min_value=0,
    value=5
)

avg_transaction_amount_30d = st.number_input(
    "Average Transaction Amount - Last 30 Days (₹)",
    min_value=0.0,
    value=1000.0
)

distance_from_usual_location_km = st.number_input(
    "Distance From Usual Location (km)",
    min_value=0.0,
    value=5.0
)

day = st.number_input(
    "Day of Month",
    min_value=1,
    max_value=31,
    value=15
)

month = st.number_input(
    "Month",
    min_value=1,
    max_value=12,
    value=9
)

day_of_week = st.number_input(
    "Day of Week (0 = Monday, 6 = Sunday)",
    min_value=0,
    max_value=6,
    value=0
)


# -----------------------------------
# Prediction
# -----------------------------------

if st.button("🔍 Check Transaction"):

    input_data = pd.DataFrame([{
        "transaction_type": transaction_type,
        "amount_inr": amount_inr,
        "location": location,
        "device_type": device_type,
        "network_type": network_type,
        "hour": hour,
        "is_new_device": is_new_device,
        "is_new_beneficiary": is_new_beneficiary,
        "failed_attempts": failed_attempts,
        "account_age_days": account_age_days,
        "transactions_last_24h": transactions_last_24h,
        "avg_transaction_amount_30d": avg_transaction_amount_30d,
        "distance_from_usual_location_km": distance_from_usual_location_km,
        "day": day,
        "month": month,
        "day_of_week": day_of_week
    }])


    # Preprocess input
    input_processed = preprocessor.transform(input_data)


    # ANN prediction
    probability = model.predict(
        input_processed,
        verbose=0
    )[0][0]


    # Apply threshold
    if probability >= threshold:

        st.error("🚨 FRAUDULENT TRANSACTION")

    else:

        st.success("✅ NORMAL TRANSACTION")


    st.write(
        f"Fraud Probability: **{probability * 100:.2f}%**"
    )

    st.write(
        f"Decision Threshold: **{threshold:.2f}**"
    )