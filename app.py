import streamlit as st
import pandas as pd
import joblib


# Load trained model
model = joblib.load("churn_random_forest.pkl")


# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# Title
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a telecom customer is likely to churn.")


# Customer inputs
col1, col2 = st.columns(2)


with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure_months = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=24
    )

    contract_type = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Mailed check",
            "Electronic check",
            "Bank transfer",
            "Credit card"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )


with col2:

    internet_service = st.selectbox(
        "Internet Service",
        ["Fiber optic", "No", "DSL"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["No", "No internet service", "Yes"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No", "No internet service", "Yes"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No", "No internet service", "Yes"]
    )

    avg_monthly_gb_usage = st.number_input(
        "Average Monthly GB Usage",
        min_value=0.0,
        value=100.0
    )

    num_support_calls = st.number_input(
        "Number of Support Calls",
        min_value=0,
        value=1
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1500.0
    )

    avg_charge_per_month = st.number_input(
        "Average Charge Per Month",
        min_value=0.0,
        value=70.0
    )

    support_calls_per_month = st.number_input(
        "Support Calls Per Month",
        min_value=0.0,
        value=0.1
    )


# Prediction
if st.button("🔮 Predict Churn"):

    input_data = pd.DataFrame([{

        "Age": age,
        "Gender": gender,
        "Senior_Citizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure_Months": tenure_months,
        "Contract_Type": contract_type,
        "Payment_Method": payment_method,
        "Paperless_Billing": paperless_billing,
        "Phone_Service": phone_service,
        "Multiple_Lines": multiple_lines,
        "Internet_Service": internet_service,
        "Online_Security": online_security,
        "Tech_Support": tech_support,
        "Streaming_TV": streaming_tv,
        "Streaming_Movies": streaming_movies,
        "Avg_Monthly_GB_Usage": avg_monthly_gb_usage,
        "Num_Support_Calls": num_support_calls,
        "Monthly_Charges": monthly_charges,
        "Total_Charges": total_charges,
        "Avg_Charge_Per_Month": avg_charge_per_month,
        "Support_Calls_Per_Month": support_calls_per_month

    }])


    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]


    st.divider()


    if prediction == 1:

        st.error("⚠️ Customer is likely to churn")

    else:

        st.success("✅ Customer is unlikely to churn")


    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )