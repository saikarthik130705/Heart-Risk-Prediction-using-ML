import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("cardiac_model.pkl", "rb"))

st.set_page_config(page_title="Cardiac Risk Predictor", page_icon="🫀")

st.title("🫀 Cardiac Risk Prediction System")
st.write("Predict heart disease risk based on age and lifestyle habits")

st.markdown("---")

# User Inputs
age = st.number_input("Age", min_value=18, max_value=100)

smoking = st.selectbox("Do you smoke?", ["No", "Yes"])
alcohol = st.selectbox("Do you consume alcohol?", ["No", "Yes"])
exercise = st.selectbox("Do you exercise regularly?", ["No", "Yes"])

bp = st.number_input("Blood Pressure (mm Hg)", min_value=80, max_value=200)
chol = st.number_input("Cholesterol Level (mg/dL)", min_value=100, max_value=400)

# Encode
smoking = 1 if smoking == "Yes" else 0
alcohol = 1 if alcohol == "Yes" else 0
exercise = 1 if exercise == "Yes" else 0

# Predict
if st.button("Predict Cardiac Risk"):
    input_data = np.array([[age, smoking, alcohol, exercise, bp, chol]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.error(f"High risk of cardiac disease\n\nRisk Probability: {probability*100:.2f}%")
    else:
        st.success(f"Low risk of cardiac disease\n\nRisk Probability: {probability*100:.2f}%")