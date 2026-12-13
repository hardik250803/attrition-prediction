
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="HR Attrition Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("HR Employee Attrition Prediction")
st.write("Predict whether an employee is likely to leave the company.")

# Load model
MODEL_PATH = Path(__file__).parent / "Attrition.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# Input form
st.subheader("Enter Employee Details")

with st.form("employee_form"):

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=30
    )

    income = st.number_input(
        "Monthly Income",
        min_value=1009,
        max_value=19999,
        value=5000
    )

    overtime = st.selectbox(
        "OverTime",
        ["Yes", "No"]
    )

    travel = st.selectbox(
        "Business Travel",
        [
            "Travel_Rarely",
            "Travel_Frequently",
            "Non-Travel"
        ]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    marital = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    submit = st.form_submit_button(
        "Predict Attrition",
        use_container_width=True
    )

# Prediction
if submit:

    # Exact feature names used during model training
    new_data = pd.DataFrame(
        [[
            age,
            income,
            overtime,
            travel,
            gender,
            marital
        ]],
        columns=[
            "Age",
            "MonthlyIncome",
            "OverTime",
            "BusinessTravel",
            "Gender",
            "MaritalStatus"
        ]
    )

    try:
        prediction = model.predict(new_data)[0]

        st.subheader("Prediction Result")

        if prediction == "Yes":
            st.error("⚠️ Employee Attrition: YES")
        else:
            st.success("✅ Employee Attrition: NO")

        # Prediction probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(new_data)[0]

            st.subheader("Prediction Probability")

            for label, probability in zip(
                model.classes_,
                probabilities
            ):
                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

        with st.expander("View Employee Details"):
            st.dataframe(new_data)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("HR Employee Attrition Prediction | Random Forest Classifier")
