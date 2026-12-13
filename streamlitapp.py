from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "Attrition.pkl"

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊")
st.title("Employee Attrition Prediction")
st.write("Enter employee details to get a prediction from your saved model.")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not MODEL_PATH.exists():
    st.error("Attrition.pkl was not found. Put it in the same folder as streamlitapp.py.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as e:
    st.error("Could not load Attrition.pkl. Check that it is a valid saved model and that package versions match.")
    st.exception(e)
    st.stop()

with st.form("prediction_form"):
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Monthly Income", min_value=0, value=5000, step=100)
    overtime = st.selectbox("OverTime", ["No", "Yes"])
    travel = st.selectbox("BusinessTravel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("MaritalStatus", ["Single", "Married", "Divorced"])
    submitted = st.form_submit_button("Predict Attrition", use_container_width=True)

if submitted:
    # These feature names and their order must match the model's training data.
    employee = pd.DataFrame([{
        "Age": age,
        "MonthlyIncome": income,
        "OverTime": overtime,
        "BusinessTravel": travel,
        "Gender": gender,
        "MaritalStatus": marital,
    }])

    try:
        result = model.predict(employee)[0]
        st.subheader("Prediction")
        if str(result).strip().lower() == "yes":
            st.error("Predicted Attrition: Yes")
        else:
            st.success("Predicted Attrition: No")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(employee)[0]
            st.caption("Model probability estimates")
            st.dataframe(
                pd.DataFrame({
                    "Class": model.classes_,
                    "Probability (%)": [round(float(p) * 100, 2) for p in probabilities],
                }),
                hide_index=True,
                use_container_width=True,
            )
    except Exception as e:
        st.error("Prediction failed. The input feature names/types may not match the model used during training.")
        st.exception(e)

st.caption("Predictions are estimates and should not be the sole basis for employment decisions.")
