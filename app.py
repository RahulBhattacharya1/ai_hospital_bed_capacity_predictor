import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/bed_capacity_model.joblib")

st.title("Hospital Bed Capacity Predictor")

# User input
population = st.number_input("County Population", min_value=100, max_value=1000000, value=50000)
owner = st.selectbox("Owner Type", ["NON-PROFIT", "PROPRIETARY", "GOVERNMENT", "OTHER"])
trauma = st.selectbox("Trauma Level", ["NOT AVAILABLE", "LEVEL I", "LEVEL II", "LEVEL III", "PEDIATRIC LEVEL II"])

# Prepare input row
df_input = pd.DataFrame([[population, owner, trauma]],
                        columns=["POPULATION", "OWNER", "TRAUMA"])
df_input = pd.get_dummies(df_input).reindex(columns=model.feature_names_in_, fill_value=0)

# Prediction
pred = model.predict(df_input)[0]
result = "High Capacity (Above Average Beds)" if pred == 1 else "Low Capacity (Below Average Beds)"

st.success(f"Prediction: {result}")
