import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Hospital Bed Capacity Predictor", layout="centered")
st.title("Hospital Bed Capacity Predictor")

# --- Load model ---
MODEL_PATH = Path("models/bed_capacity_model.joblib")
if not MODEL_PATH.exists():
    st.error("models/bed_capacity_model.joblib not found. Upload your model to models/ and restart.")
    st.stop()

model = joblib.load(MODEL_PATH)

# --- Derive schema from trained model ---
# We assume the model was trained on one-hot encoded columns built from:
#   - numeric: POPULATION
#   - categoricals: OWNER_*, TRAUMA_*
# If you trained on more fields, this still works; only the 3 inputs are exposed in the UI here.
feature_cols = list(getattr(model, "feature_names_in_", []))
if not feature_cols:
    st.error("The trained model does not expose feature_names_in_. Retrain with a scikit-learn estimator that sets it.")
    st.stop()

owner_values = sorted([c.replace("OWNER_", "") for c in feature_cols if c.startswith("OWNER_")])
trauma_values = sorted([c.replace("TRAUMA_", "") for c in feature_cols if c.startswith("TRAUMA_")])

# If training created an 'Unknown' bucket, keep it available.
if not owner_values:
    owner_values = ["Unknown"]
if not trauma_values:
    trauma_values = ["Unknown"]

# --- Inputs (driven by the model's own categories) ---
pop_min = 100
pop_max = 2_000_000
population = st.number_input("County Population", min_value=pop_min, max_value=pop_max, value=50_000, step=1_000)

owner = st.selectbox("Owner Type", owner_values, index=0)
trauma = st.selectbox("Trauma Level", trauma_values, index=0)

# --- Build one-hot row aligned to model columns ---
raw_row = pd.DataFrame(
    [[population, owner, trauma]],
    columns=["POPULATION", "OWNER", "TRAUMA"]
)

# One-hot only the exposed categoricals; keep everything else at 0 then set POPULATION.
# Start with all-zero frame in the trained feature order for perfect alignment.
x = pd.DataFrame([np.zeros(len(feature_cols))], columns=feature_cols, dtype=float)

# Set numeric feature(s) if present
if "POPULATION" in x.columns:
    x.loc[0, "POPULATION"] = float(population)

# Set categorical dummies if present
owner_col = f"OWNER_{owner}"
if owner_col in x.columns:
    x.loc[0, owner_col] = 1.0
elif any(c.startswith("OWNER_") for c in x.columns):
    # If user-picked owner isn't in training columns, fall back to an 'Unknown' bucket if it exists.
    unk = "OWNER_Unknown"
    if unk in x.columns:
        x.loc[0, unk] = 1.0

trauma_col = f"TRAUMA_{trauma}"
if trauma_col in x.columns:
    x.loc[0, trauma_col] = 1.0
elif any(c.startswith("TRAUMA_") for c in x.columns):
    unk = "TRAUMA_Unknown"
    if unk in x.columns:
        x.loc[0, unk] = 1.0

# --- Predict ---
# If the model supports predict_proba, show probability; otherwise show class only.
try:
    proba = model.predict_proba(x)[0][1]
except Exception:
    proba = None
pred_class = int(model.predict(x)[0])

label = "High Capacity (Above Average Beds)" if pred_class == 1 else "Low Capacity (Below Average Beds)"
if proba is not None:
    st.success(f"Prediction: {label} | Probability: {proba:.2%}")
else:
    st.success(f"Prediction: {label}")

# --- Diagnostics (helps you confirm the input is changing) ---
with st.expander("Diagnostics (for troubleshooting)"):
    st.write("Non-zero features being sent to the model:")
    nz = x.T[x.T[0] != 0.0]
    st.dataframe(nz.rename(columns={0: "value"}))
    st.caption("If changing the dropdowns or population does not change the non-zero features above, "
               "the selected category likely wasn't present in training. Use the provided options.")
