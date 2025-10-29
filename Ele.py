# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 🔹 Step 1: Load the trained model
# Hashtag: Load the model we saved after training with TimeSeriesSplit
model = joblib.load("power_model.pkl")

# 🔹 Step 2: App title and description
st.title("Household Power Consumption Predictor by Satyam")
st.markdown("""
Predict **Global Active Power (kW)** based on current environmental and appliance usage features.
⚠️ Note: This model is trained on historical data; predictions are approximate .
""")

# 🔹 Step 3: Sidebar for user input
st.sidebar.header("Input Parameters")

def user_input_features():
    # Hashtag: Collect all features needed by the model
    global_reactive_power = st.sidebar.number_input("Global Reactive Power (kW)", 0.0, 1.0, 0.2)
    voltage = st.sidebar.number_input("Voltage (V)", 220.0, 250.0, 235.0)
    global_intensity = st.sidebar.number_input("Global Intensity (A)", 0.0, 30.0, 15.0)
    sub_metering_1 = st.sidebar.number_input("Sub Metering 1 (kW)", 0.0, 50.0, 10.0)
    sub_metering_2 = st.sidebar.number_input("Sub Metering 2 (kW)", 0.0, 50.0, 10.0)
    sub_metering_3 = st.sidebar.number_input("Sub Metering 3 (kW)", 0.0, 50.0, 10.0)
    prev_hour = st.sidebar.number_input("Previous Hour Power (kW)", 0.0, 10.0, 3.0)
    prev_3hour_avg = st.sidebar.number_input("3-Hour Average Power (kW)", 0.0, 10.0, 3.0)
    hour = st.sidebar.slider("Hour of Day", 0, 23, 12)
    day = st.sidebar.slider("Day of Month", 1, 31, 15)
    month = st.sidebar.slider("Month", 1, 12, 6)
    
    # Hashtag: Create a DataFrame to match model's expected input
    data = {
        "Global_reactive_power": global_reactive_power,
        "Voltage": voltage,
        "Global_intensity": global_intensity,
        "Sub_metering_1": sub_metering_1,
        "Sub_metering_2": sub_metering_2,
        "Sub_metering_3": sub_metering_3,
        "prev_hour": prev_hour,
        "prev_3hour_avg": prev_3hour_avg,
        "hour": hour,
        "day": day,
        "month": month
    }
    features = pd.DataFrame(data, index=[0])
    return features

# 🔹 Step 4: Get user input
input_df = user_input_features()

# 🔹 Step 5: Display user input
st.subheader("User Input Parameters")
st.write(input_df)

# 🔹 Step 6: Predict using loaded model
prediction = model.predict(input_df)
st.subheader("Predicted Global Active Power (kW)")
st.write(f"{prediction[0]:.3f} kW")

# 🔹 Step 7: Optional info about model accuracy
st.caption("⚠️ Note: Model R² ≈ 0.998. Predictions are approximate and for educational use only.")
