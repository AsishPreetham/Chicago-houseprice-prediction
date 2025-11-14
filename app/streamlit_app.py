import streamlit as st
import numpy as np
import joblib
import pandas as pd

st.set_page_config(page_title="Chicago House Price Predictor", page_icon="🏙️", layout="centered")

st.title("🏙️ Chicago House Price Predictor")
st.write("Use the sidebar to enter house details, then click **Predict** to see the estimated price.")

# Load model and scaler
model = joblib.load("models/rf_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.sidebar.header("🏠 Enter House Details")

# Input fields (8 features)
bedroom = st.sidebar.slider("Bedrooms", 1, 6, 3)
space = st.sidebar.number_input("Space (sqft)", 500, 10000, 2500)
room = st.sidebar.slider("Rooms", 1, 10, 5)
lot = st.sidebar.number_input("Lot Size", 200, 10000, 1000)
tax = st.sidebar.number_input("Tax Amount", 0, 20000, 5000)
bathroom = st.sidebar.slider("Bathrooms", 1, 5, 2)
garage = st.sidebar.selectbox("Garage (0 = No, 1 = Yes)", [0, 1])
condition = st.sidebar.slider("Condition (0 = Poor, 1 = Average, 2 = Excellent)", 0, 2, 1)

# Combine into a DataFrame
input_data = pd.DataFrame([{
    'bedroom': bedroom,
    'space': space,
    'room': room,
    'lot': lot,
    'tax': tax,
    'bathroom': bathroom,
    'garage': garage,
    'condition': condition
}])

# Add a Predict button
if st.sidebar.button("🔮 Predict"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    # Convert to full dollars (multiply by 10,000)
    full_dollars = prediction * 10000
    formatted_price = f"${full_dollars:,.0f}"

    st.subheader("💰 Predicted House Price:")
    st.success(formatted_price)

    st.write("**Based on the following inputs:**")
    st.dataframe(input_data)
else:
    st.info("👉 Adjust the inputs and click **Predict** to see the result.")
