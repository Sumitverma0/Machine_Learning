import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the trained Random Forest model
with open("RF_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load the exact feature columns used during training
with open("model_columns.pkl", "rb") as file:
    model_columns = pickle.load(file)

st.title("📱 Mobile Phone Price Predictor")
st.write("Enter the specifications below to predict the mobile phone price:")

# Input fields
storage = st.number_input("Storage (GB)", min_value=4, max_value=1024, value=128, step=1)
ram = st.number_input("RAM (GB)", min_value=1, max_value=32, value=8, step=1)
screen_size = st.number_input("Screen Size (inches)", min_value=4.0, max_value=10.0, value=6.5, step=0.1)
camera = st.number_input("Camera (MP)", min_value=2.0, max_value=200.0, value=50.0, step=1.0)
battery = st.number_input("Battery Capacity (mAh)", min_value=1000, max_value=10000, value=5000, step=100)

# Identify brand dummy columns
brand_columns = [col for col in model_columns if col.startswith("Brand_")]

# Extract brand names from columns
other_brands = [col.replace("Brand_", "") for col in brand_columns]

# Add Apple manually as the base category
brand_options = ["Apple"] + other_brands

# Dropdown for selecting brand
selected_brand = st.selectbox("Brand", brand_options)

# Prepare input dictionary with base features
input_dict = {
    "Storage": storage,
    "RAM": ram,
    "Screen Size (inches)": screen_size,
    "Camera (MP)": camera,
    "Battery Capacity (mAh)": battery
}

# Handle brand encoding
for brand_col in brand_columns:
    if selected_brand == "Apple":
        # Apple is base brand → all dummy columns set to 0
        input_dict[brand_col] = 0
    else:
        # Selected non-Apple brand → set matching column to 1, others to 0
        input_dict[brand_col] = 1 if brand_col == f"Brand_{selected_brand}" else 0

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Reorder columns to match training
input_df = input_df.reindex(columns=model_columns, fill_value=0)

# Prediction
if st.button("Predict Price"):
    predicted_price = model.predict(input_df)[0]
    st.success(f"Predicted Price: **${predicted_price:,.2f}**")
