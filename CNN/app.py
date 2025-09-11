import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# -----------------------------
# Load the trained model
# -----------------------------
MODEL_PATH = "dog_cat_cnn_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Title of the web app
st.title("🐶🐱 Dog vs Cat Classifier")
st.write("Upload an image and the model will predict whether it's a Dog or a Cat.")

# -----------------------------
# File uploader
# -----------------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_container_width=True)
    
    # -----------------------------
    # Preprocess the image
    # -----------------------------
    # IMPORTANT: Resize to match model training input
    img = img.resize((150, 150))  

    # Convert to numpy array
    img_array = image.img_to_array(img)

    # Add batch dimension (model expects a batch of images)
    img_array = np.expand_dims(img_array, axis=0)

    # Normalize the image (if trained with normalization)
    img_array = img_array / 255.0

    # -----------------------------
    # Make prediction
    # -----------------------------
    try:
        prediction = model.predict(img_array)

        # Binary classification: 0 = Cat, 1 = Dog
        if prediction[0][0] > 0.5:
            st.success(f"Prediction: 🐶 Dog ({prediction[0][0] * 100:.2f}% confidence)")
        else:
            st.success(f"Prediction: 🐱 Cat ({(1 - prediction[0][0]) * 100:.2f}% confidence)")

    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")

# Instructions for the user
st.info("Note: The model expects images resized to **150x150 pixels** with 3 color channels (RGB).")


