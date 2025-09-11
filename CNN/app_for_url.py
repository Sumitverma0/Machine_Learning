# problem opposite predict while browse file should be update in next version
import streamlit as st
import numpy as np
import requests
from PIL import Image
from io import BytesIO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# ========================
# Load the trained CNN model
# ========================
MODEL_PATH = "dog_cat_cnn_model.h5"
model = load_model(MODEL_PATH)

# ========================
# Preprocessing function
# ========================
def preprocess_image(img):
    """
    Preprocesses the input image for prediction
    - Resize to 150x150 (same as training size)
    - Normalize to [0,1]
    """
    img = img.resize((150, 150))  # Resize to match training
    img_array = img_to_array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# ========================
# Prediction function
# ========================
def predict_image(img_array):
    prediction = model.predict(img_array)
    return prediction[0][0]

# ========================
# Streamlit UI
# ========================
st.title("Dog vs Cat Classifier 🐶🐱")

# Option 1: Upload image
uploaded_file = st.file_uploader("Upload an image (Dog or Cat)", type=["jpg", "jpeg", "png"])

# Option 2: Enter Image URL
image_url = st.text_input("Or paste an image URL here:")

if uploaded_file is not None:
    # Load the image from uploaded file
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = preprocess_image(image)
    prediction = predict_image(img_array)

    # Show result
    if prediction > 0.5:
        st.success("Prediction: 🐱 **Cat**")
    else:
        st.success("Prediction: 🐶 **Dog**")

elif image_url:
    try:
        # Download image from the URL
        response = requests.get(image_url)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        st.image(image, caption="Image from URL", use_column_width=True)

        img_array = preprocess_image(image)
        prediction = predict_image(img_array)

        # Show result
        if prediction > 0.5:
            st.success("Prediction: 🐱 **Cat**")
        else:
            st.success("Prediction: 🐶 **Dog**")

    except Exception as e:
        st.error(f"Failed to load image from URL: {e}")

else:
    st.info("Please upload an image or paste a URL to classify.")

st.write("Model is trained to classify **dogs** and **cats** using CNN.")
