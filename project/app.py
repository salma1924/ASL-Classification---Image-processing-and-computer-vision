# deployment/app.py
# Run with: streamlit run deployment/app.py

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2

# Dynamically set CLASS_NAMES based on the actual classes used in training
# This list should match the `class_names` variable from the Colab notebook
CLASS_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

st.title("ASL Hand Sign Classifier")
st.write("Capture an image of an ASL hand sign (A–Z) to classify it.")

model_choice = st.selectbox(
    "Choose Model",
    ["Transfer Learning (MobileNetV2)", "CNN from Scratch"]
)

model_path = (
    "models/tl_mobilenetv2_final.keras"
    if "Transfer" in model_choice
    else "models/cnn_scratch_final.keras"
)
model = load_model(model_path)

camera_image = st.camera_input("Take a picture")

if camera_image:
    img = Image.open(camera_image).convert("RGB").resize(IMG_SIZE)
    st.image(img, caption="Captured Image", use_column_width=True)

    arr = np.array(img, dtype=np.float32) / 255.0 # Scale to [0, 1]

    # Apply MobileNetV2 specific preprocessing if that model is selected
    if "Transfer" in model_choice:
        arr = mobilenet_v2.preprocess_input(arr * 255.0) # Scales to [-1, 1]

    arr = arr[np.newaxis, ...]  # add batch dimension

    probs = model.predict(arr, verbose=0)[0]
    top_idx = np.argsort(probs)[::-1][:5]

    st.subheader("Prediction")
    st.write(f"**Letter: {CLASS_NAMES[top_idx[0]]}** — Confidence: {probs[top_idx[0]]*100:.1f}%")

    st.subheader("Top-5 Probabilities")
    for i in top_idx:
        st.write(f"{CLASS_NAMES[i]}: {probs[i]*100:.2f}%")
        st.progress(float(probs[i]))