import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Constants
IMZ_SIZE = 128
CLASS_NAMES = ['plastic', 'organic', 'recyclable', 'hazardous']  # Adjust if your dataset differs

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("waste_classifier_model.h5")

model = load_model()

# Preprocess image
def preprocess_image(img):
    img = img.resize((IMZ_SIZE, IMZ_SIZE))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0  # Rescale
    return np.expand_dims(img_array, axis=0)  # Add batch dimension

# Streamlit UI
st.title("Waste Classification App")
st.write("Upload an image to classify it as plastic, organic, recyclable, or hazardous.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.write("Classifying...")
    input_data = preprocess_image(image)
    prediction = model.predict(input_data)
    class_index = np.argmax(prediction)
    class_name = CLASS_NAMES[class_index]
    confidence = float(np.max(prediction)) * 100

    st.success(f"Prediction: **{class_name}** ({confidence:.2f}% confidence)")
