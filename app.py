import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model('model/flower_model.h5')

class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

st.title("🌸 Flower Classification App")

uploaded_file = st.file_uploader("Upload a flower image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.success(f"Predicted Flower: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}")