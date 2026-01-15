import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load model (cached)
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("mobilenetv2_mango_quality.h5")
    return model

model = load_model()

class_names = ["Good", "Medium", "Bad"]

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

st.title("🍋 Mango Quality Classification System")
st.write("Upload a mango image to predict its quality grade.")

uploaded_file = st.file_uploader(
    "Choose a mango image", 
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.subheader("Prediction Result")
    st.write(f"**Quality Grade:** {predicted_class}")
