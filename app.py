"""Streamlit app for classifying an uploaded aerial image as bird or drone."""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Keep the trained MobileNetV2 checkpoint in the project's models folder.
MODEL_PATH = Path(__file__).parent / "models" / "mobilenetv2_best.keras"
IMAGE_SIZE = (224, 224)


@st.cache_resource
def load_trained_model():
    """Load the saved model once and reuse it across Streamlit reruns."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Copy mobilenetv2_best.keras "
            "from your Google Drive project folder into the local models folder."
        )
    return tf.keras.models.load_model(MODEL_PATH)


st.set_page_config(page_title="Bird or Drone Classifier", page_icon="🦅")
st.title("Aerial Bird vs Drone Classifier")
st.write("Upload an aerial image and the model will predict whether it shows a bird or a drone.")

# Load the best MobileNetV2 model saved during training.
try:
    model = load_trained_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()

# Let the user choose an image from their device.
uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Convert the uploaded image to RGB and show it in the app.
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Match the model's image size and convert pixel values to [0, 1].
    resized_image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(resized_image, dtype=np.float32) / 255.0
    image_batch = np.expand_dims(image_array, axis=0)

    # The model outputs the drone score: values >= 0.5 mean drone.
    with st.spinner("Classifying image..."):
        drone_score = float(model.predict(image_batch, verbose=0)[0][0])

    if drone_score >= 0.5:
        prediction = "Drone"
        confidence = drone_score
    else:
        prediction = "Bird"
        confidence = 1.0 - drone_score

    # Display the predicted class and its confidence score.
    st.subheader(f"Prediction: {prediction}")
    st.metric("Confidence", f"{confidence:.1%}")
