import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Solar Panel Defect Classifier",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ Solar Panel Defect Classifier")
st.write("Upload a solar panel image to detect defects.")

# -----------------------------
# Load Saved Model
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_efficientnet.keras")

model = load_model()

# -----------------------------
# Class Names
# -----------------------------
classes = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered"
]

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img = np.array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img.astype(np.float32))

    # Prediction
    with st.spinner("Analyzing..."):
        prediction = model.predict(img, verbose=0)

    predicted_idx = np.argmax(prediction[0])
    confidence = prediction[0][predicted_idx]
    predicted_class = classes[predicted_idx]

    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence:.2%}")

    if predicted_class == "Clean":
        st.success("✅ Solar panel is clean.")
    else:
        st.warning("⚠️ Defect detected.")

    st.subheader("Top 3 Predictions")

    top3 = np.argsort(prediction[0])[-3:][::-1]

    for i, idx in enumerate(top3):
        st.write(f"{i+1}. {classes[idx]} : {prediction[0][idx]:.2%}")

    with st.expander("Prediction Details"):
        for label, prob in zip(classes, prediction[0]):
            st.write(f"{label}: {prob:.2%}")