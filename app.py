
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Age and Gender Detection",
    page_icon="👤",
    layout="centered"
)

# ---------------- MODEL CONFIGURATION ----------------

MODEL_PATH = "best_age_gender_model.keras"

IMG_HEIGHT = 128
IMG_WIDTH = 128

gender_dict = {
    0: "Male",
    1: "Female"
}

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_prediction_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):

    # Convert RGB image to grayscale
    image = image.convert("L")

    # Resize to match training input
    image = image.resize(
        (IMG_WIDTH, IMG_HEIGHT),
        Image.Resampling.BILINEAR
    )

    # Convert image to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Normalize pixel values
    image_array = image_array / 255.0

    # Shape: (1, 128, 128, 1)
    image_array = np.expand_dims(
        image_array,
        axis=(0, -1)
    )

    return image_array


# ---------------- PREDICTION ----------------

def predict_age_gender(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # Extract gender prediction
    gender_probability = float(
        predictions["gender_out"][0][0]
    )

    gender_label = int(
        gender_probability >= 0.5
    )

    predicted_gender = gender_dict[gender_label]

    # Extract age prediction
    age_value = float(
        predictions["age_out"][0][0]
    )

    age_value = float(
        np.clip(age_value, 0, 116)
    )

    predicted_age = int(
        np.rint(age_value)
    )

    return predicted_gender, predicted_age, gender_probability


# ---------------- APPLICATION UI ----------------

st.title("👤 Age and Gender Detection")

st.write(
    "Upload a face image to predict the person's age and gender."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict Age and Gender", type="primary"):

        try:

            with st.spinner("Analyzing image..."):

                model = load_prediction_model()

                gender, age, probability = predict_age_gender(
                    model,
                    image
                )

            st.success("Prediction Completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Gender",
                    gender
                )

            with col2:
                st.metric(
                    "Predicted Age",
                    f"{age} years"
                )

            st.divider()

            st.write(
                f"Female probability: {probability * 100:.2f}%"
            )

            st.write(
                f"Male probability: {(1 - probability) * 100:.2f}%"
            )

        except Exception as e:

            st.error(f"Prediction Error: {str(e)}")

st.divider()

st.caption(
    "Age and Gender Detection using Convolutional Neural Network (CNN)"
)
