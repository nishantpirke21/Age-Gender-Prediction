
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

st.title("👤 Age and Gender Detection")
st.write("Upload a face image to predict age and gender.")



# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #172554);
    color: #ffffff;
}

/* Main heading */
h1 {
    color: #60a5fa !important;
    text-align: center;
    font-weight: 800;
}

/* Subheadings */
h2, h3 {
    color: #93c5fd !important;
}

/* Description */
p {
    color: #cbd5e1;
}

/* Upload section */
[data-testid="stFileUploader"] {
    background: #1e293b;
    border: 1px dashed #60a5fa;
    border-radius: 12px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    color: white;
    border: none;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

/* Image corners */
[data-testid="stImage"] img {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

MODEL_PATH = "best_model.keras"

@st.cache_resource
def load_detection_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model

try:
    model = load_detection_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):

    # Get model input dimensions automatically
    input_shape = model.input_shape

    height = input_shape[1]
    width = input_shape[2]
    channels = input_shape[3]

    if channels == 1:
        image = image.convert("L")
    else:
        image = image.convert("RGB")

    image = image.resize((width, height))

    img_array = np.array(image, dtype=np.float32)

    img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ---------------- PREDICTION ----------------

def predict_image(image):

    img_array = preprocess_image(image)

    predictions = model.predict(img_array, verbose=0)

    # Handle multiple model outputs
    if isinstance(predictions, dict):
        outputs = predictions
    elif isinstance(predictions, (list, tuple)):
        outputs = dict(zip(model.output_names, predictions))
    else:
        st.error("Expected separate age and gender model outputs.")
        return None

    # Identify output heads using their names
    gender_key = next(
        (k for k in outputs if "gender" in k.lower()),
        None
    )

    age_key = next(
        (k for k in outputs if "age" in k.lower()),
        None
    )

    # Fallback to the original output order:
    # first output = gender, second output = age
    if gender_key is None or age_key is None:
        if len(outputs) < 2:
            st.error("Could not identify age and gender outputs.")
            return None

        gender_key = list(outputs.keys())[0]
        age_key = list(outputs.keys())[1]

    gender_probability = float(
        np.array(outputs[gender_key]).flatten()[0]
    )

    predicted_age = float(
        np.array(outputs[age_key]).flatten()[0]
    )

    # Gender classification
    if gender_probability > 0.5:
        gender = "Female"
    else:
        gender = "Male"

    confidence = max(
        gender_probability,
        1 - gender_probability
    ) * 100

    return gender, predicted_age, confidence


# ---------------- STREAMLIT USER INTERFACE ----------------

uploaded_file = st.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Predict Age and Gender", type="primary"):

        with st.spinner("Analyzing image..."):

            try:
                result = predict_image(image)

                if result is not None:

                    gender, age, confidence = result

                    st.subheader("Prediction Results")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Predicted Gender",
                            gender
                        )

                    with col2:
                        st.metric(
                            "Predicted Age",
                            f"{age:.0f} years"
                        )

                    st.metric(
                        "Gender Confidence",
                        f"{confidence:.2f}%"
                    )

            except Exception as e:
                st.error(f"Prediction error: {e}")

