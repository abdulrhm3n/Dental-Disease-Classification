
import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Dental AI | Disease Classification",
    page_icon="🦷",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>
.stApp {
    background-color: #F5F3FA;
}

h1, h2, h3 {
    color: #201B4B;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #201B4B;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #77738E;
    font-size: 16px;
}

.result-box {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border-left: 6px solid #269C9A;
    margin-top: 15px;
}

.stButton > button {
    background-color: #6254A4;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    height: 45px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #493D83;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =========================
# MODEL CONFIGURATION
# =========================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "final_dental_model.keras"
)

CLASS_NAMES = [
    "Dental_Caries",
    "Endodontically_Treated_Tooth",
    "Impacted_Third_Molar",
    "Missing_Tooth",
    "Periapical_Lesion",
    "Retained_Root",
    "Tooth_Fracture"
]

# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# =========================
# IMAGE PREPROCESSING
# =========================

def preprocess_image(image):

    image = image.convert("RGB")

    original_width, original_height = image.size

    scale = min(224 / original_width, 224 / original_height)

    new_width = max(1, int(original_width * scale))
    new_height = max(1, int(original_height * scale))

    image = image.resize((new_width, new_height))

    canvas = Image.new("RGB", (224, 224), (0, 0, 0))

    x_offset = (224 - new_width) // 2
    y_offset = (224 - new_height) // 2

    canvas.paste(image, (x_offset, y_offset))

    image_array = np.array(canvas, dtype=np.float32)

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# =========================
# HEADER
# =========================

st.markdown(
    '<div class="main-title">🦷 Dental Disease Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered classification of dental X-ray image crops</div>',
    unsafe_allow_html=True
)

st.divider()

# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.header("About the Project")

    st.write(
        "This project uses deep learning to classify "
        "seven dental conditions from pre-extracted "
        "panoramic X-ray image crops."
    )

    st.subheader("Supported Classes")

    for class_name in CLASS_NAMES:
        st.write("• " + class_name.replace("_", " "))

    st.divider()

    st.caption("Model: Weighted MobileNetV2")

# =========================
# IMAGE UPLOAD
# =========================

st.subheader("Upload Dental X-ray Crop")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Uploaded Dental Image",
            use_container_width=True
        )

    with col2:

        st.subheader("Classification")

        if st.button("Predict Disease"):

            try:

                with st.spinner("Analyzing image..."):

                    model = load_model()

                    processed_image = preprocess_image(image)

                    predictions = model.predict(
                        processed_image,
                        verbose=0
                    )[0]

                    predicted_index = int(np.argmax(predictions))

                    predicted_class = CLASS_NAMES[predicted_index]

                    confidence = float(predictions[predicted_index]) * 100

                st.markdown(
                    f"""
                    <div class="result-box">
                        <h3>Predicted Class</h3>
                        <h2>{predicted_class.replace("_", " ")}</h2>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.subheader("Class Probabilities")

                for i, class_name in enumerate(CLASS_NAMES):

                    st.write(class_name.replace("_", " "))

                    st.progress(float(predictions[i]))

                    st.write(f"{predictions[i] * 100:.2f}%")

            except Exception as e:

                st.error(f"Prediction failed: {e}")

else:

    st.info("Please upload a dental X-ray crop to start.")
    
st.divider()

st.caption(
    "Academic project demonstration only. "
    "This tool is not intended for clinical diagnosis."
)
