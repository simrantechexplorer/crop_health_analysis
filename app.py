
import streamlit as st
import requests
from PIL import Image
from io import BytesIO

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Crop Health Analysis",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000/predict"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f7faf7;
}

.header {
    padding: 25px;
    background: linear-gradient(120deg, #14532d, #16a34a);
    border-radius: 15px;
    color: white;
    text-align: center;
}

.header h1 {
    color: white;
    font-size: 35px;
}

.header p {
    color: #e5f5e9;
    font-size: 16px;
}

.result-card {
    padding: 22px;
    background: #e9f7ed;
    border-radius: 12px;
    border-left: 5px solid #16a34a;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🌱 Crop Health AI")

    st.write("AI-powered crop disease detection")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Page",
        ["Disease Detection", "About Project"]
    )

    st.divider()

    st.caption("Powered by PyTorch + FastAPI + Streamlit")

# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
    <h1>🌿 Crop Health Analysis System</h1>
    <p>Detect crop diseases using Artificial Intelligence
    and Deep Learning</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------- DISEASE DETECTION PAGE ----------------

if page == "Disease Detection":

    st.subheader("🔍 Upload Crop Image")

    st.write(
        "Upload a clear image of a crop leaf "
        "to identify its health condition."
    )

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:

        uploaded_file = st.file_uploader(
            "Choose a crop image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image_bytes = uploaded_file.getvalue()

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Crop Image",
                use_container_width=True
            )

    with col2:

        st.subheader("Prediction Results")

        if uploaded_file:

            st.info("Image uploaded successfully. Ready for analysis.")

            if st.button(
                "🔬 Analyze Crop",
                use_container_width=True,
                type="primary"
            ):

                with st.spinner(
                    "Analyzing image using AI model..."
                ):

                    try:

                        files = {
                            "file": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type
                            )
                        }

                        response = requests.post(
                            API_URL,
                            files=files,
                            timeout=60
                        )

                        response.raise_for_status()

                        result = response.json()

                        prediction = result.get(
                            "prediction",
                            "Unknown"
                        )

                        confidence = float(
                            result.get("confidence", 0)
                        )

                        st.success("Analysis completed!")

                        st.markdown("### 🌾 Detection Result")

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <h3>Predicted Class</h3>
                                <h2>{prediction}</h2>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.write("")

                        st.metric(
                            "Model Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            max(0.0, min(confidence / 100, 1.0))
                        )

                        if "healthy" in prediction.lower():

                            st.success(
                                "The model classified this crop as healthy."
                            )

                        else:

                            st.warning(
                                "The model detected a potential crop health issue. "
                                "Consider further inspection."
                            )

                        with st.expander("View API Response"):

                            st.json(result)

                    except requests.exceptions.ConnectionError:

                        st.error(
                            "Cannot connect to FastAPI. "
                            "Please start your backend server."
                        )

                    except requests.exceptions.Timeout:

                        st.error(
                            "Prediction request timed out. "
                            "Please try again."
                        )

                    except requests.exceptions.HTTPError as e:

                        st.error(
                            f"API returned an error: {e}"
                        )

                    except Exception as e:

                        st.error(
                            f"Something went wrong: {str(e)}"
                        )

        else:

            st.info(
                "Upload a crop image to start disease detection."
            )

# ---------------- ABOUT PAGE ----------------

elif page == "About Project":

    st.subheader("About Crop Health Analysis")

    st.write("""
    This project uses Deep Learning to identify crop diseases
    from leaf images.

    The system uses a trained Convolutional Neural Network (CNN)
    developed using PyTorch.

    The trained model is integrated with FastAPI, which provides
    prediction services to the Streamlit frontend.
    """)

    st.markdown("### Technologies Used")

    col1, col2, col3 = st.columns(3)

    col1.info("**PyTorch**\n\nDeep Learning Model")

    col2.info("**FastAPI**\n\nBackend API")

    col3.info("**Streamlit**\n\nFrontend Dashboard")

    st.markdown("### Model Information")

    st.write("""
    - Model architecture: Custom CNN
    - Framework: PyTorch
    - Dataset: PlantVillage
    - Number of classes: 38
    - Task: Crop disease classification
    """)
