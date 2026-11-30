from fastapi import FastAPI, UploadFile, File
from PIL import Image
from io import BytesIO

from predict import predict_image

app = FastAPI(
    title="Crop Health Analysis API",
    description="AI-based Crop Disease Detection",
    version="1.0"
)

@app.get("/")
def home():
    return {
        "message": "Crop Health Analysis API is running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Validate image file
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg"
    ]:
        return {"error": "Please upload a valid image"}

    # Read uploaded image
    image_bytes = await file.read()

    image = Image.open(BytesIO(image_bytes))

    # Call trained model
    result = predict_image(image)

    return {
        "filename": file.filename,
        "prediction": result["prediction"],
        "confidence": result["confidence"]
    }