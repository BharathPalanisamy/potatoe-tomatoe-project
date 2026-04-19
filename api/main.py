

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
import os

app = FastAPI()

origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:3100",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3100",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(__file__)
POTATO_MODEL_PATH = os.path.join(BASE_DIR, "..", "potatoes.h5")
TOMATO_MODEL_PATH = os.path.join(BASE_DIR, "..", "tomatoes.h5")

POTATO_MODEL = tf.keras.models.load_model(POTATO_MODEL_PATH)

TOMATO_MODEL = None
if os.path.exists(TOMATO_MODEL_PATH):
    TOMATO_MODEL = tf.keras.models.load_model(TOMATO_MODEL_PATH)

POTATO_CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
TOMATO_CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus",
    "Healthy",
]

MODELS_BY_CROP = {
    "potato": (POTATO_MODEL, POTATO_CLASS_NAMES),
    "tomato": (TOMATO_MODEL, TOMATO_CLASS_NAMES),
}

CONFIDENCE_THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.15

@app.get("/ping")
async def ping():
    return "Hello, I am alive"

def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data)).convert("RGB").resize((256, 256))
    # Model was trained on normalized pixel values in [0, 1].
    return np.array(image).astype(np.float32) / 255.0


def predict_with_model(model, class_names, img_batch):
    predictions = model.predict(img_batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions))
    sorted_predictions = np.sort(predictions)[::-1]
    margin = float(sorted_predictions[0] - sorted_predictions[1])

    if confidence < CONFIDENCE_THRESHOLD or margin < MARGIN_THRESHOLD:
        predicted_class = "Uncertain - Retake Image"
    else:
        predicted_class = class_names[predicted_index]

    class_probabilities = {
        class_names[i]: float(predictions[i])
        for i in range(len(class_names))
    }

    return predicted_class, confidence, class_probabilities

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    crop: str = Form("potato"),
):
    normalized_crop = crop.lower().strip()
    if normalized_crop not in MODELS_BY_CROP:
        raise HTTPException(status_code=400, detail="Invalid crop. Use 'potato' or 'tomato'.")

    model, class_names = MODELS_BY_CROP[normalized_crop]
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model for '{normalized_crop}' is not available. Train and save '{normalized_crop}es.h5' in project root.",
        )

    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)

    predicted_class, confidence, class_probabilities = predict_with_model(
        model,
        class_names,
        img_batch,
    )

    return {
        'crop': normalized_crop,
        'class': predicted_class,
        'confidence': confidence,
        'probabilities': class_probabilities
    }

if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8000)

