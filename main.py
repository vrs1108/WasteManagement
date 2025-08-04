from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import tensorflow as tf
import numpy as np
import uvicorn
import io

# Constants
IMZ_SIZE = 128
CLASS_NAMES = ['plastic', 'organic', 'recyclable', 'hazardous']

# Load the model
model = tf.keras.models.load_model("waste_classifier_model.h5")

# Image preprocessing
def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((IMZ_SIZE, IMZ_SIZE))
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = img_array / 255.0  # Normalize
    return np.expand_dims(img_array, axis=0)

# Create FastAPI app
app = FastAPI(title="Waste Classifier API")

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        input_data = preprocess_image(image_bytes)
        prediction = model.predict(input_data)
        class_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100
        result = {
            "prediction": CLASS_NAMES[class_index],
            "confidence": round(confidence, 2)
        }
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
