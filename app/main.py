from fastapi import FastAPI, UploadFile, File, HTTPException
from app.utils import uploadfile_to_pil_image, predict_scene
from app.model_loader import load_model, get_model

app = FastAPI(
    title="Intel Natural Scenes API",
    description="Simple FastAPI service for scene classification (buildings, forest, glacier, mountain, sea, street).",
    version="0.1.0",
)

@app.on_event("startup")
def startup_event():
    """
    This function runs once when the FastAPI app starts.

    Here we "load the model".
    For now it's a dummy model, later it will be the real PyTorch model.
    """
    load_model("models/intel_resnet18.pt")
    print("Model loaded at startup.")

@app.get("/health")
def health_check():
    """
    Basic health check endpoint.
    Returns status=ok if the service is running.
    """
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Step 3: Use the real PyTorch model for prediction.

    - Check the file is an image.
    - Convert it to a PIL image.
    - Get the real model, class names, and device.
    - Run the model to get the predicted label and confidence.
    """
    # 1) Basic validation: check file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File is not an image.")

    try:
        # 2) Convert to PIL Image
        image = uploadfile_to_pil_image(file)
    except Exception as e:
        # If Pillow fails to read the image, it's likely corrupted or unsupported
        raise HTTPException(status_code=400, detail=f"Failed to read image: {e}")
    
    # 3) Get the real model, class names, and device
    try:
        model, class_names, device = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # 4) Run real prediction
    try:
        label, confidence = predict_scene(model, image, class_names)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    width, height = image.size

    # 5) Return structured response
    return {
        "filename": file.filename,
        "width": width,
        "height": height,
        "predicted_label": label,
        "confidence": confidence,
    }