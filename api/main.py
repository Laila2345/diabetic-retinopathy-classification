"""REST API: upload a fundus image, get the predicted diabetic retinopathy grade (and a Grad-CAM heatmap)."""

import base64
import io
import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile

from retina.config import CLASS_LABELS_FR, CLASS_NAMES, DISCLAIMER
from retina.history import History
from retina.predict import Predictor, load_image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Diabetic Retinopathy Classifier",
    description="Classification du fond d'œil en 5 stades de rétinopathie diabétique (ResNet50). " + DISCLAIMER,
    version="1.1.0",
)


def model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "models/model.keras"))


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    try:
        return Predictor(model_path())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def get_history() -> History:
    return History()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": model_path().exists() or bool(os.getenv("MODEL_URL"))}


@app.get("/classes")
def classes() -> dict:
    return {"classes": [{"grade": i, "class": n, "label": CLASS_LABELS_FR[n]} for i, n in enumerate(CLASS_NAMES)]}


@app.post("/predict")
async def predict(file: UploadFile = File(...), gradcam: bool = Query(False, description="add a Grad-CAM heatmap"),
                  save: bool = Query(True, description="record the analysis in the history"),
                  predictor: Predictor = Depends(get_predictor),
                  history: History = Depends(get_history)) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB.")
    try:
        image = load_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result = predictor.predict(image)
    result["disclaimer"] = DISCLAIMER
    if gradcam:
        buffer = io.BytesIO()
        predictor.gradcam(image, result["prediction"]["grade"]).save(buffer, format="PNG")
        result["gradcam_png_base64"] = base64.b64encode(buffer.getvalue()).decode()
    if save:
        result["history_id"] = history.add(file.filename, result, image)
    return result


@app.get("/history")
def list_history(limit: int = Query(50, ge=1, le=500), history: History = Depends(get_history)) -> dict:
    return {"stats": history.stats(), "analyses": history.list(limit)}


@app.delete("/history/{entry_id}")
def delete_history_entry(entry_id: int, history: History = Depends(get_history)) -> dict:
    if not history.delete(entry_id):
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {"deleted": entry_id}


@app.delete("/history")
def clear_history(history: History = Depends(get_history)) -> dict:
    return {"deleted": history.clear()}
