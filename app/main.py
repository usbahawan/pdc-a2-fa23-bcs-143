"""FA23-BCS-143 Food-101 classifier - FastAPI web app.

GET  /accuracy -> values from the metrics.json written by the Kaggle training run
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os

import torch
import torchvision
import torchvision.transforms as T
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)
_ckpt = torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu", weights_only=False)
CLASSES = _ckpt["classes"]
MODEL = torchvision.models.resnet50(num_classes=len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
# exactly the evaluation transform used on Kaggle (resize 256 -> center crop 224 -> ImageNet norm)
TRANSFORM = T.Compose([
    T.Resize(_ckpt.get("resize", 256)),
    T.CenterCrop(_ckpt.get("crop", 224)),
    T.ToTensor(),
    T.Normalize(_ckpt.get("mean", (0.485, 0.456, 0.406)), _ckpt.get("std", (0.229, 0.224, 0.225))),
])
del _ckpt

app = FastAPI(title="FA23-BCS-143 Food-101 classifier")


@app.get("/")
def root():
    return {"service": "food101-classifier", "student_id": METRICS["student_id"],
            "model_version": METRICS["model_version"], "endpoints": ["/accuracy", "/predict", "/metrics"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in
            ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")}


@app.get("/metrics")
def metrics():
    return METRICS


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a valid image")
    with torch.inference_mode():
        probs = torch.softmax(MODEL(TRANSFORM(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
