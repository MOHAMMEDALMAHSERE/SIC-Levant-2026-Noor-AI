"""Noor AI - Vision API (FastAPI).

Run:
    uvicorn vision_api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health                      -> models + device
    POST /vision/process              multipart form:
                                         image   : the camera frame (jpg/png)
                                         payload : JSON string = IntentResult.to_dict() from stt-model.py,
                                                   or at least {"intent": "...", "entities": {...}}
                                       -> unified vision JSON (see noor_vision.py)
    POST /vision/{intent}             same, intent taken from the URL (entities optional in `payload`)

Example (Python client):
    import requests, json
    r = requests.post("http://localhost:8000/vision/process",
                      files={"image": open("frame.jpg", "rb")},
                      data={"payload": json.dumps({"intent": "find_object", "entities": {"object": "door"}})})
    print(r.json()["answer_ar"])
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from noor_vision import VISION_INTENTS, VisionConfig, VisionProcessor

STATE = {}


def _config_from_env() -> VisionConfig:
    cfg = VisionConfig()
    if os.getenv("NOOR_DEPTH_MODE"):
        cfg.depth_mode = os.environ["NOOR_DEPTH_MODE"]          # metric_indoor | metric_outdoor | relative | midas | none
    if os.getenv("NOOR_WEIGHTS"):
        cfg.trained_weights = os.environ["NOOR_WEIGHTS"]        # trained YOLOE-26n from the v7 notebook
    if os.getenv("NOOR_SPECIALIST"):
        cfg.specialist_weights = os.environ["NOOR_SPECIALIST"]  # optional fine-tuned stairs/door model
    if os.getenv("NOOR_OCR"):
        cfg.ocr_engine = os.environ["NOOR_OCR"]                 # easyocr | paddle
    if os.getenv("NOOR_USE_BLIP") == "0":
        cfg.use_blip = False
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "vp" not in STATE:                                       # tests can inject a processor
        STATE["vp"] = VisionProcessor(_config_from_env())
    yield


app = FastAPI(title="Noor AI Vision", version="1.0", lifespan=lifespan)


def _parse(payload: Optional[str]) -> dict:
    if not payload:
        return {}
    try:
        data = json.loads(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"payload is not valid JSON: {e}")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="payload must be a JSON object")
    return data


@app.get("/health")
def health():
    vp = STATE.get("vp")
    return {"status": "ok" if vp else "loading", "intents": list(VISION_INTENTS),
            "models": vp.model_info() if vp else None}


@app.post("/vision/process")
async def process(image: UploadFile = File(...), payload: Optional[str] = Form(None), frame_id: Optional[str] = Form(None)):
    nlu = _parse(payload)
    if not nlu.get("intent"):
        raise HTTPException(status_code=400, detail="payload.intent is required")
    data = await image.read()
    return STATE["vp"].process(data, nlu, frame_id=frame_id)


@app.post("/vision/{intent}")
async def process_intent(intent: str, image: UploadFile = File(...), payload: Optional[str] = Form(None),
                         frame_id: Optional[str] = Form(None)):
    if intent not in VISION_INTENTS:
        raise HTTPException(status_code=404, detail=f"unknown intent '{intent}'. Use one of {list(VISION_INTENTS)}")
    nlu = _parse(payload)
    nlu["intent"] = intent
    data = await image.read()
    return STATE["vp"].process(data, nlu, frame_id=frame_id)
