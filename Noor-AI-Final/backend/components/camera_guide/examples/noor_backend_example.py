"""How to wire the guide into the Noor FastAPI backend (advisory only).

Run for a local demo:  uvicorn examples.noor_backend_example:app --port 8010
Then:  curl -F "image=@tests/data/coffee.png" http://127.0.0.1:8010/api/vision/quality
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile

from gentle_camera_guide.fastapi_adapter import advisory_for_bytes, build_router, init_guide

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_guide(str(MODEL_DIR), device="auto", threads=2)  # failure => guide unavailable, app still starts
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(build_router())  # POST /api/vision/quality, GET /api/vision/quality/health


# --- Illustration only: the REAL /api/vision/analyze lives in Noor's backend and is NOT replaced.
# Pattern to copy into it: run the detector first, then attach the advisory without blocking it.
@app.post("/demo/vision/analyze")
async def analyze_demo(image: UploadFile = File(...)):
    data = await image.read()
    detection = {"objects": [], "note": "existing detector output goes here, unchanged"}
    advisory = advisory_for_bytes(data)  # None if guide unavailable; never raises
    return {**detection, "camera_quality": advisory}
