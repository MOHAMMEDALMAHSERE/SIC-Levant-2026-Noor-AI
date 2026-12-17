"""Minimal example of wiring the router into a FastAPI app (illustration; Noor's real app is not replaced).
Run:  uvicorn example_app:app --port 8020     then POST /api/sign/lookup {"text": "أريد الماء"}"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sign_router import router as sign_router, mount_sign_videos

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
app.include_router(sign_router)
mount_sign_videos(app)          # serves /sign-videos/<file>.mp4 with HTTP Range
