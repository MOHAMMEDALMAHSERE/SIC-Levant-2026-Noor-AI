"""FastAPI wrapper for the SignLanguageProject retrieval module.

Run from the project root with:
    python -m uvicorn sign_api:app --host 0.0.0.0 --port 8000

The SQLite database stores sign metadata and relative video paths. The actual
MP4 files remain in the project's videos/ directory and are served over HTTP.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sign_lookup import PROJECT_DIR, lookup_signs

PROJECT_DIR = Path(PROJECT_DIR).resolve()
VIDEO_DIR = (PROJECT_DIR / "videos").resolve()
DB_PATH = PROJECT_DIR / "signs.db"

if not VIDEO_DIR.is_dir():
    raise RuntimeError(f"Video directory does not exist: {VIDEO_DIR}")

app = FastAPI(
    title="Sign Language Retrieval API",
    version="1.0.0",
    description="Arabic text-to-sign retrieval with browser-accessible MP4 URLs.",
)

# Set FRONTEND_ORIGINS to the exact frontend origins when they differ from
# the local Vite defaults. Example: FRONTEND_ORIGINS="http://localhost:5173"
_default_origins = "http://localhost:5173,http://127.0.0.1:5173"
allowed_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# The browser requests videos using URLs such as http://localhost:8000/videos/food.mp4
app.mount(
    "/videos",
    StaticFiles(directory=str(VIDEO_DIR)),
    name="videos",
)


class SignLookupRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health_check():
    """Basic status check for the API and its local resources."""
    return {
        "status": "ok",
        "database_exists": DB_PATH.is_file(),
        "video_directory_exists": VIDEO_DIR.is_dir(),
    }


@app.post("/api/sign/lookup")
def api_sign_lookup(payload: SignLookupRequest, request: Request):
    """Find signs for Arabic text and return URLs the browser can play."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="The text field cannot be blank.")

    try:
        result = lookup_signs(text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        # Keep the server error visible in its logs while returning a safe
        # generic response to the frontend.
        print(f"Sign lookup failed: {exc}")
        raise HTTPException(status_code=500, detail="Sign lookup failed.") from exc

    videos = []
    missing_videos = list(result.get("missing_videos", []))
    video_root = VIDEO_DIR.resolve()
    base_url = str(request.base_url).rstrip("/")

    for item in result.get("video_paths", []):
        sign_id = item.get("sign_id")
        local_path = Path(item.get("video_path", "")).resolve()

        # Only publish files located inside this project's videos directory.
        try:
            relative_path = local_path.relative_to(video_root)
        except ValueError:
            if sign_id and sign_id not in missing_videos:
                missing_videos.append(sign_id)
            continue

        if not local_path.is_file():
            if sign_id and sign_id not in missing_videos:
                missing_videos.append(sign_id)
            continue

        encoded_path = quote(relative_path.as_posix(), safe="/")
        videos.append({
            "sign_id": sign_id,
            "url": f"{base_url}/videos/{encoded_path}",
        })

    return {
        "status": result.get("status", "not_found"),
        "sign_ids": result.get("sign_ids", []),
        "videos": videos,
        "missing_units": result.get("missing_units", []),
        "missing_videos": missing_videos,
    }
