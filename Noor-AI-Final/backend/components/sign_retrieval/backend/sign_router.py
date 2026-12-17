"""Sign retrieval router for integration into an existing FastAPI app.

v1.0 integration changes (independent testing, 13 Dec 2026) — original by Eman Sawalha:
  * Input cap configurable (SIGN_LOOKUP_MAX_CHARS, default 300): long text no longer blocks a worker (E6/N3).
  * Video URLs are relative by default (/sign-videos/<file>), so they work behind HTTPS proxies (N1).
    Set SIGN_VIDEO_URL_MODE=absolute to get the previous request.base_url form.
  * mount_sign_videos(app) helper mounts the static video folder (N4).
  * The lookup runs in FastAPI's threadpool (plain def endpoint), as before.
"""

import os
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

if __package__:
    from .sign_lookup import PROJECT_DIR as SIGN_PROJECT_DIR, lookup_signs
else:  # Supports importing sign_router when this folder is on PYTHONPATH.
    from sign_lookup import PROJECT_DIR as SIGN_PROJECT_DIR, lookup_signs


PROJECT_DIR = Path(SIGN_PROJECT_DIR).resolve()
VIDEO_DIR = (PROJECT_DIR / "videos").resolve()
MAX_CHARS = int(os.environ.get("SIGN_LOOKUP_MAX_CHARS", "300"))
URL_MODE = os.environ.get("SIGN_VIDEO_URL_MODE", "relative")        # relative | absolute
URL_PREFIX = os.environ.get("SIGN_VIDEO_URL_PREFIX", "/sign-videos").rstrip("/")

if not VIDEO_DIR.is_dir():
    raise RuntimeError(f"Video directory does not exist: {VIDEO_DIR}")


router = APIRouter(tags=["Sign Retrieval"])


def mount_sign_videos(app, path=URL_PREFIX):
    """Serve the clips (HTTP Range supported by Starlette StaticFiles)."""
    from fastapi.staticfiles import StaticFiles
    app.mount(path, StaticFiles(directory=str(VIDEO_DIR)), name="sign-videos")


class SignLookupRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


@router.post("/api/sign/lookup")
def api_sign_lookup(payload: SignLookupRequest, request: Request):
    """Retrieve sign videos for Arabic text and return browser-accessible URLs."""

    text = payload.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="The text field cannot be blank."
        )

    try:
        result = lookup_signs(text)
    except Exception as exc:
        print(f"Sign lookup failed: {type(exc).__name__}")
        raise HTTPException(
            status_code=500,
            detail="Sign lookup failed."
        ) from exc

    videos = []
    missing_videos = list(result.get("missing_videos", []))
    video_root = VIDEO_DIR.resolve()
    base = (str(request.base_url).rstrip("/") + URL_PREFIX) if URL_MODE == "absolute" else URL_PREFIX

    for item in result.get("video_paths", []):
        sign_id = item.get("sign_id")
        local_path = Path(item.get("video_path", "")).resolve()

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
            "url": f"{base}/{encoded_path}",
        })

    return {
        "status": result.get("status", "not_found"),
        "sign_ids": result.get("sign_ids", []),
        "videos": videos,
        "missing_units": result.get("missing_units", []),
        "missing_videos": missing_videos,
        "analysis": result.get("analysis", {})
    }
