
"""Sign retrieval router for integration into an existing FastAPI app."""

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

if not VIDEO_DIR.is_dir():
    raise RuntimeError(f"Video directory does not exist: {VIDEO_DIR}")


router = APIRouter(tags=["Sign Retrieval"])


class SignLookupRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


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
        print(f"Sign lookup failed: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Sign lookup failed."
        ) from exc

    videos = []
    missing_videos = list(result.get("missing_videos", []))
    video_root = VIDEO_DIR.resolve()
    base_url = str(request.base_url).rstrip("/")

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
            "url": f"{base_url}/sign-videos/{encoded_path}",
        })

    return {
        "status": result.get("status", "not_found"),
        "sign_ids": result.get("sign_ids", []),
        "videos": videos,
        "missing_units": result.get("missing_units", []),
        "missing_videos": missing_videos,
        "analysis": result.get("analysis", {})
    }
