"""Local-only production-build preview. Run with: python -m app.demo."""
from collections import deque
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from fastapi import Request
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse

from .config import MIB, ROOT, Settings
from .errors import ApiProblem
from .main import create_app
from .transport import problem_response

BUILD = ROOT.parent / "frontend" / "dist-demo"
SPA_ROUTES = {"/", "/sign-to-text", "/text-to-sign", "/assistant"}
ASSET_NAME = re.compile(r"[A-Za-z0-9_-]+-[A-Za-z0-9_-]{8,}\.(?:js|css|woff2?)\Z")
SECURITY_HEADERS = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "x-robots-tag": "noindex, nofollow, noarchive",
    "permissions-policy": "camera=(self), microphone=(self), geolocation=(), display-capture=()",
    "content-security-policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data:; media-src 'self' blob:; font-src 'self'; connect-src 'self'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
}


class DemoBoundary:
    """Global abuse budget, browser origin checks and private responses.

    This is not authentication; the future tunnel must enforce its email allowlist.
    Forwarded IPs are deliberately unused: they are not trusted identity.
    """
    def __init__(self, app, requests_per_minute=60):
        self.app = app
        self.requests_per_minute = requests_per_minute
        self.posts = deque()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def private_send(event):
            nonlocal started
            if event["type"] == "http.response.start":
                started = True
                headers = [(k, v) for k, v in event.get("headers", [])
                           if k.decode("latin1").lower() not in SECURITY_HEADERS]
                event = {**event, "headers": headers + [
                    (k.encode("ascii"), v.encode("ascii")) for k, v in SECURITY_HEADERS.items()]}
            await send(event)

        async def reject(status, code, message):
            await problem_response(uuid4().hex, ApiProblem(status, code, message))(scope, receive, private_send)

        request = Request(scope)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            host = request.headers.get("host", "").lower()
            scheme = "https" if host.endswith(".trycloudflare.com") else "http"
            origin = request.headers.get("origin")
            if ((origin is not None and origin != f"{scheme}://{host}")
                    or request.headers.get("sec-fetch-site") == "cross-site"):
                return await reject(403, "ORIGIN_REJECTED", "هذا المصدر غير مسموح.")
            now = monotonic()
            while self.posts and self.posts[0] <= now - 60:
                self.posts.popleft()
            if len(self.posts) >= self.requests_per_minute:
                return await reject(429, "DEMO_RATE_LIMIT", "انتظر دقيقة ثم حاول مجدداً.")
            self.posts.append(now)
        try:
            await self.app(scope, receive, private_send)
        except Exception:
            # FastAPI may send its sanitized 500 then re-raise. Never log request
            # content, filenames, cookies, exception text or locals in this demo.
            if not started:
                await reject(500, "INTERNAL_ERROR", "تعذّر إكمال الطلب.")


def build_files(directory):
    """Only known Vite outputs, never a general filesystem/static mount."""
    directory = Path(directory)
    if directory.is_symlink() or directory.is_junction():
        raise RuntimeError("The demo build must be a regular directory")
    if not (directory / "index.html").is_file():
        raise RuntimeError("Build the frontend first: npm.cmd run build:demo")
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink() or path.is_junction() or not path.resolve().is_relative_to(directory.resolve()):
            raise RuntimeError("Links are not allowed in the demo build")
        relative = path.relative_to(directory).as_posix()
        if path.is_dir() and relative == "assets":
            continue
        if path.is_file() and (relative == "index.html" or
                path.parent == directory / "assets" and ASSET_NAME.fullmatch(path.name)):
            files["/" + relative] = path
        else:
            raise RuntimeError("Unexpected file in demo build; rebuild with build:demo")
    if not any(name.endswith(".js") for name in files) or not any(name.endswith(".css") for name in files):
        raise RuntimeError("Incomplete demo build; rebuild with build:demo")
    return files


def create_demo_app(build_dir=BUILD):
    files = build_files(build_dir)
    # Explicit values keep NOOR_MODE / limit overrides from changing a shared demo.
    settings = Settings(mode="mock", origins=(), video_limit=20 * MIB,
                        audio_limit=10 * MIB, image_limit=5 * MIB,
                        inference_seconds=15, synthesis_seconds=20, assistant_seconds=45,
                        upload_seconds=30)
    if not settings.ffmpeg or not Path(settings.ffmpeg).is_file():
        raise RuntimeError("FFmpeg is required for validated MP4 uploads")
    app = create_app(settings, docs_enabled=False)
    app.router.redirect_slashes = False
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[
        "127.0.0.1", "localhost", "*.trycloudflare.com"], www_redirect=False)
    app.add_middleware(DemoBoundary)

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def frontend(request: Request, path: str):
        url = "/" + path
        if url in files:
            return FileResponse(files[url])
        if url.rstrip("/") in {route.rstrip("/") for route in SPA_ROUTES}:
            return FileResponse(files["/index.html"], media_type="text/html")
        # Unknown simple page URLs can show React's 404 screen. Reserved prefixes,
        # dotted paths, nested paths and API misses must never receive HTML.
        if (re.fullmatch(r"/[a-zA-Z0-9_-]+/?", url)
                and url.strip("/") not in {"api", "assets", "media", "docs", "redoc",
                    "src", "backend", "frontend", "tests", "node_modules"}
                and "text/html" in request.headers.get("accept", "")):
            return FileResponse(files["/index.html"], media_type="text/html", status_code=404)
        raise HTTPException(404)

    return app


if __name__ == "__main__":
    import uvicorn
    preview = create_demo_app()
    print("Noor mock demo: http://127.0.0.1:8000 | Stop with Ctrl+C. No tunnel started.", flush=True)
    uvicorn.run(preview, host="127.0.0.1", port=8000,
                access_log=False, proxy_headers=False, server_header=False,
                limit_concurrency=16, timeout_keep_alive=5,
                timeout_graceful_shutdown=50, log_level="warning")
