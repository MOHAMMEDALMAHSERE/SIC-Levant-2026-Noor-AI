"""Single-origin production server: compiled React app + API + real models.

    python -m app.server            (NOOR_MODE defaults to "model" here)

Reuses the hardened demo boundary (security headers, CSP, same-origin POST check, global POST budget,
no request logging, restricted build-file serving). Configuration is environment-only:

    NOOR_HOST (127.0.0.1)  NOOR_PORT (8000)  NOOR_ALLOWED_HOSTS ("127.0.0.1,localhost")
    NOOR_PUBLIC_ORIGINS    extra browser origins allowed to POST, e.g. https://noor.example.org
    NOOR_POSTS_PER_MINUTE (120)  NOOR_BUILD_DIR (frontend/dist-demo)  NOOR_TRUST_PROXY ("0")

Binding to 0.0.0.0 (containers) is allowed but the site must then be put behind HTTPS and an access
control layer before it is reachable from the internet. Nothing is published by this module.
"""
import os
import re
from pathlib import Path

from fastapi import Request
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse

from . import demo
from .config import ROOT, Settings, _csv
from .main import create_app

BUILD = Path(os.getenv("NOOR_BUILD_DIR", ROOT.parent / "frontend" / "dist-demo"))


class ProductionBoundary(demo.DemoBoundary):
    """Same protections as the demo boundary; POST origins may also come from NOOR_PUBLIC_ORIGINS."""
    def __init__(self, app, requests_per_minute=120, origins=()):
        super().__init__(app, requests_per_minute)
        self.origins = set(origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and self.origins:
            headers = dict(scope.get("headers") or [])
            origin = headers.get(b"origin", b"").decode("latin1")
            if origin in self.origins or any(
                    o.startswith("https://*.") and origin.startswith("https://")
                    and origin[8:].lower().endswith(o[9:].lower()) for o in self.origins):
                # A configured public origin behind an HTTPS proxy: rewrite to the same-origin form the
                # parent check expects, without trusting any other forwarded header.
                host = headers.get(b"host", b"").decode("latin1").lower()
                if origin.split("://", 1)[-1].lower() == host:
                    scope = {**scope, "headers": [(k, v) for k, v in scope["headers"] if k != b"origin"]}
        await super().__call__(scope, receive, send)


def create_server_app(build_dir=BUILD, settings=None):
    files = demo.build_files(build_dir)
    settings = settings or Settings(mode=os.getenv("NOOR_MODE", "model"), origins=(), upload_seconds=60)
    if not settings.ffmpeg or not Path(settings.ffmpeg).is_file():
        raise RuntimeError("FFmpeg is required for validated MP4 uploads (set NOOR_FFMPEG)")
    app = create_app(settings, docs_enabled=False)
    app.router.redirect_slashes = False
    hosts = list(_csv("NOOR_ALLOWED_HOSTS", "127.0.0.1,localhost"))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts, www_redirect=False)
    app.add_middleware(ProductionBoundary, requests_per_minute=int(os.getenv("NOOR_POSTS_PER_MINUTE", 120)),
                       origins=_csv("NOOR_PUBLIC_ORIGINS"))

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def frontend(request: Request, path: str):
        url = "/" + path
        if url in files:
            return FileResponse(files[url])
        if url.rstrip("/") in {r.rstrip("/") for r in demo.SPA_ROUTES}:
            return FileResponse(files["/index.html"], media_type="text/html")
        if (re.fullmatch(r"/[a-zA-Z0-9_-]+/?", url)
                and url.strip("/") not in {"api", "assets", "media", "docs", "redoc", "src", "backend",
                                           "frontend", "tests", "node_modules", "components", "workers"}
                and "text/html" in request.headers.get("accept", "")):
            return FileResponse(files["/index.html"], media_type="text/html", status_code=404)
        raise HTTPException(404)

    return app


if __name__ == "__main__":
    import uvicorn
    host, port = os.getenv("NOOR_HOST", "127.0.0.1"), int(os.getenv("NOOR_PORT", "8000"))
    server = create_server_app()
    print(f"Noor AI ({server.state.settings.mode} mode): http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
          " | models load in the background, see /api/health | stop with Ctrl+C", flush=True)
    uvicorn.run(server, host=host, port=port, access_log=False, server_header=False,
                proxy_headers=os.getenv("NOOR_TRUST_PROXY", "0") == "1", forwarded_allow_ips="127.0.0.1",
                limit_concurrency=32, timeout_keep_alive=5, timeout_graceful_shutdown=30, log_level="warning")
