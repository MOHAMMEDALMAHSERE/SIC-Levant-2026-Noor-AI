"""HTTP client for the isolated model workers (sign recognition and XTTS run in their own Python environments)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from ..errors import ApiProblem, failed, unavailable


class WorkerClient:
    def __init__(self, url: str, token: str = ""):
        self.url = url.rstrip("/")
        self.token = token
        self._health = (0.0, {"state": "unknown"})

    def _req(self, path, data=None, content_type="application/octet-stream", timeout=60.0):
        headers = {"Content-Type": content_type}
        if self.token:
            headers["X-Noor-Worker-Token"] = self.token
        req = urllib.request.Request(self.url + path, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
        return urllib.request.urlopen(req, timeout=timeout)     # noqa: S310 (configured local URL)

    def health(self, max_age=3.0) -> dict:
        t, cached = self._health
        if time.monotonic() - t < max_age:
            return cached
        try:
            with self._req("/health", timeout=1.5) as r:
                h = json.loads(r.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            h = {"state": "unreachable", "error": "worker_unreachable"}
        self._health = (time.monotonic(), h)
        return h

    def call(self, path, data: bytes, content_type: str, timeout: float):
        try:
            with self._req(path, data, content_type, timeout) as r:
                return r.headers.get("Content-Type", ""), r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise ApiProblem(429, "SERVER_BUSY", "الخدمة مشغولة. حاول مجدداً.") from None
            if e.code == 503:
                raise unavailable() from None
            raise failed() from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            raise unavailable() from None

    def json(self, path, payload: dict, timeout: float) -> dict:
        _, body = self.call(path, json.dumps(payload).encode("utf-8"), "application/json", timeout)
        return json.loads(body.decode("utf-8"))
