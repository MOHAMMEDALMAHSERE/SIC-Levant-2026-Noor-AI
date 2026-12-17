"""Minimal, dependency-free HTTP worker (standard library only).

Each heavy model with conflicting dependencies (XTTS, MediaPipe sign recognition) runs in its own Python
environment behind one of these workers. Workers bind to 127.0.0.1 by default, load the model once in a
background thread, serialise inference with a lock (busy -> HTTP 429) and never log request content.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

log = logging.getLogger("noor.worker")


class Worker:
    def __init__(self, name: str, loader, max_body: int):
        self.name, self.loader, self.max_body = name, loader, max_body
        self.state, self.error, self.obj, self.load_seconds = "loading", None, None, None
        self.busy = threading.Lock()
        self.token = os.environ.get("NOOR_WORKER_TOKEN", "")
        self.handlers = {}

    def load(self):
        t = time.perf_counter()
        try:
            self.obj = self.loader()
            self.state = "ready"
            self.load_seconds = round(time.perf_counter() - t, 1)
            log.warning("%s worker ready in %.1f s", self.name, self.load_seconds)
        except Exception as exc:  # noqa: BLE001
            self.state, self.error = "error", type(exc).__name__
            log.error("%s worker failed to load: %s", self.name, type(exc).__name__)
            log.debug(traceback.format_exc())

    def route(self, path):
        def deco(fn):
            self.handlers[path] = fn
            return fn
        return deco

    def serve(self, host: str, port: int):
        worker = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "noor-worker"
            sys_version = ""

            def log_message(self, *_):            # no request logging (private media)
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code, obj):
                self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

            def _authorised(self):
                return not worker.token or hmac.compare_digest(self.headers.get("X-Noor-Worker-Token", ""), worker.token)

            def do_GET(self):
                if urlparse(self.path).path != "/health":
                    return self._json(404, {"error": "not_found"})
                self._json(200, {"worker": worker.name, "state": worker.state, "error": worker.error,
                                 "load_seconds": worker.load_seconds, "busy": worker.busy.locked()})

            def do_POST(self):
                url = urlparse(self.path)
                fn = worker.handlers.get(url.path)
                if fn is None:
                    return self._json(404, {"error": "not_found"})
                if not self._authorised():
                    return self._json(403, {"error": "forbidden"})
                if worker.state != "ready":
                    return self._json(503, {"error": "model_" + worker.state})
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = -1
                if n <= 0 or n > worker.max_body:
                    return self._json(413 if n > worker.max_body else 400, {"error": "bad_length"})
                body = self.rfile.read(n)
                if not worker.busy.acquire(blocking=False):
                    return self._json(429, {"error": "busy"})
                try:
                    code, payload, ctype = fn(worker.obj, body, {k: v[-1] for k, v in parse_qs(url.query).items()})
                except Exception:  # noqa: BLE001
                    log.exception("%s inference failed", worker.name)   # stack only; request content is never logged
                    code, payload, ctype = 500, {"status": "error", "code": "inference_failed"}, None
                finally:
                    worker.busy.release()
                if ctype is None:
                    self._json(code, payload)
                else:
                    self._send(code, payload, ctype)

        threading.Thread(target=self.load, name=f"{self.name}-load", daemon=True).start()
        httpd = ThreadingHTTPServer((host, port), Handler)
        httpd.daemon_threads = True
        log.warning("%s worker listening on http://%s:%d (model loading in background)", self.name, host, port)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
