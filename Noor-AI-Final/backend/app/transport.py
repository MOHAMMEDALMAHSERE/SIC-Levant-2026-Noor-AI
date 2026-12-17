"""Bound requests before JSON/multipart parsers allocate memory. Keep public errors small."""
import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartParser, MultiPartException
from starlette.responses import JSONResponse

from .config import MIB, VERSION
from .errors import ApiProblem, invalid, unsupported


def problem_response(request_id, problem):
    return JSONResponse(status_code=problem.status, headers={"Cache-Control": "no-store"}, content={
        "request_id": request_id, "contract_version": VERSION,
        "error": {"code": problem.code, "message": problem.message, "details": problem.details,
                  "retryable": problem.retryable}})


class RequestBoundary:
    def __init__(self, app, settings):
        self.app = app
        self.upload_seconds = settings.upload_seconds
        self.profiles = {
            "/api/sign/recognize": ("multipart/form-data", settings.video_limit + MIB),
            "/api/speech/transcribe": ("multipart/form-data", settings.audio_limit + MIB),
            "/api/vision/analyze": ("multipart/form-data", settings.image_limit + MIB),
            "/api/assistant/ask": ("multipart/form-data", settings.audio_limit + settings.image_limit + MIB),
            **{p: ("application/json", 65536) for p in
               ("/api/sign/lookup", "/api/intent/predict", "/api/speech/synthesize")},
        }
        self.reading = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        profile = self.profiles.get(scope["path"]) if scope["method"] == "POST" else None
        health = scope["path"] == "/api/health" and scope["method"] == "GET"
        if not (profile or health):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        owns_slot = False
        try:
            if scope["query_string"]:
                raise invalid(None, "unexpected_query", 400)
            if profile and headers.get("content-type", "").split(";")[0].lower().strip() != profile[0]:
                raise unsupported("content-type")
            limit = profile[1] if profile else 0
            if profile and self.reading:
                raise ApiProblem(429, "SERVER_BUSY", "الخدمة مشغولة. حاول مجدداً.")
            if profile:
                owns_slot = self.reading = True
            body = bytearray()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.upload_seconds if self.upload_seconds is not None else None
            declared = headers.get("content-length")
            if declared and (not declared.isascii() or not declared.isdecimal() or len(declared) > 18):
                raise invalid(None, "invalid_content_length", 400)
            while True:
                if declared and int(declared) > limit:
                    raise invalid(None, "unexpected_body", 400) if health else ApiProblem(413, "PAYLOAD_TOO_LARGE", "حجم الطلب كبير.")
                if deadline is None:
                    event = await receive()
                else:
                    try:
                        event = await asyncio.wait_for(receive(), max(0, deadline - loop.time()))
                    except TimeoutError:
                        raise ApiProblem(408, "UPLOAD_TIMEOUT", "انتهت مهلة إرسال الطلب.") from None
                if event["type"] == "http.disconnect":
                    return
                chunk = event.get("body", b"")
                if len(body) + len(chunk) > limit:
                    raise invalid(None, "unexpected_body", 400) if health else ApiProblem(413, "PAYLOAD_TOO_LARGE", "حجم الطلب كبير.")
                body.extend(chunk)
                if not event.get("more_body"):
                    break
            delivered = False

            async def replay():
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            async def send_private(event):
                if event["type"] == "http.response.start" and profile:
                    headers_out = [(k, v) for k, v in event.get("headers", []) if k.lower() != b"cache-control"]
                    event = {**event, "headers": [*headers_out, (b"cache-control", b"no-store")]}
                await send(event)

            await self.app(scope, replay, send_private)
        except ApiProblem as exc:
            await problem_response(request_id, exc)(scope, receive, send)
        finally:
            if owns_slot:
                self.reading = False


class InferenceSlot:
    """Keep capacity reserved until a timed-out worker really finishes."""
    def __init__(self):
        self.active = None

    async def run(self, function, seconds, partial=None):
        if self.active is not None and not self.active.done():
            raise ApiProblem(429, "SERVER_BUSY", "الخدمة مشغولة. حاول مجدداً.")
        task = asyncio.create_task(asyncio.to_thread(function))
        self.active = task
        task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=seconds)
        except TimeoutError:
            if partial and (result := partial()) is not None:
                return result
            raise ApiProblem(503, "INFERENCE_TIMEOUT", "انتهت مهلة المعالجة.") from None


@asynccontextmanager
async def fields(request, required, optional):
    parser = MultiPartParser(request.headers, request.stream(), max_files=2, max_fields=5, max_part_size=4096)
    # The ASGI boundary already caps all bytes. Avoid disk spooling of private uploads.
    parser.spool_max_size = 0
    try:
        form = await parser.parse()
    except (MultiPartException, MultipartParseError, ValueError):
        raise invalid(None, "malformed_multipart", 400) from None
    try:
        keys = [key for key, _ in form.multi_items()]
        if len(keys) != len(set(keys)):
            raise invalid(None, "duplicate_field", 400)
        for key in keys:
            if key not in required | optional:
                raise invalid(key, "extra_field")
        for key in required:
            if key not in form:
                raise invalid(key, "required")
        yield form
    finally:
        await form.close()

