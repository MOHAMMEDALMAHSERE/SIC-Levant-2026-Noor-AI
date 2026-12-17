from contextlib import asynccontextmanager
from functools import partial
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, Response

from . import schemas as s
from .adapters import Calls, Registry
from .config import ROOT, VERSION, Settings
from .errors import ApiProblem, bad_output, invalid, unsupported
from .media import ImageInput, decode_image, file_bytes, pcm_frames, video_path
from .mocks import SCENARIOS, mock_registry
from .services import ask, warnings_for
from .transport import InferenceSlot, RequestBoundary, fields, problem_response


def language(value, field="language"):
    expected = "asl" if field == "sign_language_id" else "ar"
    if not isinstance(value, str) or not value.strip():
        raise invalid(field)
    if value.strip() != expected:
        raise ApiProblem(422, "UNSUPPORTED_LANGUAGE", "اللغة المطلوبة غير مدعومة.", field=field, reason="unsupported_language")
    return expected


def text_part(form, key, default=None):
    value = form.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise invalid(key)
    return value.strip()


def check_hint(form):
    if "dialect_hint" in form:
        text_part(form, "dialect_hint")
        raise ApiProblem(422, "UNSUPPORTED_LANGUAGE", "لم تُعتمد خيارات اللهجة بعد.")


def envelope(request, data, mode, warnings=()):
    return {"request_id": request.state.request_id, "data": data, "warnings": list(warnings),
            "meta": {"execution": mode, "contract_version": VERSION}}


def multipart_schema(files, strings, required):
    props = {k: {"type": "string", "format": "binary"} for k in files}
    props.update({k: {"type": "string"} for k in strings})
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}}}


def create_app(settings=None, registry=None, *, docs_enabled=True, runtime=None):
    settings = settings or Settings()
    if registry is None and settings.mode == "model":
        from .integrations import model_registry
        registry_model, runtime = model_registry(settings)
        configured = registry_model
    else:
        configured = registry if registry is not None else (mock_registry() if settings.mode == "mock" else Registry({}))
    # One bounded slot per workflow group: a slow XTTS or sign request does not block lookups or vision.
    slots = {g: InferenceSlot() for g in ("default", "sign", "tts", "assistant")}
    slot = slots["default"]

    @asynccontextmanager
    async def lifespan(_app):
        if runtime is not None:
            logging.getLogger("noor").info("model mode: warming up %s", ",".join(settings.preload))
            runtime.warmup()
        yield

    app = FastAPI(title="Noor AI", version=VERSION, redoc_url=None, lifespan=lifespan,
                  docs_url="/docs" if docs_enabled else None,
                  openapi_url="/openapi.json" if docs_enabled else None,
                  responses={status: {"model": s.ErrorEnvelope} for status in
                             (400, 413, 415, 422, 429, 500, 503)})
    app.add_middleware(RequestBoundary, settings=settings)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.origins),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Noor-Mock-Scenario"],
                       expose_headers=["X-Request-ID", "X-Contract-Version", "X-Execution-Mode"])

    @app.exception_handler(ApiProblem)
    async def public_problem(request, exc):
        return problem_response(request.state.request_id, exc)

    @app.exception_handler(RequestValidationError)
    async def input_problem(request, exc):
        issue = exc.errors()[0]
        malformed = issue["type"] == "json_invalid"
        return problem_response(request.state.request_id,
            invalid(str(issue["loc"][-1]), "malformed_json" if malformed else issue["type"], 400 if malformed else 422))

    @app.exception_handler(ResponseValidationError)
    async def output_problem(request, _exc):
        return problem_response(request.state.request_id, bad_output())

    @app.exception_handler(Exception)
    async def internal_problem(request, _exc):
        return problem_response(getattr(request.state, "request_id", "unknown"),
                                ApiProblem(500, "INTERNAL_ERROR", "تعذّر إكمال الطلب."))

    @app.exception_handler(HTTPException)
    async def http_problem(request, exc):
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "INVALID_INPUT")
        return problem_response(getattr(request.state, "request_id", "unknown"),
                                ApiProblem(exc.status_code, code, "الطلب غير متاح."))

    def calls(request):
        scenario = request.headers.get("x-noor-mock-scenario")
        if scenario is None:
            return Calls(configured)
        if registry is not None or settings.mode != "mock" or scenario not in SCENARIOS:
            raise invalid("x-noor-mock-scenario", "unsupported_scenario")
        return Calls(mock_registry(scenario))

    async def single(request, module, schema, *args):
        ctx = calls(request)
        result = await slot.run(partial(ctx.run, module, schema, *args), settings.inference_seconds)
        return envelope(request, result, ctx.execution, warnings_for(module, result))

    @app.get("/api/health", response_model=s.Envelope[s.Health])
    async def health(request: Request):
        import asyncio
        return envelope(request, await asyncio.to_thread(configured.health), "system")

    @app.post("/api/sign/recognize", response_model=s.Envelope[s.SignResult],
              openapi_extra=multipart_schema(["video"], ["sign_language_id"], ["video", "sign_language_id"]))
    async def recognize(request: Request):
        async with fields(request, {"video", "sign_language_id"}, set()) as form:
            lang = language(text_part(form, "sign_language_id"), "sign_language_id")
            video, _ = file_bytes(form["video"], "video", settings.video_limit, {".mp4": "video/mp4"})
        ctx = calls(request)
        def process():
            with video_path(video, settings) as path:
                return ctx.run("sign", s.SignResult, path, lang)
        seconds = settings.sign_seconds if runtime is not None else settings.inference_seconds
        result = await slots["sign"].run(process, seconds)
        return envelope(request, result, ctx.execution, warnings_for("sign", result))

    @app.post("/api/sign/lookup", response_model=s.Envelope[s.Lookup])
    async def sign_lookup(request: Request, body: s.LookupInput):
        language(body.language)
        return await single(request, "sign_lookup", s.Lookup, body.text, language(body.sign_language_id, "sign_language_id"))

    @app.post("/api/intent/predict", response_model=s.Envelope[s.Intent])
    async def predict(request: Request, body: s.TextInput):
        language(body.language)
        return await single(request, "intent", s.Intent, body.text)

    @app.post("/api/speech/transcribe", response_model=s.Envelope[s.Transcript],
              openapi_extra=multipart_schema(["audio"], ["language", "dialect_hint"], ["audio"]))
    async def transcribe(request: Request):
        async with fields(request, {"audio"}, {"language", "dialect_hint"}) as form:
            language(text_part(form, "language", "ar"))
            check_hint(form)
            audio, _ = file_bytes(form["audio"], "audio", settings.audio_limit, {".wav": "audio/wav"})
        pcm_frames(audio)
        return await single(request, "stt", s.Transcript, audio)

    def image_upload(form):
        data, suffix = file_bytes(form["image"], "image", settings.image_limit,
                                   {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"})
        return ImageInput(data, decode_image(data, suffix))

    @app.post("/api/vision/analyze", response_model=s.Envelope[s.Vision],
              openapi_extra=multipart_schema(["image"], [], ["image"]))
    async def analyze(request: Request):
        async with fields(request, {"image"}, set()) as form:
            image = image_upload(form)
        return await single(request, "vision", s.Vision, image)

    @app.post("/api/speech/synthesize", response_class=Response,
              responses={200: {"content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}}})
    async def synthesize(request: Request, body: s.SynthesisInput):
        language(body.language)
        if body.output_format != "wav":
            raise unsupported("output_format")
        ctx = calls(request)
        args = (body.text, body.style) if runtime is not None else (body.text,)
        audio = await slots["tts"].run(partial(ctx.run, "tts", bytes, *args), settings.synthesis_seconds)
        return Response(audio, media_type="audio/wav", headers={"X-Request-ID": request.state.request_id,
                        "X-Contract-Version": VERSION, "X-Execution-Mode": ctx.execution, "Cache-Control": "no-store"})

    @app.post("/api/assistant/ask", response_model=s.Envelope[s.Answer],
              openapi_extra=multipart_schema(["audio", "image"], ["text", "language", "dialect_hint"], []))
    async def assistant(request: Request):
        async with fields(request, set(), {"text", "audio", "image", "language", "dialect_hint"}) as form:
            if ("text" in form) == ("audio" in form):
                raise invalid(None, "exactly_one_text_or_audio", 400)
            language(text_part(form, "language", "ar"))
            if "dialect_hint" in form and "audio" not in form:
                raise invalid("dialect_hint", "requires_audio")
            check_hint(form)
            text = text_part(form, "text") if "text" in form else None
            if text is not None and len(text) > 500:
                raise invalid("text", "too_long")
            audio = None
            if "audio" in form:
                audio, _ = file_bytes(form["audio"], "audio", settings.audio_limit, {".wav": "audio/wav"})
                pcm_frames(audio)
            image = image_upload(form) if "image" in form else None
        ctx = calls(request)
        if runtime is not None:
            from .integrations.assistant import ask_model
            data, warnings = await slots["assistant"].run(partial(ask_model, ctx, runtime, text, audio, image),
                                                          settings.assistant_seconds)
        else:
            data, warnings = await slots["assistant"].run(partial(ask, ctx, text, audio, image), settings.assistant_seconds,
                                                          partial=lambda: getattr(ctx, "timeout_result", None))
        return envelope(request, data, ctx.execution, warnings)

    @app.get("/api/ready", include_in_schema=True)
    async def ready(request: Request):
        """Readiness: 200 when every enabled component is ready, otherwise 503 (body lists each state)."""
        import asyncio
        health = await asyncio.to_thread(configured.health)
        body = envelope(request, health.model_dump(), "system")
        if not health.models_ready:
            from starlette.responses import JSONResponse
            return JSONResponse(body, status_code=503, headers={"Cache-Control": "no-store"})
        return body

    @app.get("/media/signs/{name}", include_in_schema=False)
    async def sign_asset(name: str):
        """Sign clips (FileResponse supports HTTP Range requests for video seeking)."""
        if runtime is None:
            if name != "demo.mp4" or configured.entries["sign_lookup"].mode != "mock":
                raise HTTPException(404)
            return FileResponse(ROOT / "assets" / "demo.mp4", media_type="video/mp4")
        from .integrations.adapters import video_file
        path = video_file(runtime, name)
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600"})

    app.state.runtime = runtime
    app.state.settings = settings
    return app


app = create_app()

