"""Smart Vision & Voice Assistant with the real components (NOOR_MODE=model).

audio --(Mohammad Saleh STT)--> text --(intent + entities)--> [camera image]
      --(Gentle Camera Guide advisory, Nour) + (vision / OCR, Zahraa)--> grounded Arabic reply
      (shared hybrid_responder rules; optional LLM wording only if NOOR_LLM is set).
Speech output is requested separately by the client (/api/speech/synthesize, Khuzama's XTTS worker).

Every stage reports its own status. A failed or missing stage never produces invented objects, text,
distances or hazards.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..errors import ApiProblem
from ..schemas import Answer, Stage, StageError, Warning
from . import adapters as A

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="noor-assist")
ASK_IMAGE = "أحتاج صورة من الكاميرا لهذا السؤال. شغّل الكاميرا ثم أعد السؤال."
REPEAT = "لم أسمعك بوضوح، أعد السؤال من فضلك أو اكتبه."
VISION_FAILED = "فهمت سؤالك، لكن تعذّر تحليل الصورة الآن. حاول مرة أخرى."


def _err(problem: ApiProblem) -> StageError:
    return StageError(code=problem.code, message=problem.message, retryable=problem.retryable)


def ask_model(calls, rt, text, audio, image):
    calls.modes.add("model")
    rt._add_paths()
    stt, nlp, guide, vision, reply = (Stage(stage=s) for s in ("stt", "intent", "camera_quality", "vision", "response"))
    stages = [stt, nlp, guide, vision, reply]
    transcript, intent_name, params, evidence, quality, source = None, None, {}, None, None, None
    warnings: list[Warning] = []
    stt_conf = 1.0

    def answer(status, message):
        return Answer(status=status, transcript=transcript, input_text=text, intent=intent_name,
                      parameters=params, response_text=message, vision=evidence, stages=stages,
                      camera_quality=quality, response_source=source), warnings

    # 1) speech -> text
    if audio is not None:
        try:
            spoken = A.transcript(rt, audio)
        except ApiProblem as p:
            stt.status, stt.error = "failed", _err(p)
            if p.status in (400, 413, 415, 422):
                raise
            return answer("partial", "تعذّر التعرّف على الكلام الآن. يمكنك كتابة السؤال.")
        if spoken["status"] != "transcribed":
            stt.status = "needs_clarification"
            warnings.append(Warning(code="NO_SPEECH", message="لم يُلتقط كلام واضح.", stage="stt"))
            return answer("needs_clarification", REPEAT)
        stt.status = "completed"
        text = transcript = spoken["text"]
        stt_conf = float(spoken.get("score") or 0.0)

    # 2) intent + entities
    try:
        raw = A.intent_raw(rt, text)
    except ApiProblem as p:
        nlp.status, nlp.error = "failed", _err(p)
        if p.status in (400, 413, 415, 422):
            raise
        return answer("partial", "تعذّر فهم الطلب الآن. حاول مرة أخرى.")
    raw = dict(raw, stt_confidence=stt_conf)
    pub = A.intent_public(raw)
    nlp.status = {"recognized": "completed", "needs_clarification": "needs_clarification",
                  "unsupported": "unsupported"}[pub["status"]]
    intent_name, params = pub["intent"], pub["parameters"]

    import hybrid_responder as hr
    wants_vision = hr.needs_vision(raw) or (raw.get("needs_confirmation") and raw.get("raw_intent") in A.VISION_INTENTS)
    vision_internal = None
    if wants_vision:
        if image is None:
            warnings.append(Warning(code="MISSING_IMAGE", message="شغّل الكاميرا لهذا الطلب.", stage="vision"))
            return answer("needs_clarification", ASK_IMAGE)
        # 3) Gentle Camera Guide (advisory, in parallel) + vision
        q_future = _POOL.submit(A.camera_quality, rt, image) if "guide" in rt.settings.enabled else None
        vint = raw.get("command_id") or raw.get("raw_intent") or "describe_scene"
        if raw.get("is_emergency"):
            vint = "check_obstacles"
        try:
            vision_internal = A.vision_call(rt, image, vint, raw.get("entities") or {}, internal=True)
            vision.status = "completed"
            evidence = A.vision_public(vision_internal, image)
        except ApiProblem as p:
            vision.status, vision.error = "failed", _err(p)
            warnings.append(Warning(code="PARTIAL_RESULT", message=p.message, stage="vision"))
            vision_internal = None
        if q_future is not None:
            try:
                quality = q_future.result(timeout=30)
            except Exception:  # noqa: BLE001
                quality = {"status": "unavailable", "label": None, "advice": None}
            guide.status = "completed" if quality["status"] != "unavailable" else "failed"
            if quality.get("advice") and quality.get("label") in ("blurry", "too_dark"):
                warnings.append(Warning(code="CAMERA_QUALITY", message=quality["advice"], stage="camera_quality"))
        if vision_internal is None:
            source = "fallback"
            reply.status = "completed"
            return answer("partial", VISION_FAILED)

    # 4) grounded reply (rules first; LLM only if configured, and only from the vision summary)
    llm = rt.llm()
    responder = hr.HybridResponder(hr.HybridConfig(use_llm=llm is not None), llm)
    r = responder.respond(raw, vision_internal)
    reply.status, source = "completed", r.source
    status = "needs_clarification" if (r.rule or "").startswith(("ask_confirm", "unknown")) else "completed"
    return answer(status, r.text)
