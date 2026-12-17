"""Map the team components' native outputs to the website's Pydantic contracts (NOOR_MODE=model).

No prediction is ever invented here: a failed or unavailable component raises an ApiProblem, an
"unknown" result stays unknown, and fields the model did not produce stay empty.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..errors import ApiProblem, failed, invalid, unavailable
from .runtime import Runtime

VISION_INTENTS = ("describe_scene", "check_color", "read_text", "check_distance", "find_object", "check_obstacles")
GUIDE_ADVICE_AR = {  # short accessible wording (prompt section 7); the model's own text is kept as fallback
    "blurry": "الصورة غير واضحة، حاول تثبيت الهاتف.",
    "too_dark": "الإضاءة ضعيفة، حاول الانتقال إلى مكان أكثر إضاءة.",
    "uncertain": "لم نتمكن من التأكد من جودة الصورة.",
}
SAFE_VIDEO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.mp4\Z")


# ---------------------------------------------------------------------- Gentle Camera Guide
def camera_quality(rt: Runtime, image) -> dict:
    """Advisory result; never raises (an unavailable guide must not block vision)."""
    try:
        guide = rt.get("guide")
        r = guide.analyze(image.data)
    except ApiProblem:
        return {"status": "unavailable", "label": None, "advice": None}
    except Exception:  # noqa: BLE001
        return {"status": "unavailable", "label": None, "advice": None}
    if r.get("status") == "classified":
        label = r.get("label")
        advice = None if label == "usable" else GUIDE_ADVICE_AR.get(label) or (r.get("advice") or {}).get("ar")
        return {"status": "classified", "label": label, "advice": advice}
    if r.get("status") == "uncertain":
        return {"status": "uncertain", "label": None, "advice": GUIDE_ADVICE_AR["uncertain"]}
    return {"status": "unavailable", "label": None, "advice": None}


# ---------------------------------------------------------------------- vision (Zahraa)
def vision_public(raw: dict, image, quality: dict | None = None) -> dict:
    """VisionService result -> website Vision schema (normalized boxes, no metric distances)."""
    w, h = image.size
    dets = []
    for o in raw.get("objects") or []:
        box = o.get("bbox")
        if not box or len(box) != 4:
            continue                      # pseudo-objects (e.g. a wall from depth) have no box
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(v) / d)) for v, d in zip(box, (w, h, w, h)))
        if x1 >= x2 or y1 >= y2:
            continue
        conf = o.get("confidence")
        dets.append({"detection_id": f"d{len(dets) + 1}", "label_id": str(o.get("label") or "object"),
                     "display_text": str(o.get("label_ar") or o.get("label") or "شيء"),
                     "score": None if conf is None else max(0.0, min(1.0, float(conf))),
                     "bbox": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
                     "direction": o.get("direction"), "proximity": o.get("proximity")})
    out = {"status": "analyzed" if dets else "no_detections", "image": {"width": w, "height": h},
           "detections": dets, "description": (raw.get("answer_ar") or None)}
    if quality is not None:
        out["camera_quality"] = quality
    return out


def vision_call(rt: Runtime, image, intent="describe_scene", entities=None, internal=False) -> dict:
    vs = rt.get("vision")
    r = vs.analyze(image.data, intent if intent in VISION_INTENTS else "describe_scene", entities or {},
                   internal=internal)
    if r.get("status") == "error":
        code = r.get("code")
        if code in ("decode_failed", "invalid_dimensions", "empty", "too_large", "invalid_input"):
            raise invalid("image", "invalid_image")
        raise failed()
    return r


# ---------------------------------------------------------------------- speech + intent (Mohammad Saleh)
def transcript(rt: Runtime, audio: bytes) -> dict:
    r = rt.get("stt").transcribe(audio)
    st = r.get("status")
    if st == "transcribed":
        return {"status": "transcribed", "text": r["text"], "language": "ar", "score": r.get("confidence"),
                "_raw": r}
    if st == "no_speech":
        return {"status": "no_speech", "text": None, "language": "ar", "score": None, "_raw": r}
    code = r.get("code")
    if code in ("decode_failed", "empty_input", "invalid_input"):
        raise invalid("audio", "undecodable_audio")
    if code in ("too_long", "too_large"):
        raise invalid("audio", "duration")
    raise failed()


def intent_raw(rt: Runtime, text: str) -> dict:
    r = rt.get("intent").predict(text)
    if r.get("status") == "error":
        raise invalid("text", r.get("code") or "invalid_value")
    return r


def intent_public(raw: dict) -> dict:
    entities = {k: v for k, v in (raw.get("entities") or {}).items() if isinstance(v, str)}
    score = raw.get("confidence")
    score = None if score is None else round(float(score), 4)
    if raw.get("is_emergency") or raw.get("intent") == "emergency_stop":
        return {"status": "recognized", "intent": "emergency_stop", "parameters": {}, "score": score,
                "clarification": None, "reason": None}
    if raw.get("command_id"):
        return {"status": "recognized", "intent": raw["command_id"], "parameters": entities, "score": score,
                "clarification": None, "reason": None}
    if raw.get("needs_confirmation") and raw.get("suggested_canonical"):
        return {"status": "needs_clarification", "intent": None, "parameters": {}, "score": score,
                "clarification": f"هل تقصد: {raw['suggested_canonical']}؟", "reason": "low_confidence"}
    return {"status": "unsupported", "intent": None, "parameters": {}, "score": score,
            "clarification": None, "reason": "unsupported_command"}


# ---------------------------------------------------------------------- sign retrieval (Eman)
def lookup_public(rt: Runtime, text: str, language: str) -> dict:
    sl = rt.get("sign_lookup")
    try:
        r = sl.lookup_signs(text)
    except Exception:  # noqa: BLE001
        raise failed() from None
    analysis = r.get("analysis") or {}
    files = {v["sign_id"]: Path(v["video_path"]).name for v in r.get("video_paths") or []}
    meanings, sources = {}, {}
    for ph in analysis.get("recognized_phrases") or []:
        meanings.setdefault(ph["sign_id"], ph.get("meaning") or ph["sign_id"])
        sources.setdefault(ph["sign_id"], (ph.get("matched_text") or ph.get("phrase") or "").strip())
    items, missing, emitted = [], [], set()
    pos = 0
    for w in analysis.get("word_analysis") or []:
        status, word = w.get("status"), w.get("word") or ""
        if status == "ignored":
            continue
        if status in ("recognized_with_video", "recognized_without_video"):
            new = [s for s in w.get("matched_sign_ids") or [] if s not in emitted]
            if not new:
                continue                      # word already covered by a multi-word phrase
            for sid in new:
                emitted.add(sid)
                f = files.get(sid)
                if f and SAFE_VIDEO.fullmatch(f):
                    items.append({"position": pos, "source_text": sources.get(sid) or word, "label_id": sid,
                                  "display_text": meanings.get(sid, sid), "asset_id": sid,
                                  "asset_url": "/media/signs/" + f, "mime_type": "video/mp4"})
                else:
                    missing.append({"position": pos, "source_text": sources.get(sid) or word,
                                    "reason": "asset_unavailable"})
                pos += 1
        else:
            missing.append({"position": pos, "source_text": word, "reason": "unsupported_sign"})
            pos += 1
    # semantic matches that do not align with a single word (rare) are appended in result order
    for sid in r.get("sign_ids") or []:
        if sid not in emitted and sid in files and SAFE_VIDEO.fullmatch(files[sid]):
            emitted.add(sid)
            items.append({"position": pos, "source_text": sources.get(sid) or meanings.get(sid, sid), "label_id": sid,
                          "display_text": meanings.get(sid, sid), "asset_id": sid,
                          "asset_url": "/media/signs/" + files[sid], "mime_type": "video/mp4"})
            pos += 1
    if pos == 0:                              # only stop-words / nothing usable
        missing = [{"position": 0, "source_text": " ".join(text.split())[:120], "reason": "unsupported_sign"}]
    status = "unsupported" if not items else "partial" if missing else "complete"
    return {"status": status, "sign_language_id": language, "normalized_text": " ".join(text.split()),
            "items": items, "missing_units": missing}


def video_file(rt: Runtime, name: str) -> Path | None:
    if not SAFE_VIDEO.fullmatch(name):
        return None
    base = (rt.root / "sign_retrieval" / "backend" / "videos").resolve()
    p = (base / name).resolve()
    if p.parent != base or not p.is_file():
        return None
    return p


# ---------------------------------------------------------------------- sign recognition worker (Mohammed Ali)
_ARABIC = None


def _arabic(rt: Runtime) -> dict:
    global _ARABIC
    if _ARABIC is None:
        f = rt.root / "vocabulary" / "recognition_arabic_labels_verified_names_only.json"
        try:
            _ARABIC = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _ARABIC = {}
    return _ARABIC


def sign_public(rt: Runtime, video: bytes, language: str, timeout: float) -> dict:
    _, body = rt.worker("sign").call("/recognize?try_rotations=" + ("1" if rt.settings.sign_rotations else "0"),
                                     video, "video/mp4", timeout)
    try:
        r = json.loads(body.decode("utf-8"))
    except ValueError:
        raise failed() from None
    st = r.get("status")
    if st == "recognized":
        gloss = str(r.get("label"))
        ar = _arabic(rt).get(gloss) or r.get("arabic")
        return {"sign_language_id": language, "status": "recognized", "reason": None,
                "prediction": {"label_id": gloss, "display_text": ar or gloss, "gloss": gloss,
                               "score": round(float(r.get("confidence", 0.0)), 4)}}
    if st == "unknown":
        reason = {"no_hands": "no_hands", "too_few_hand_frames": "no_hands",
                  "low_confidence": "low_confidence"}.get(r.get("reason"), "unrecognized")
        return {"sign_language_id": language, "status": "unknown", "prediction": None, "reason": reason}
    if r.get("code") in ("decode_failed", "invalid_input", "too_long", "too_large"):
        raise invalid("video", "undecodable_video")
    raise failed()


# ---------------------------------------------------------------------- XTTS worker (Khuzama)
def speech_audio(rt: Runtime, text: str, style: str, timeout: float) -> bytes:
    ctype, body = rt.worker("tts").call("/synthesize", json.dumps({"text": text, "emotion": style}).encode("utf-8"),
                                        "application/json", timeout)
    if not ctype.startswith("audio/wav"):
        raise failed()
    return body
