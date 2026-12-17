"""Noor AI — shared assistant orchestration (v1.0, independent integration work).

Arabic audio/text -> STT -> intent -> (vision, if the intent needs the camera) -> Arabic reply -> optional TTS.
Every stage reports its own status; a failed or missing stage never produces an invented answer.

    from assistant_pipeline import Assistant
    a = Assistant(vision=VisionService(...), stt=SpeechToText(...), nlu=IntentService(...), tts=None)
    out = a.ask(audio=wav_bytes, image=jpeg_bytes)          # or text="شو قدامي؟"

Components come from the per-owner packages (vision: Zahraa, STT/intent: Mohammad Saleh, TTS: Khuzama);
reply wording comes from hybrid_responder.py (rules only; the optional Ollama LLM is off unless you pass llm=...).
"""
from __future__ import annotations

import time
from typing import Optional

import hybrid_responder as hr


class Assistant:
    def __init__(self, vision=None, stt=None, nlu=None, tts=None, llm=None):
        self.vision, self.stt, self.nlu, self.tts = vision, stt, nlu, tts
        self.responder = hr.HybridResponder(hr.HybridConfig(), llm)

    def ask(self, audio: Optional[bytes] = None, text: Optional[str] = None, image: Optional[bytes] = None,
            speak: bool = False, emotion: str = "auto") -> dict:
        t0 = time.perf_counter()
        out = {"stages": {}}
        # 1) speech -> text
        if text is None:
            if audio is None:
                return {"status": "error", "code": "no_input", "stages": {}}
            if self.stt is None:
                return {"status": "unsupported", "code": "stt_unavailable", "stages": {}}
            s = self.stt.transcribe(audio)
            out["stages"]["stt"] = {k: v for k, v in s.items()}
            if s.get("status") != "transcribed":
                out.update(status="no_speech" if s.get("status") == "no_speech" else "error",
                           reply_ar=None, total_ms=round((time.perf_counter() - t0) * 1000, 1))
                return out
            text = s["text"]
        out["text"] = text
        # 2) text -> intent
        if self.nlu is None:
            out.update(status="unsupported", code="intent_unavailable", reply_ar=None)
            return out
        i = self.nlu.predict(text)
        out["stages"]["intent"] = i
        if i.get("status") != "ok":
            out.update(status="error", code=i.get("code", "intent_failed"), reply_ar=None)
            return out
        # 3) vision when the intent needs it
        vision = None
        VISION_INTENTS = ("describe_scene", "check_color", "read_text", "check_distance", "find_object", "check_obstacles")
        if hr.needs_vision(i) or (i.get("needs_confirmation") and i.get("raw_intent") in VISION_INTENTS):
            if image is None:
                out.update(status="needs_image", reply_ar="أحتاج صورة من الكاميرا للإجابة.", total_ms=round((time.perf_counter() - t0) * 1000, 1))
                return out
            if self.vision is None:
                out.update(status="unsupported", code="vision_unavailable", reply_ar="الرؤية غير متاحة حالياً.")
                return out
            intent = i.get("intent") if i.get("intent") != "unknown" else (i.get("raw_intent") or "describe_scene")
            vision = self.vision.analyze(image, intent if intent in VISION_INTENTS else "describe_scene",
                                         i.get("entities") or {}, internal=True)   # distances stay server-side
            out["stages"]["vision"] = {k: vision.get(k) for k in ("status", "code", "intent", "answer_ar", "found", "timing_ms")}
            if vision.get("status") == "error":
                out.update(status="error", code="vision_" + str(vision.get("code")), reply_ar=None)
                return out
        # 4) reply (rules; never invented when a stage failed - we returned above)
        reply = self.responder.respond(i, vision)
        out["reply_ar"] = reply.text
        out["stages"]["reply"] = {"source": reply.source, "rule": reply.rule, "interrupt": reply.interrupt}
        # 5) optional speech
        if speak:
            if self.tts is None:
                out["stages"]["tts"] = {"status": "unsupported"}
            else:
                out["stages"]["tts"] = {k: v for k, v in self.tts.synthesize(reply.text, emotion).items() if k != "wav_bytes"}
        out["status"] = "ok"
        out["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out
