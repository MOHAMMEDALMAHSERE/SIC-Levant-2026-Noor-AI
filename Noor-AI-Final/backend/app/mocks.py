"""Local deterministic fixtures. The scenario selector is confined to mock mode."""
from io import BytesIO
import math
import struct
import wave

from .adapters import Entry, Registry, sign_adapter, vision_adapter
from .errors import failed, unavailable
from .media import pcm_frames

SCENARIOS = {"default", "sign-unknown", "sign-failure", "stt-no-speech", "stt-unclear",
             "stt-failure", "vision-empty", "vision-unavailable", "tts-failure"}


def demo_tone():
    stream = BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "PCM"))
        samples = (int(2200 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(3200))
        wav.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return stream.getvalue()


def lookup(text, language):
    items, missing = [], []
    for position, word in enumerate(text.split()):
        if word == "تلفزيون":
            items.append(dict(position=position, source_text=word, label_id="tv", display_text=word,
                              asset_id="simulated-tv", asset_url="/media/signs/demo.mp4", mime_type="video/mp4"))
        else:
            reason = "asset_unavailable" if word == "مقطع" else "unsupported_sign"
            missing.append(dict(position=position, source_text=word, reason=reason))
    return dict(status="unsupported" if not items else "partial" if missing else "complete",
                normalized_text=" ".join(text.split()), sign_language_id=language, items=items, missing_units=missing)


def intent(text):
    command = text.strip(" ؟?!.")
    if command in {"شو قدامي", "صف الصورة", "ماذا أمامي"}:
        return dict(status="recognized", intent="describe_scene", parameters={}, clarification=None, reason=None)
    if command in {"مساعدة", "صف"}:
        return dict(status="needs_clarification", intent=None, parameters={},
                    clarification="هل تريد وصف الصورة؟", reason="ambiguous")
    return dict(status="unsupported", intent=None, parameters={}, clarification=None, reason="unsupported_command")


def mock_registry(scenario="default"):
    def sign(_path):
        if scenario == "sign-failure":
            raise failed()
        return {"status": "unknown"} if scenario == "sign-unknown" else {"status": "recognized", "label_id": "tv"}

    def transcribe(audio):
        if scenario == "stt-failure":
            raise failed()
        status = "transcribed"
        if scenario == "stt-unclear":
            status = "unintelligible"
        elif scenario == "stt-no-speech" or not any(pcm_frames(audio)):
            status = "no_speech"
        return dict(status=status, text="شو قدامي؟" if status == "transcribed" else None, language="ar")

    def frame(image):
        if scenario == "vision-unavailable":
            raise unavailable()
        objects = [] if scenario == "vision-empty" else [{"id": "chair", "box": [0.2, 0.2, 0.5, 0.7]}]
        return {"detections": objects, "image_size": list(image.size)}

    def synthesize(_text):
        if scenario == "tts-failure":
            raise failed()
        return demo_tone()

    def quality(_image):
        return {"status": "classified", "label": "usable", "advice": None}

    functions = {"sign": sign_adapter(sign, {"tv": "تلفزيون"}), "sign_lookup": lookup, "stt": transcribe,
                 "intent": intent, "vision": vision_adapter(frame), "guide": quality, "tts": synthesize}
    return Registry({k: Entry(v, "mock") for k, v in functions.items()})

