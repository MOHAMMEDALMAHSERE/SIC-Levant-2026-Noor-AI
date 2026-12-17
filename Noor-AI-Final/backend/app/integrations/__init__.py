"""Real-model integration layer (NOOR_MODE=model). See runtime.py for component ownership."""
from pathlib import Path

from ..adapters import Entry, Registry
from . import adapters as A
from .runtime import Runtime


def model_registry(settings):
    rt = Runtime(settings)
    guide_on = "guide" in settings.enabled

    def strip(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    functions = {
        "sign": lambda path, language: A.sign_public(rt, Path(path).read_bytes(), language, settings.sign_seconds),
        "sign_lookup": lambda text, language: A.lookup_public(rt, text, language),
        "stt": lambda audio: strip(A.transcript(rt, audio)),
        "intent": lambda text: A.intent_public(A.intent_raw(rt, text)),
        "vision": lambda image: A.vision_public(A.vision_call(rt, image), image,
                                               A.camera_quality(rt, image) if guide_on else None),
        "guide": lambda image: A.camera_quality(rt, image),
        "tts": lambda text, style="auto": A.speech_audio(rt, text, style, settings.synthesis_seconds),
    }
    entries = {k: Entry(v, "model") for k, v in functions.items() if k in settings.enabled}
    return Registry(entries, runtime=rt), rt
