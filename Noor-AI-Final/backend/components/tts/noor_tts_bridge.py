"""XttsSpeaker - drop-in replacement for noor_app.Speaker that speaks with the fine-tuned XTTS voice.

Same interface as Speaker:  say(text, interrupt=False)   (+ optional reply=<hybrid_responder.Reply>)
  * picks one of the 4 emotions (calm / warning / cheerful / sad) from the Reply
  * streams audio to the speakers as it is generated (first audio in ~0.5 s on a T4 GPU)
  * blocks until playback ends, so STT.begin_speaking()/end_speaking() in noor_app still wrap the speech correctly
  * interrupt=True cuts the current speech immediately (hazard alerts, emergencies)
  * if XTTS cannot be loaded (no GPU, missing files) or fails while speaking, it falls back to `fallback` (e.g. pyttsx3)

Usage (see noor_app_xtts.patch):   python noor_app.py --camera 0 --xtts C:\\noor\\handoff_package
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Optional

logger = logging.getLogger("noor_tts")

APOLOGY_WORDS = ("للأسف", "آسف", "اسف", "ما قدرت", "ما قدرنا")


def pick_emotion(text: str, reply=None) -> str:
    """Map a hybrid_responder Reply (or just text) to an emotion. Default = calm. Edit freely."""
    if reply is not None:
        urgent = (getattr(reply, "priority", "") == "emergency"
                  or bool(getattr(reply, "interrupt", False))
                  or getattr(reply, "action", None) in ("stop", "sos")
                  or getattr(reply, "source", "") == "alert")
        if urgent:
            return "warning"
        if getattr(reply, "source", "") == "smalltalk":
            return "cheerful"
    if any(w in (text or "") for w in APOLOGY_WORDS):
        return "sad"
    return "calm"


class SoundDevicePlayer:
    """Plays an iterable of float32 chunks (mono, 24 kHz) as they arrive. Stops when `cancel` is set."""

    def __init__(self, samplerate: int = 24000):
        self.sr = samplerate

    def play(self, chunks, cancel: threading.Event) -> None:
        import numpy as np
        import sounddevice as sd            # already a dependency of stt_model.py
        with sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32") as out:
            for ch in chunks:
                if cancel.is_set():
                    break
                out.write(np.asarray(ch, dtype="float32").reshape(-1, 1))


class XttsSpeaker:
    def __init__(self, package_dir: str, fallback=None, player=None, tts=None, warmup: bool = True):
        self.fallback = fallback
        self.player = player or SoundDevicePlayer()
        self._lock = threading.Lock()        # one voice at a time (commands, monitor and emergencies all call say())
        self._cancel = threading.Event()
        self.tts = tts
        if self.tts is None:
            try:
                if package_dir not in sys.path:
                    sys.path.insert(0, package_dir)
                from tts_inference import ArabicEmotionalTTS
                self.tts = ArabicEmotionalTTS(os.path.join(package_dir, "model"), os.path.join(package_dir, "refs"))
                logger.info("XTTS ready. emotions=%s", self.tts.emotions)
            except Exception as e:          # no GPU / missing model / library error
                logger.warning("XTTS unavailable (%s) -> fallback speaker", e)
                self.tts = None
        if self.tts is not None and warmup:
            threading.Thread(target=self._warmup, daemon=True, name="xtts-warmup").start()

    def _warmup(self) -> None:
        """First generation is slow (kernels, caches). Do it once in the background at start-up."""
        try:
            with self._lock:
                for _ in self.tts.stream("مرحبا", self._emotion_or_default("calm")):
                    pass
        except Exception:
            logger.exception("XTTS warm-up failed (continuing)")

    def _emotion_or_default(self, emotion: str) -> str:
        emos = list(getattr(self.tts, "emotions", []) or [])
        if not emos or emotion in emos:
            return emotion
        return "calm" if "calm" in emos else emos[0]

    def say(self, text: str, interrupt: bool = False, reply=None) -> None:
        if self.tts is None:
            if self.fallback is not None:
                self.fallback.say(text, interrupt=interrupt)
            else:
                print(("⚡ " if interrupt else "🔊 ") + text, flush=True)
            return
        print(("⚡ " if interrupt else "🔊 ") + text, flush=True)
        emotion = self._emotion_or_default(pick_emotion(text, reply))
        if interrupt:
            self._cancel.set()               # cut whatever is speaking right now
        with self._lock:
            self._cancel.clear()
            try:
                self.player.play(self.tts.stream(text, emotion), self._cancel)
            except Exception:
                logger.exception("XTTS playback failed -> fallback speaker")
                if self.fallback is not None:
                    self.fallback.say(text, interrupt=False)
