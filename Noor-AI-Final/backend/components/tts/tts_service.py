"""Noor AI — Arabic emotional TTS service (integration entry point, v1.0).

Original model (XTTS-v2 fine-tuned on Arabic/Levantine, 4 emotions), tts_inference.py and reference clips: Khuzama Alabdulhamid.
This wrapper (load once, validation, WAV bytes, structured errors, streaming helper): independent integration work, 13 Dec 2026.

    from tts_service import TextToSpeech
    tts = TextToSpeech(model_dir="model", refs_dir="refs", device="cuda")   # once (~20-60 s)
    r = tts.synthesize("قدامك باب على يمينك.", emotion="calm")            # r["wav_bytes"]: 16-bit PCM WAV, 24 kHz mono
    for chunk in tts.stream(text, emotion="warning"): ...                  # float32 chunks, 24 kHz
"""
from __future__ import annotations

import io
import os
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 24_000
MAX_CHARS = 1000
PIECE_CHARS = 150          # XTTS Arabic limit is ~166 characters per generation call


def split_text(text: str, limit: int = PIECE_CHARS):
    """Split on sentence punctuation, then on commas/spaces, into pieces <= limit characters."""
    import re
    out = []
    for sent in [x.strip() for x in re.split(r"(?<=[.!?؟\n])\s+", text.strip()) if x.strip()]:
        while len(sent) > limit:
            cut = max(sent.rfind("،", 0, limit), sent.rfind(",", 0, limit))
            cut = cut + 1 if cut > limit // 3 else (sent.rfind(" ", 0, limit) if sent.rfind(" ", 0, limit) > 0 else limit)
            out.append(sent[:cut].strip()); sent = sent[cut:].strip()
        if sent:
            out.append(sent)
    return out


def _err(code, message):
    return {"status": "error", "code": code, "message": message}


def to_wav_bytes(wav: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(np.asarray(wav, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes())
    return b.getvalue()


class TextToSpeech:
    def __init__(self, model_dir=None, refs_dir=HERE / "refs", device: str = "auto", alerts: bool = True):
        import sys
        sys.path.insert(0, str(HERE))
        _ffmpeg_dll_path()
        import torch
        from tts_inference import ArabicEmotionalTTS
        model_dir = Path(model_dir or os.environ.get("NOOR_TTS_MODEL_DIR", HERE / "model"))
        if not (model_dir / "model.pth").is_file():
            raise FileNotFoundError("model.pth missing - see README (copy the owner's 1.9 GB checkpoint into model/)")
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        t = time.perf_counter()
        self.tts = ArabicEmotionalTTS(str(model_dir), str(refs_dir), device=dev, alerts=alerts)
        self.load_seconds = round(time.perf_counter() - t, 2)
        self.device = dev
        self._lock = threading.Lock()

    @property
    def emotions(self):
        return ["auto"] + self.tts.emotions

    def _check(self, text, emotion):
        if not isinstance(text, str) or not text.strip():
            return _err("empty_input", "The text is empty.")
        if len(text) > MAX_CHARS:
            return _err("too_long", f"Text longer than {MAX_CHARS} characters; split it into sentences.")
        if emotion not in self.emotions:
            return _err("unknown_emotion", f"emotion must be one of {self.emotions}")
        return None

    def synthesize(self, text: str, emotion: str = "calm", alert=None) -> dict:
        e = self._check(text, emotion)
        if e:
            return e
        try:
            t = time.perf_counter()
            with self._lock:
                decided = self.tts.analyze(text, emotion, alert=alert)
                parts, sr = [], SAMPLE_RATE
                for k, piece in enumerate(split_text(text)):
                    # alert tone (if any) only before the first piece; emotion fixed for the whole answer
                    w, sr = self.tts.synthesize(piece, emotion=decided["emotion"], alert=decided["alert"] and k == 0)
                    parts += [w, np.zeros(int(0.15 * sr), np.float32)]
                wav = np.concatenate(parts[:-1])
            secs = time.perf_counter() - t
        except Exception as exc:  # noqa: BLE001
            return _err("inference_failed", f"{type(exc).__name__}: {str(exc)[:200]}")
        dur = len(wav) / sr
        return {"status": "ok", "wav_bytes": to_wav_bytes(wav, sr), "sample_rate": sr, "channels": 1, "format": "wav_pcm16",
                "duration_s": round(dur, 2), "emotion": decided["emotion"], "alert_tone": decided["alert"],
                "synthesis_s": round(secs, 2), "real_time_factor": round(secs / max(dur, 1e-6), 2), "device": self.device}

    def stream(self, text: str, emotion: str = "calm", alert=None, chunk_size: int = 20):
        """Yields float32 numpy chunks (24 kHz). Raises ValueError on bad input."""
        e = self._check(text, emotion)
        if e:
            raise ValueError(e["code"])
        with self._lock:
            decided = self.tts.analyze(text, emotion, alert=alert)
            for k, piece in enumerate(split_text(text)):
                yield from self.tts.stream(piece, emotion=decided["emotion"], alert=decided["alert"] and k == 0,
                                           chunk_size=chunk_size)


def _ffmpeg_dll_path():
    """torchcodec (used by coqui-tts 0.28 to read reference WAVs) needs FFmpeg shared DLLs on Windows."""
    if os.name != "nt":
        return
    import glob
    for d in glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*FFmpeg*\*\bin")) + \
            [os.environ.get("NOOR_FFMPEG_BIN", "")]:
        if d and os.path.isdir(d):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            break
