"""Noor AI — Arabic speech-to-text and intent services (integration entry points, v1.0).

Original speech + NLU pipeline (stt_model.py: Faster-Whisper, e5 + SVM intent classifier, emergency fast path,
entity extraction): Mohammad Saleh. Service wrappers, validation and hardware fallback: independent integration work, 13 Dec 2026.

    from stt_service import SpeechToText, IntentService
    stt = SpeechToText(device="auto")                 # load once: Whisper large-v3-turbo on a usable GPU, small/int8 on CPU
    r = stt.transcribe(audio_bytes)                   # WAV/MP3/OGG/WebM/M4A... (decoded by PyAV)
    nlu = IntentService(model_dir="models")           # load once: e5 embedder + saved SVM (no retraining at start-up)
    i = nlu.predict("شو قدامي؟")

`confidence` of a transcription = exp(mean segment avg_logprob): a decoder score, NOT a calibrated accuracy.
"""
from __future__ import annotations

import io
import time
import threading
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET_SR = 16_000


def _err(code: str, message: str) -> dict:
    return {"status": "error", "code": code, "message": message}


class SpeechToText:
    MAX_BYTES = 25 * 1024 * 1024
    MAX_SECONDS = 30.0            # voice commands; longer audio -> too_long (configurable)
    MIN_SECONDS = 0.3
    SILENCE_RMS = 1e-3

    def __init__(self, device: str = "auto", size: str = "auto", compute_type: str = "auto",
                 beam_size: Optional[int] = None, cpu_threads: Optional[int] = None, max_seconds: float = MAX_SECONDS):
        import sys
        sys.path.insert(0, str(HERE))
        import stt_model as sm
        self.sm = sm
        cfg = sm.PipelineConfig()
        cfg.whisper_device, cfg.whisper_size, cfg.whisper_compute_type = device, size, compute_type
        if beam_size:
            cfg.whisper_beam_size = beam_size
        if cpu_threads:
            cfg.whisper_cpu_threads = cpu_threads
        self.cfg, self.max_seconds = cfg, max_seconds
        self.normalizer = sm.ArabicTextNormalizer()
        self.whisper = sm.WhisperTranscriber(cfg, self.normalizer)
        t = time.perf_counter()
        self.whisper.load()                    # includes a real warm-up transcription
        self.load_seconds = round(time.perf_counter() - t, 2)
        self._lock = threading.Lock()

    def info(self) -> dict:
        w = self.whisper
        return {"model": w.size, "device": w.device, "compute_type": getattr(w, "compute", None),
                "beam": w.beam, "load_seconds": self.load_seconds, "plan_reason": getattr(w, "plan_reason", None)}

    def _decode(self, data) -> np.ndarray:
        """Any PyAV-readable audio -> mono float32 16 kHz.
        (faster_whisper.audio.decode_audio 1.2.1 passes `metadata_errors=` which PyAV 19 removed -> TypeError, found on the
        test laptop 13 Dec; so the service decodes with PyAV directly.)"""
        if isinstance(data, np.ndarray):
            return data.astype(np.float32).reshape(-1)
        import av
        src = io.BytesIO(bytes(data)) if isinstance(data, (bytes, bytearray)) else str(data)
        chunks = []
        with av.open(src, mode="r") as c:
            stream = next(s for s in c.streams if s.type == "audio")
            rs = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
            for frame in c.decode(stream):
                for f in rs.resample(frame):
                    chunks.append(f.to_ndarray().reshape(-1))
            for f in rs.resample(None):
                chunks.append(f.to_ndarray().reshape(-1))
        if not chunks:
            raise ValueError("no audio samples")
        return np.concatenate(chunks).astype(np.float32) / 32768.0

    def transcribe(self, data) -> dict:
        if isinstance(data, (bytes, bytearray)):
            if not data:
                return _err("empty_input", "The audio is empty.")
            if len(data) > self.MAX_BYTES:
                return _err("too_large", "The audio file is too large.")
        elif not isinstance(data, (np.ndarray, str, Path)):
            return _err("invalid_input", "Provide audio bytes, a file path or a 16 kHz float32 array.")
        try:
            audio = self._decode(data)
        except Exception:  # noqa: BLE001
            return _err("decode_failed", "The audio could not be decoded.")
        dur = len(audio) / TARGET_SR
        base = {"duration_s": round(dur, 2), "language": "ar", **{k: v for k, v in self.info().items() if k != "load_seconds"}}
        if dur < self.MIN_SECONDS:
            return {"status": "no_speech", "reason": "too_short", "text": "", **base}
        if dur > self.max_seconds:
            return _err("too_long", f"Audio longer than {self.max_seconds:.0f} s.")
        if float(np.sqrt(np.mean(np.square(audio)))) < self.SILENCE_RMS:
            return {"status": "no_speech", "reason": "silence", "text": "", **base}
        try:
            t = time.perf_counter()
            with self._lock:
                r = self.whisper.transcribe(self.sm.prepare_audio(audio, self.cfg))
            ms = round((time.perf_counter() - t) * 1000, 1)
        except Exception as exc:  # noqa: BLE001
            return _err("inference_failed", type(exc).__name__)
        if not r.text:
            return {"status": "no_speech", "reason": "degenerate" if r.degenerate else "no_text", "text": "",
                    "transcribe_ms": ms, **base}
        return {"status": "transcribed", "text": r.text, "normalized": self.normalizer(r.text),
                "confidence": round(r.confidence, 3), "transcribe_ms": ms, **base}


class IntentService:
    """Mohammad Saleh's NLU (emergency fast path + entity extraction + e5/SVM intent + cue rules), text in -> intent out."""

    def __init__(self, model_dir=HERE / "models", allow_training: bool = False):
        import sys
        sys.path.insert(0, str(HERE))
        import stt_model as sm
        cfg = sm.PipelineConfig()
        cfg.model_dir = Path(model_dir)
        self.pipe = sm.BlindAssistantPipeline(cfg)
        t = time.perf_counter()
        self.pipe.intent.load_embedder()
        try:
            self.pipe.intent.load()                     # saved SVM; data signature includes the entity masking
            self.trained_now = False
        except (FileNotFoundError, ValueError, KeyError, EOFError) as exc:
            if not allow_training:
                raise RuntimeError(f"saved intent model not usable ({exc}); run: python train_intent.py") from exc
            self.pipe.intent.train()
            self.pipe.intent.save()
            self.trained_now = True
        self.pipe._nlu_loaded = True
        self.load_seconds = round(time.perf_counter() - t, 2)
        self._lock = threading.Lock()

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            return _err("empty_input", "The text is empty.")
        if len(text) > 500:
            return _err("too_long", "Text longer than 500 characters.")
        with self._lock:
            r = self.pipe.analyze_text(text)
        if r is None:
            return {"status": "unknown", "intent": "unknown", "text": text}
        d = r.to_dict()
        d["status"] = "ok"
        return d
