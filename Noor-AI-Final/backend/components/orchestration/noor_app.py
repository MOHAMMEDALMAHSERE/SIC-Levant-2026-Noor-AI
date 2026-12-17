"""Noor AI - the full assistant: microphone -> STT/NLU -> camera -> vision -> hybrid responder -> speech.

    stt_model.py          (teammate)  Whisper + Arabic NLU (cue rules + SVM) -> IntentResult
    noor_vision.py        (CV part)   YOLOE-26n + Depth Anything V2 + EasyOCR + BLIP + OpenCV -> scene JSON
    hybrid_responder.py   (teammate)  rules first, small LLM for chat -> Reply (Arabic text, interrupt, action)

Run (from the folder that holds the 3 files + yoloe weights):
    python noor_app.py --text "وين الباب" --image photo.jpg      # one sentence, one photo (no mic, no camera)
    python noor_app.py --weights noor_yoloe26n.pt --camera 0 --tts # with our trained YOLOE-26n (v7 notebook)
    python noor_app.py --text-loop --image photo.jpg              # type sentences, same photo
    python noor_app.py --camera 0                                 # live: microphone + webcam
    python noor_app.py --camera 0 --tts --llm auto                # + spoken replies (pyttsx3) + Ollama LLM for chat

Notes:
    * stt-model.py must be renamed stt_model.py (a hyphen cannot be imported).
    * The hazard monitor (--monitor, default on with --camera) looks every --monitor-s seconds and speaks
      hybrid_responder alerts ("انتبه، سيارة أمامك على بعد ...") without any voice command.
"""
from __future__ import annotations

import argparse
import json
import logging
import queue
import threading
import time
from collections import deque
from typing import Callable, Deque, Optional

import cv2
import numpy as np

import hybrid_responder as hr
from noor_vision import VISION_INTENTS, VisionConfig, VisionProcessor
from frame_tracker import FrameTracker

logger = logging.getLogger("noor_app")


# ----------------------------------------------------------------------------------------------
# Camera: a background reader that always keeps the LATEST frame (no stale buffered frames)
# ----------------------------------------------------------------------------------------------
class Camera:
    def __init__(self, source=0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {source!r} could not be opened")
        self._frame, self._lock, self._stop = None, threading.Lock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="camera").start()

    def _loop(self):
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = f
            else:
                time.sleep(0.05)

    def frame(self, timeout_s: float = 2.0) -> Optional[np.ndarray]:
        t = time.time()
        while time.time() - t < timeout_s:
            with self._lock:
                if self._frame is not None:
                    return self._frame.copy()
            time.sleep(0.02)
        return None

    def close(self):
        self._stop.set()
        self.cap.release()


class StillImage:
    """Same interface as Camera, for testing with a photo."""

    def __init__(self, path: str):
        self.img = cv2.imread(path)
        if self.img is None:
            raise RuntimeError(f"cannot read image {path}")

    def frame(self, timeout_s: float = 0) -> np.ndarray:
        return self.img.copy()

    def close(self):
        pass


# ----------------------------------------------------------------------------------------------
# Speech output
# ----------------------------------------------------------------------------------------------
class Speaker:
    """Prints every reply; with tts=True also speaks it (pyttsx3 = Windows SAPI voices).
    For Arabic speech install an Arabic voice in Windows (Settings > Time & language > Speech)."""

    def __init__(self, tts: bool = False, rate: int = 170):
        self.engine = None
        self._lock = threading.Lock()
        if tts:
            try:
                import pyttsx3
                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", rate)
                for v in self.engine.getProperty("voices"):
                    if "arab" in (v.name + str(getattr(v, "languages", ""))).lower():
                        self.engine.setProperty("voice", v.id)
                        break
            except Exception as e:
                logger.warning("TTS disabled (%s). pip install pyttsx3", e)

    def say(self, text: str, interrupt: bool = False, reply=None):   # reply is used only by XttsSpeaker
        print(("⚡ " if interrupt else "🔊 ") + text, flush=True)
        if self.engine is None:
            return
        with self._lock:
            if interrupt:
                try:
                    self.engine.stop()
                except Exception:
                    pass
            self.engine.say(text)
            self.engine.runAndWait()


# ----------------------------------------------------------------------------------------------
# The glue
# ----------------------------------------------------------------------------------------------
class NoorAssistant:
    def __init__(self, vision: VisionProcessor, responder: hr.HybridResponder, source, speaker: Speaker,
                 stt_pipe=None, history: int = 8):
        self.vision, self.responder, self.source, self.speaker, self.stt = vision, responder, source, speaker, stt_pipe
        self._vision_lock = threading.Lock()             # one model, two callers (commands + monitor)
        self._history: Deque[dict] = deque(maxlen=history)
        self.tracker = FrameTracker(history_len=history)  # multi-frame tracks + alert cooldown
        self._stop = threading.Event()
        self._cmds: "queue.Queue[dict]" = queue.Queue(maxsize=4)
        threading.Thread(target=self._dispatch_loop, daemon=True, name="commands").start()

    # ----- live mode: the STT worker thread must never wait for vision / speech -----
    def submit(self, stt: dict):
        """Called from stt_model's worker thread. Emergencies run at once; commands go to a queue."""
        if stt.get("is_emergency"):
            threading.Thread(target=self.handle, args=(stt,), daemon=True, name="emergency").start()
            return
        try:
            self._cmds.put_nowait(stt)
        except queue.Full:                              # user keeps talking: keep the newest command
            try:
                self._cmds.get_nowait()
            except queue.Empty:
                pass
            self._cmds.put_nowait(stt)

    def _dispatch_loop(self):
        while not self._stop.is_set():
            try:
                stt = self._cmds.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.handle(stt)
            except Exception:
                logger.exception("command failed (continuing)")

    # ----- vision -----
    def _needs_vision(self, stt: dict) -> bool:
        return hr.needs_vision(stt) or (stt.get("needs_confirmation") and stt.get("raw_intent") in VISION_INTENTS)

    def see(self, stt: Optional[dict] = None) -> Optional[dict]:
        """Grab latest camera frame, run vision, then stabilize across frames.

        Pipeline: raw detect -> FrameTracker (tracks + drop flashes) -> smooth_vision (median).
        """
        frame = self.source.frame()
        if frame is None:
            return None
        with self._vision_lock:
            v = self.vision.process(frame, stt) if stt is not None else self.vision.perceive(frame)
        if v.get("status") == "error":
            logger.warning("vision error: %s", v.get("error"))
            return None
        # 1) multi-object tracks: IoU match, require >=2 hits, drop one-frame flashes
        first_frame = not self._history
        tracked = self.tracker.update(v)
        if first_frame and stt is not None:
            # a direct question on the very first frame (startup / --image): nothing can be "seen twice" yet,
            # so answer from this frame instead of dropping every object
            tracked = dict(tracked, objects=list(v.get("objects") or []))
        # 2) median distance / direction over recent scene history
        smoothed = hr.smooth_vision(list(self._history), tracked)
        self._history.append(tracked)
        return smoothed

    # ----- one command (dict = IntentResult.to_dict()) -----
    def handle(self, stt: dict) -> hr.Reply:
        t0 = time.perf_counter()
        vision = self.see(stt) if self._needs_vision(stt) else None
        t_vision = (time.perf_counter() - t0) * 1000
        reply = self.responder.respond(stt, vision)
        logger.info("intent=%s vision=%.0fms reply(%s/%s)=%.0fms", stt.get("intent"), t_vision,
                    reply.source, reply.rule, reply.latency_ms)
        self._speak(reply)
        return reply

    def _speak(self, reply: hr.Reply):
        if self.stt is not None:                        # STT keeps listening for "قف" only, ignores our own echo
            self.stt.begin_speaking(reply.text)
        try:
            self.speaker.say(reply.text, interrupt=reply.interrupt, reply=reply)
        finally:
            if self.stt is not None:
                self.stt.end_speaking()

    # ----- hazard monitor (no voice command) -----
    def monitor_loop(self, period_s: float):
        """Continuous light perception: every period_s seconds, perceive scene and alert on hazards.

        Uses FrameTracker so the same obstacle is not announced every tick unless it got closer.
        """
        while not self._stop.wait(period_s):
            try:
                v = self.see(None)
                if v is not None:
                    alert = self.responder.monitor(v)
                    if alert is not None:
                        # extra cooldown via tracker (label/direction parsed from rule text is weak;
                        # prefer object fields when responder attaches them — fallback: speak once)
                        obj = None
                        for o in (v.get("objects") or []):
                            if o.get("in_path") and o.get("distance_m") is not None:
                                obj = o
                                break
                        if obj is None or self.tracker.should_alert(
                            obj.get("label", "obstacle"),
                            obj.get("direction", "center"),
                            obj.get("distance_m"),
                        ):
                            self._speak(alert)
                self.responder.maybe_unload()
            except Exception:
                logger.exception("monitor error (continuing)")

    def stop(self):
        self._stop.set()


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def default_weights(given):
    """Use our trained model automatically when it sits next to the scripts (avoids running the untrained one by mistake)."""
    from pathlib import Path as _P
    if given:
        return given
    for name in ("noor_yoloe26n.pt", "noor_yoloe26s.pt"):
        if _P(name).exists():
            print(f"✅ using trained detector: {name}")
            return name
    print("⚠️  no trained detector found (noor_yoloe26n.pt) -> using the UNTRAINED zero-shot YOLOE-26n (much weaker on doors/stairs)")
    return None


def build_stt(load_audio: bool):
    import stt_model as stt
    pipe = stt.BlindAssistantPipeline(stt.PipelineConfig())
    if load_audio:
        pipe.load_models()                              # Whisper + VAD + NLU
    else:
        pipe.load_nlu()                                 # NLU only (text tests)
    return stt, pipe


def main():
    ap = argparse.ArgumentParser(description="Noor AI assistant (STT + vision + hybrid responder)")
    ap.add_argument("--image", help="test photo instead of a camera")
    ap.add_argument("--camera", default=None, help="camera index (0) or video URL")
    ap.add_argument("--text", help="one Arabic sentence (no microphone)")
    ap.add_argument("--text-loop", action="store_true", help="type sentences (no microphone)")
    ap.add_argument("--llm", default=None, help="hybrid_responder LLM: auto | ollama:qwen3:1.7b | hf:Qwen/Qwen3-0.6B | none")
    ap.add_argument("--tts", action="store_true", help="speak replies with pyttsx3")
    ap.add_argument("--xtts", default=None, metavar="PACKAGE_DIR",
                    help="speak with the fine-tuned XTTS voice (folder holding model/, refs/, tts_inference.py); falls back to pyttsx3")
    ap.add_argument("--depth", default="metric_indoor", help="metric_indoor | metric_outdoor | relative | midas | none")
    ap.add_argument("--no-blip", action="store_true")
    ap.add_argument("--ocr", default="easyocr", choices=["easyocr", "paddle"], help="read_text engine (choose with compare_ocr.py)")
    ap.add_argument("--weights", default=None, help="our trained detector from the v7 notebook (noor_yoloe26n.pt)")
    ap.add_argument("--specialist", default=None, help="optional fine-tuned stairs/door weights (v5 best.pt)")
    ap.add_argument("--monitor-s", type=float, default=1.0, help="hazard monitor period (0 = off)")
    ap.add_argument("--json", action="store_true", help="also print the vision JSON")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for noisy in ("faster_whisper", "httpx", "httpcore", "huggingface_hub", "sentence_transformers", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not (a.image or a.camera is not None):
        ap.error("give --image photo.jpg or --camera 0")
    source = StillImage(a.image) if a.image else Camera(int(a.camera) if str(a.camera).isdigit() else a.camera)

    vision = VisionProcessor(VisionConfig(depth_mode=a.depth, use_blip=not a.no_blip, specialist_weights=a.specialist,
                                          trained_weights=default_weights(a.weights), ocr_engine=a.ocr))
    llm, desc = hr.make_backend(a.llm) if a.llm else (None, "off")
    print("🧠 LLM:", desc, "| 👁 vision:", json.dumps(vision.model_info(), ensure_ascii=False))
    responder = hr.HybridResponder(hr.HybridConfig(), llm)
    if llm is not None:
        responder.warmup(background=True)
    speaker = Speaker(tts=a.tts)
    if a.xtts:
        from noor_tts_bridge import XttsSpeaker
        speaker = XttsSpeaker(a.xtts, fallback=Speaker(tts=True))

    live = a.camera is not None and not (a.text or a.text_loop)
    stt_mod, pipe = build_stt(load_audio=live)
    app = NoorAssistant(vision, responder, source, speaker, stt_pipe=pipe if live else None)

    def run_text(sentence: str):
        r = pipe.analyze_text(sentence)
        if r is None:
            return
        d = r.to_dict()
        print(f"🎤 {sentence}  ->  intent={r.intent} entities={r.entities} conf={r.confidence:.2f} [{r.source}]")
        reply = app.handle(d)
        if a.json:
            print(json.dumps(app._history[-1] if app._history else {}, ensure_ascii=False, indent=1)[:3000])
        return reply

    try:
        if a.text:
            run_text(a.text)
            return
        if a.text_loop:
            print("اكتب جملة (Ctrl+C للخروج)")
            while True:
                s = input("> ").strip()
                if s:
                    run_text(s)
        # live: microphone + camera + hazard monitor
        pipe.on_result = lambda r: app.submit(r.to_dict())
        pipe.on_emergency = None                        # submit() runs emergencies immediately
        if a.monitor_s > 0:
            threading.Thread(target=app.monitor_loop, args=(a.monitor_s,), daemon=True, name="monitor").start()
        pipe.start()
        print("\n🎙️  جاهز. تكلّم (Ctrl+C للخروج)...\n")
        for _ in pipe.results():
            pass
    except KeyboardInterrupt:
        print("\nإيقاف...")
    finally:
        app.stop()
        if live:
            pipe.stop()
        source.close()


if __name__ == "__main__":
    main()
