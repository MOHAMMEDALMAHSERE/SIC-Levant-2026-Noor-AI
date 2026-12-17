"""Real-model runtime for NOOR_MODE=model.

Loads each team component once per process (lazily or in a background warm-up), keeps its state for
/api/health, and never imports an ML framework unless that component is enabled.

Component ownership (unchanged model code lives in backend/components/<name>/):
  vision            Zahraa Altekreeti        components/vision            (VisionService)
  guide             Nour Al Houda Tabaja     components/camera_guide      (GentleCameraGuide v0.3.0)
  stt + intent      Mohammad Saleh           components/speech            (SpeechToText, IntentService)
  sign_lookup       Eman Sawalha             components/sign_retrieval    (lookup_signs)
  sign (worker)     Mohammed Ali             components/sign_recognition  (SignRecognizer, separate env)
  tts (worker)      Khuzama Alabdulhamid     components/tts               (TextToSpeech XTTS, separate env)
  orchestration     shared                   components/orchestration     (hybrid_responder)
"""
from __future__ import annotations

import importlib
import logging
import os
import sys
import threading
import time
from pathlib import Path

from ..errors import ApiProblem, unavailable
from .workers import WorkerClient

log = logging.getLogger("noor.runtime")
IN_PROCESS = ("vision", "guide", "stt", "intent", "sign_lookup")
WORKERS = ("sign", "tts")


class _State:
    def __init__(self, name):
        self.name = name
        self.state = "idle"          # idle | loading | ready | error | disabled
        self.error = None
        self.obj = None
        self.seconds = None
        self.done = threading.Event()
        self.lock = threading.Lock()


class Runtime:
    def __init__(self, settings):
        self.settings = settings
        self.root = Path(settings.components_dir).resolve()
        self.states = {n: _State(n) for n in (*IN_PROCESS, *WORKERS)}
        for name, st in self.states.items():
            if name not in settings.enabled:
                st.state = "disabled"
                st.done.set()
        self.workers = {
            "sign": WorkerClient(settings.sign_worker_url, settings.worker_token),
            "tts": WorkerClient(settings.tts_worker_url, settings.worker_token),
        }
        self._paths_added = False
        self._llm = None
        self._llm_lock = threading.Lock()

    # ------------------------------------------------------------------ paths
    def _add_paths(self):
        if self._paths_added:
            return
        for sub in ("vision", "speech", "camera_guide", "orchestration", "sign_retrieval/backend"):
            p = str(self.root / sub)
            if p not in sys.path:
                sys.path.append(p)
        # keep model downloads/auto-installs out of the request path
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("NOOR_SPEAK_METRES", "0")
        self._paths_added = True

    # ------------------------------------------------------------------ loaders
    def _load_vision(self):
        from vision_service import VisionService
        return VisionService(self.root / "vision" / "models", device=self.settings.device,
                             enable_depth=self.settings.vision_depth, depth_mode="metric_outdoor",
                             enable_blip=False, ocr_engine="easyocr", include_unvalidated_distance=False)

    def _load_guide(self):
        from gentle_camera_guide.core import GentleCameraGuide
        # tiny model: CPU keeps the GPU free for detection; v0.3.0 decision file is used unchanged
        return GentleCameraGuide.load(self.root / "camera_guide" / "model", device="cpu")

    def _load_stt(self):
        from stt_service import SpeechToText
        return SpeechToText(device=self.settings.device)

    def _load_intent(self):
        from stt_service import IntentService
        return IntentService(self.root / "speech" / "models", allow_training=False)

    def _load_sign_lookup(self):
        return importlib.import_module("sign_lookup")     # loads MiniLM + phrase index once

    LOADERS = {"vision": _load_vision, "guide": _load_guide, "stt": _load_stt,
               "intent": _load_intent, "sign_lookup": _load_sign_lookup}

    def _load(self, st: _State):
        self._add_paths()
        t = time.perf_counter()
        try:
            st.obj = self.LOADERS[st.name](self)
            st.seconds = round(time.perf_counter() - t, 1)
            st.state = "ready"
            log.info("component %s ready in %.1f s", st.name, st.seconds)
        except Exception as exc:  # noqa: BLE001  (reported, never hides as a mock)
            st.state, st.error = "error", type(exc).__name__
            log.error("component %s failed to load: %s", st.name, type(exc).__name__)
        finally:
            st.done.set()

    def get(self, name: str, wait: float = 300.0):
        st = self.states[name]
        if st.state == "ready":
            return st.obj
        if st.state in ("disabled", "error"):
            raise unavailable()
        with st.lock:
            if st.state == "idle":
                st.state = "loading"
                self._load(st)
        if not st.done.wait(wait) or st.state != "ready":
            raise unavailable()
        return st.obj

    def warmup(self, names=None):
        wanted = self.settings.preload
        names = names or [n for n in IN_PROCESS if "all" in wanted or n in wanted]

        def run():
            for n in names:
                st = self.states[n]
                if st.state == "idle":
                    try:
                        self.get(n)
                    except ApiProblem:
                        pass
        threading.Thread(target=run, name="noor-warmup", daemon=True).start()

    # ------------------------------------------------------------------ workers
    def worker(self, name: str) -> WorkerClient:
        if self.states[name].state == "disabled":
            raise unavailable()
        return self.workers[name]

    # ------------------------------------------------------------------ optional LLM (off by default)
    def llm(self):
        spec = self.settings.llm
        if not spec:
            return None
        with self._llm_lock:
            if self._llm is None:
                self._add_paths()
                import hybrid_responder as hr
                try:
                    self._llm = hr.make_backend(spec) or False
                except Exception:  # noqa: BLE001
                    self._llm = False
            return self._llm or None

    # ------------------------------------------------------------------ status
    def public_status(self, name: str):
        if name in WORKERS:
            st = self.states[name]
            if st.state == "disabled":
                return "unavailable", "disabled"
            h = self.workers[name].health()
            if h.get("state") == "ready":
                return "ready", None
            if h.get("state") == "loading":
                return "loading", "worker_loading"
            return "unavailable", h.get("error") or "worker_unreachable"
        st = self.states[name]
        return {"ready": ("ready", None), "loading": ("loading", None), "idle": ("loading", "not_loaded_yet"),
                "error": ("unavailable", st.error), "disabled": ("unavailable", "disabled")}[st.state]

    def details(self):
        out = {}
        for n, st in self.states.items():
            out[n] = {"state": st.state, "load_seconds": st.seconds, "error": st.error}
        return out
