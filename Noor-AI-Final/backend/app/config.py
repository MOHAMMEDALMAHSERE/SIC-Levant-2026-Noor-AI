from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("sign", "sign_lookup", "stt", "intent", "vision", "guide", "tts")
MIB = 1024 * 1024
VERSION = "0.2"
COMPONENTS = ROOT / "components"


def _csv(name, default=""):
    return tuple(x.strip() for x in os.getenv(name, default).split(",") if x.strip())


def decoder_path():
    executable = os.getenv("NOOR_FFMPEG") or shutil.which("ffmpeg")
    local = ROOT / ".work" / "ffmpeg-path.txt"
    if not executable and local.is_file():
        executable = local.read_text(encoding="utf-8").strip()
    return executable


@dataclass(frozen=True)
class Settings:
    mode: str = field(default_factory=lambda: os.getenv("NOOR_MODE", "mock"))
    video_limit: int = field(default_factory=lambda: int(os.getenv("NOOR_VIDEO_BYTES", 20 * MIB)))
    audio_limit: int = field(default_factory=lambda: int(os.getenv("NOOR_AUDIO_BYTES", 10 * MIB)))
    image_limit: int = field(default_factory=lambda: int(os.getenv("NOOR_IMAGE_BYTES", 5 * MIB)))
    inference_seconds: int = field(default_factory=lambda: int(os.getenv("NOOR_INFERENCE_SECONDS", 15)))
    synthesis_seconds: int = field(default_factory=lambda: int(os.getenv("NOOR_SYNTHESIS_SECONDS", 20)))
    assistant_seconds: int = field(default_factory=lambda: int(os.getenv("NOOR_ASSISTANT_SECONDS", 45)))
    ffmpeg: str | None = field(default_factory=decoder_path)
    work_dir: Path = ROOT / ".work"
    upload_seconds: float | None = None
    origins: tuple[str, ...] = field(default_factory=lambda: _csv("NOOR_CORS_ORIGINS") or tuple(
        f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (5173, 4173)
    ))
    # ---- real-model runtime (NOOR_MODE=model) ----
    components_dir: Path = field(default_factory=lambda: Path(os.getenv("NOOR_COMPONENTS_DIR", COMPONENTS)))
    device: str = field(default_factory=lambda: os.getenv("NOOR_DEVICE", "auto"))
    enabled: tuple[str, ...] = field(default_factory=lambda: _csv("NOOR_ENABLE", ",".join(MODULES)))
    preload: tuple[str, ...] = field(default_factory=lambda: _csv("NOOR_PRELOAD", "all"))
    sign_worker_url: str = field(default_factory=lambda: os.getenv("NOOR_SIGN_WORKER_URL", "http://127.0.0.1:8101"))
    tts_worker_url: str = field(default_factory=lambda: os.getenv("NOOR_TTS_WORKER_URL", "http://127.0.0.1:8102"))
    worker_token: str = field(default_factory=lambda: os.getenv("NOOR_WORKER_TOKEN", ""))
    llm: str = field(default_factory=lambda: os.getenv("NOOR_LLM", ""))
    vision_depth: bool = field(default_factory=lambda: os.getenv("NOOR_VISION_DEPTH", "0") == "1")
    sign_rotations: bool = field(default_factory=lambda: os.getenv("NOOR_SIGN_TRY_ROTATIONS", "0") == "1")
    sign_seconds: int = field(default_factory=lambda: int(os.getenv("NOOR_SIGN_SECONDS", 60)))

    def __post_init__(self):
        limits = (self.video_limit, self.audio_limit, self.image_limit, self.inference_seconds,
                  self.synthesis_seconds, self.assistant_seconds, self.sign_seconds)
        if (self.mode not in {"mock", "model"} or min(limits) <= 0
                or (self.upload_seconds is not None and self.upload_seconds <= 0)):
            raise ValueError("Invalid Noor mode, upload limit or timeout")

