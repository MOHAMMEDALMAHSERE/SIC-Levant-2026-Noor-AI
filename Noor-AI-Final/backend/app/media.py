"""Request-scoped media decoding. Model preprocessing belongs to module owners."""
import logging
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import re
from subprocess import run, TimeoutExpired, PIPE
from tempfile import TemporaryDirectory
import wave

from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import ApiProblem, invalid, unavailable, unsupported


def file_bytes(upload, field, limits, formats):
    from starlette.datastructures import UploadFile
    if not isinstance(upload, UploadFile):
        raise invalid(field, "file_required")
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in formats or upload.content_type != formats[suffix]:
        raise unsupported(field)
    data = upload.file.read(limits + 1)
    if len(data) > limits:
        raise ApiProblem(413, "PAYLOAD_TOO_LARGE", "حجم الملف يتجاوز الحد المسموح.")
    if not data:
        raise invalid(field, "empty_file")
    return data, suffix


class ImageInput:
    """A validated upload: original bytes for the models plus the decoded, EXIF-oriented RGB image."""
    __slots__ = ("data", "image")

    def __init__(self, data, image):
        self.data, self.image = data, image

    @property
    def size(self):
        return self.image.size


def wav_audio(data, max_seconds):
    """PCM16 WAV check for generated speech (no recording-length limit, only a generous safety cap)."""
    try:
        with wave.open(BytesIO(data), "rb") as clip:
            rate, count = clip.getframerate(), clip.getnframes()
            if clip.getsampwidth() != 2 or clip.getnchannels() not in (1, 2) or not 8000 <= rate <= 48000:
                raise unsupported("audio")
            if not 0 < count <= rate * max_seconds:
                raise invalid("audio", "duration")
            return count / rate
    except (EOFError, wave.Error, ValueError):
        raise invalid("audio", "invalid_pcm_wav") from None


def decode_image(data, suffix):
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format != {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}[suffix]:
                raise unsupported("image")
            w, h = source.size
            if max(w, h) > 4096 or w * h > 12_000_000 or getattr(source, "n_frames", 1) != 1:
                raise invalid("image", "invalid_dimensions_or_animation")
            source.verify()
        with Image.open(BytesIO(data)) as source:
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
        raise invalid("image", "invalid_image") from None


def pcm_frames(data):
    try:
        with wave.open(BytesIO(data), "rb") as clip:
            rate, channels, count = clip.getframerate(), clip.getnchannels(), clip.getnframes()
            if clip.getsampwidth() != 2 or channels not in (1, 2) or not 8000 <= rate <= 48000:
                raise unsupported("audio")
            if not 0 < count <= rate * 10:
                raise invalid("audio", "duration")
            frames = clip.readframes(count)
            if len(frames) != count * channels * 2:
                raise invalid("audio", "truncated_audio")
            return frames
    except (EOFError, wave.Error, ValueError):
        raise invalid("audio", "invalid_pcm_wav") from None


@contextmanager
def video_path(data, config):
    if len(data) < 12 or data[4:8] != b"ftyp":
        raise invalid("video", "invalid_mp4")
    if not config.ffmpeg:
        raise unavailable()
    config.work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=config.work_dir) as directory:
        path = Path(directory) / "input.mp4"
        path.write_bytes(data)
        # Decode the bounded video stream. Frame checksums avoid accumulating raw frames.
        command = [config.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                   "-xerror", "-threads", "1", "-max_pixels", "2073600",
                   "-protocol_whitelist", "file", "-f", "mov", "-c:v", "h264", "-i", str(path),
                   "-map", "0:v:0", "-an", "-sn", "-dn", "-t", "6", "-frames:v", "602",
                   "-fps_mode", "passthrough", "-threads", "1", "-f", "framecrc", "pipe:1"]
        try:
            decoded = run(command, stdout=PIPE, stderr=PIPE, timeout=15, check=False)
        except TimeoutExpired:
            raise ApiProblem(503, "INFERENCE_TIMEOUT", "انتهت مهلة فحص الفيديو.") from None
        except OSError:
            raise unavailable() from None
        report = decoded.stdout.decode("ascii", errors="replace")
        dim = re.search(r"#dimensions 0:\s*(\d+)x(\d+)", report)
        scale = re.search(r"#tb 0:\s*(\d+)/(\d+)", report)
        frames = [line.split(",") for line in report.splitlines() if line.startswith("0,")]
        if decoded.returncode or not dim or not scale or not frames:
            # FFmpeg's own diagnostic (no video content) helps tell a bad upload from a tool problem.
            logging.getLogger("noor.media").warning("ffmpeg rejected video (code %s): %s", decoded.returncode,
                                                    decoded.stderr.decode("utf-8", "replace")[-400:].strip())
            raise invalid("video", "undecodable_h264_mp4")
        width, height = map(int, dim.groups())
        numerator, denominator = map(int, scale.groups())
        if max(width, height) > 1920 or len(frames) > 600 or not denominator:
            raise invalid("video", "video_limits")
        end = max(int(f[2]) + int(f[3]) for f in frames) * numerator / denominator
        if not 0 < end <= 5.001:
            raise invalid("video", "duration")
        yield str(path)

