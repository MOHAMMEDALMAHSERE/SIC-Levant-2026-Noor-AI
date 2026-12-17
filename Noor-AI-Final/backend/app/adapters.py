"""Translate owner callables at one boundary. No ML framework is imported."""
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import Field, ValidationError

from .config import MODULES
from .errors import ApiProblem, bad_output, failed, unavailable
from .media import pcm_frames, wav_audio
from .schemas import (Box, Component, Detection, Dimensions, Health, Prediction, Schema,
                      SignResult, Text, Unit, Vision)

VISION_LABELS = {"person": "شخص", "bicycle": "دراجة هوائية", "car": "سيارة",
                "motorcycle": "دراجة نارية", "bench": "مقعد", "chair": "كرسي",
                "dining_table": "طاولة", "stairs": "درج", "door": "باب"}


class OwnerSign(Schema):
    status: Literal["recognized", "unknown"]
    label_id: Text | None = None
    score: float | None = None


class OwnerDetection(Schema):
    id: Text
    box: list[Unit] = Field(min_length=4, max_length=4)
    score: Unit | None = None
    position: Literal["left", "center", "right"] | None = None


class OwnerFrame(Schema):
    detections: list[OwnerDetection]
    image_size: list[int] = Field(min_length=2, max_length=2)


def sign_adapter(recognize_sign, labels):
    def recognize(path, language):
        raw = OwnerSign.model_validate(recognize_sign(path))
        if raw.status == "unknown" and raw.label_id is None:
            return SignResult(status="unknown", sign_language_id=language, prediction=None, reason="unrecognized")
        if raw.status != "recognized" or raw.label_id not in labels:
            raise bad_output()
        prediction = Prediction(label_id=raw.label_id, display_text=labels[raw.label_id], score=raw.score)
        return SignResult(status="recognized", sign_language_id=language, prediction=prediction, reason=None)
    return recognize


def vision_adapter(analyze_frame, labels=VISION_LABELS):
    def analyze(image):
        image = getattr(image, "image", image)      # ImageInput -> decoded PIL image
        raw = OwnerFrame.model_validate(analyze_frame(image))
        if tuple(raw.image_size) != image.size:
            raise bad_output()
        detections = []
        for i, item in enumerate(raw.detections, 1):
            if item.id not in labels:
                raise bad_output()
            x1, y1, x2, y2 = item.box
            detections.append(Detection(detection_id=f"d{i}", label_id=item.id,
                display_text=labels[item.id], score=item.score,
                bbox=Box(x_min=x1, y_min=y1, x_max=x2, y_max=y2)))
        return Vision(status="analyzed" if detections else "no_detections",
                      image=Dimensions(width=image.width, height=image.height), detections=detections)
    return analyze


@dataclass(frozen=True)
class Entry:
    function: Callable | None = None
    mode: Literal["mock", "model"] = "model"


class Registry:
    def __init__(self, entries, runtime=None):
        self.entries = {module: entries.get(module, Entry()) for module in MODULES}
        self.runtime = runtime            # real-model runtime (model mode) for live component status

    def health(self):
        components = []
        for name, entry in self.entries.items():
            if not entry.function:
                components.append(Component(module=name, status="unavailable", detail="not_configured"))
            elif entry.mode == "mock":
                components.append(Component(module=name, status="mock"))
            elif self.runtime is not None:
                status, detail = self.runtime.public_status(name)
                components.append(Component(module=name, status=status, detail=detail))
            else:
                components.append(Component(module=name, status="ready"))
        return Health(models_ready=all(c.status == "ready" for c in components), components=components)


class Calls:
    """Each workflow records the actual configured adapters it has invoked."""
    def __init__(self, registry):
        self.registry = registry
        self.modes = set()

    @property
    def execution(self):
        return "mixed" if len(self.modes) > 1 else next(iter(self.modes), "system")

    def run(self, name, schema, *args):
        entry = self.registry.entries[name]
        if entry.function is None:
            raise unavailable()
        self.modes.add(entry.mode)
        try:
            raw = entry.function(*args)
            if schema is bytes:
                if not isinstance(raw, bytes):
                    raise bad_output()
                try:
                    # generated speech is not limited to the 10 s recording limit (only a safety cap)
                    wav_audio(raw, 600) if entry.mode == "model" else pcm_frames(raw)
                except ApiProblem:
                    raise bad_output() from None
                return raw
            result = schema.model_validate(raw)
            if name == "intent" and result.status == "recognized" and entry.mode == "mock":
                if result.intent != "describe_scene" or result.parameters:
                    raise bad_output()
            return result
        except ValidationError:
            raise bad_output() from None
        except ApiProblem:
            raise
        except Exception:
            raise failed() from None

