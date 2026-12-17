from typing import Annotated, Generic, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Command = Annotated[Text, Field(max_length=500)]
Score = Annotated[float, Field(allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Positive = Annotated[int, Field(gt=0)]
Position = Annotated[int, Field(ge=0)]
Mode = Literal["mock", "model", "mixed", "system"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TextInput(Schema):
    text: Command
    language: Text = "ar"


class LookupInput(TextInput):
    sign_language_id: Text


class SynthesisInput(Schema):
    text: Annotated[Text, Field(max_length=1000)]
    language: Text = "ar"
    output_format: Text = "wav"
    style: Literal["auto", "calm", "warning", "cheerful", "sad"] = "auto"


class Warning(Schema):
    code: Text
    message: Text
    stage: str | None


class ErrorDetail(Schema):
    field: str | None
    reason: Text


class ErrorInfo(Schema):
    code: Text
    message: Text
    details: list[ErrorDetail]
    retryable: bool


class ErrorEnvelope(Schema):
    request_id: Text
    contract_version: Literal["0.2"]
    error: ErrorInfo


class Meta(Schema):
    execution: Mode
    contract_version: Literal["0.2"] = "0.2"


T = TypeVar("T")


class Envelope(Schema, Generic[T]):
    request_id: Text
    data: T
    warnings: list[Warning]
    meta: Meta


class Prediction(Schema):
    label_id: Text
    display_text: Text
    score: Score | None = None
    gloss: Text | None = None          # English ASL gloss of the recognised sign (model mode)


class SignResult(Schema):
    sign_language_id: Text
    status: Literal["recognized", "unknown"]
    prediction: Prediction | None
    reason: Literal["low_confidence", "unsupported_sign", "no_hands", "unrecognized"] | None

    @model_validator(mode="after")
    def check_outcome(self):
        recognized = self.status == "recognized"
        if recognized != (self.prediction is not None) or recognized != (self.reason is None):
            raise ValueError("Inconsistent sign outcome")
        return self


class Asset(Schema):
    position: Position
    source_text: Text
    label_id: Text
    display_text: Text
    asset_id: Text
    asset_url: Text
    mime_type: Text


class Missing(Schema):
    position: Position
    source_text: Text
    reason: Literal["unsupported_sign", "asset_unavailable"]


class Lookup(Schema):
    status: Literal["complete", "partial", "unsupported"]
    sign_language_id: Text
    normalized_text: str
    items: list[Asset]
    missing_units: list[Missing]

    @model_validator(mode="after")
    def coverage(self):
        expected = "unsupported" if not self.items else "partial" if self.missing_units else "complete"
        positions = [u.position for u in [*self.items, *self.missing_units]]
        if self.status != expected or not positions or sorted(positions) != list(range(len(positions))):
            raise ValueError("Invalid lookup coverage")
        for group in (self.items, self.missing_units):
            if [u.position for u in group] != sorted(u.position for u in group):
                raise ValueError("Expected ordered units")
        return self


class Transcript(Schema):
    status: Literal["transcribed", "no_speech", "unintelligible"]
    text: Text | None
    language: Text
    score: Score | None = None

    @model_validator(mode="after")
    def check_text(self):
        if (self.status == "transcribed") != (self.text is not None):
            raise ValueError("Invalid transcript outcome")
        return self


class Intent(Schema):
    status: Literal["recognized", "needs_clarification", "unsupported"]
    intent: Text | None
    parameters: dict[str, object]
    score: Score | None = None
    clarification: Text | None
    reason: Literal["ambiguous", "low_confidence", "missing_parameters", "unsupported_command"] | None

    @model_validator(mode="after")
    def check_outcome(self):
        if self.status == "recognized":
            valid = self.intent is not None and self.clarification is None and self.reason is None
        elif self.status == "needs_clarification":
            valid = self.clarification is not None and self.reason in {"ambiguous", "low_confidence", "missing_parameters"}
        else:
            valid = self.clarification is None and self.reason == "unsupported_command"
        if not valid or (self.status != "recognized" and (self.intent is not None or self.parameters)):
            raise ValueError("Invalid intent outcome")
        return self


class Box(Schema):
    x_min: Unit
    y_min: Unit
    x_max: Unit
    y_max: Unit

    @model_validator(mode="after")
    def ordered(self):
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Expected normalized xyxy")
        return self


class Dimensions(Schema):
    width: Positive
    height: Positive


class Detection(Schema):
    detection_id: Text
    label_id: Text
    display_text: Text
    score: Unit | None = None
    bbox: Box
    direction: Text | None = None      # left / slight_left / center / slight_right / right (model mode)
    proximity: Text | None = None      # very_close / close / far (relative, NOT a calibrated distance)


class CameraQuality(Schema):
    """Gentle Camera Guide v0.3.0 (advisory only, never blocks analysis)."""
    status: Literal["classified", "uncertain", "unavailable"]
    label: Literal["usable", "blurry", "too_dark"] | None = None
    advice: Text | None = None


class Vision(Schema):
    status: Literal["analyzed", "no_detections"]
    image: Dimensions
    detections: list[Detection]
    description: Text | None = None
    camera_quality: CameraQuality | None = None

    @model_validator(mode="after")
    def check_detections(self):
        ids = [d.detection_id for d in self.detections]
        if (self.status == "analyzed") != bool(ids) or len(ids) != len(set(ids)):
            raise ValueError("Invalid detection list")
        return self


class StageError(Schema):
    code: Text
    message: Text
    retryable: bool


class Stage(Schema):
    stage: Text
    status: Literal["completed", "skipped", "needs_clarification", "unsupported", "failed"] = "skipped"
    error: StageError | None = None


class Answer(Schema):
    status: Literal["completed", "needs_clarification", "unsupported", "partial"]
    transcript: Text | None
    input_text: Text | None
    intent: Text | None
    parameters: dict[str, object]
    response_text: Text
    vision: Vision | None
    stages: list[Stage]
    camera_quality: CameraQuality | None = None
    response_source: Text | None = None


class Component(Schema):
    module: Text
    status: Literal["ready", "mock", "loading", "unavailable"]
    detail: Text | None = None


class Health(Schema):
    status: Literal["ok"] = "ok"
    service: Literal["noor-ai"] = "noor-ai"
    models_ready: bool
    components: list[Component]

