# Noor AI API Contract Specification v0.1

Status: **PROPOSED / PENDING TEAM CONFIRMATION**. Date: 2026-11-06.

This is a review contract, not a running API or a claim about completed models. All examples are fictional contract fixtures. Candidate formats, limits, label IDs, intents and objects below are not confirmed model capabilities. Team approval produces v1.0 before implementation of the mock backend. See [owner questions](model-owner-questions.md), [architecture](architecture.md) and [decisions](api-decisions.md).

## 1. Scope and ownership

The MVP uses short recordings and still images, subject to approval. It supports three workflows: limited-vocabulary sign recognition, supported recorded-sign lookup, and an Arabic voice/visual assistant. It does not promise unrestricted translation, continuous monitoring or independent navigation.

Nour Al Houda Tabaja owns HTTP endpoints, application schemas, boundary validation, adapters and orchestration. Model owners retain preprocessing, inference, dependencies, labels, evaluation and model-specific corrections. All cross-module failures are investigated collaboratively.

| Method and path | Domain owner | Proposed transport |
| --- | --- | --- |
| POST `/api/sign/recognize` | Mohammed Ali | Multipart video |
| POST `/api/sign/lookup` | Eman Sawalha; asset curator to confirm | JSON |
| POST `/api/speech/transcribe` | Mohammad Saleh | Multipart audio |
| POST `/api/intent/predict` | Eman Sawalha | JSON |
| POST `/api/vision/analyze` | Zahraa Altekreeti | Multipart image |
| POST `/api/speech/synthesize` | Khuzama Alabdulhamid | JSON in; binary audio out |
| POST `/api/assistant/ask` | Nour orchestrates; owners supply modules | Multipart text or audio, optional image |
| GET `/api/health` | Nour | No body; JSON response |
| POST `/api/sound/classify` | Nour, only if separately authorized | Deferred multipart audio proposal |


## 2. Shared conventions

### 2.1 Schema and transport rules

- UTF-8 JSON; field names are `snake_case`. Examples use relative URLs against the same configured API origin.
- Unless explicitly optional, every documented output field is required. `T | null` means the key is present and may contain JSON null. Optional input fields may be omitted; explicit null is accepted only where documented.
- JSON types are strict: a numeric string is not a number, and booleans are not integers. Reject unknown JSON keys and unknown/duplicate multipart field names rather than silently discarding them.
- Multipart text parts, such as `language`, are UTF-8 strings. Do not send a separate JSON body alongside multipart. Browser clients let the browser generate the multipart boundary.
- JSON endpoints require `application/json`; upload endpoints require `multipart/form-data` with a boundary. Unsupported request content types produce 415.
- Media declarations, extensions and MIME types must agree with decoded content. MIME headers alone do not establish safety or decodability. Never execute uploaded data or use client filenames as filesystem paths.
- No remote media URLs are accepted as inference input in this draft. Clients upload bytes; sign playback URLs are curated outputs.
- POSTs are stateless. A repeated request may repeat inference; no persistence, conversation memory or idempotency guarantee is implied.
- No authentication system is introduced. Any later public deployment needs its own access/resource-abuse assessment; the default development context is a controlled demo.

### 2.2 Common successful JSON response

| Field | Type / nullability | Meaning |
| --- | --- | --- |
| `request_id` | string, nonempty | Server-generated correlation ID; not a session or user ID |
| `data` | endpoint-specific object | Defined in each endpoint below |
| `warnings` | `Warning[]`, never null | Empty when there is no warning |
| `meta` | `ResponseMeta` | Contract version and mock/model distinction, populated by the backend |

`Warning` has required `code: string`, `message: string`, and `stage: string | null`. Codes are stable machine-readable identifiers; messages are displayable Arabic text for user-facing examples. Clients must branch on codes/statuses, not message wording.

`ResponseMeta` has only two required fields:

| Field | Type | Rules |
| --- | --- | --- |
| `contract_version` | string | `0.1-draft` for this document's examples |
| `execution` | `"mock" \| "model" \| "mixed" \| "system"` | Fixtures, real components, explicitly configured mixture, or operational health |

The backend creates the envelope; model owners do not need to return request IDs, HTTP headers or metadata. `model` includes real rule-based components such as lookup. A deliberately mixed integration run must say `mixed`; never label a fixture-derived answer `model`, and never silently fall back to mocks after a real-model failure. Health reports each component's availability separately.

Model/artifact, label-set and intent-registry versions belong in the owner handoff and backend release/configuration record, correlated with request logs. They are not mandatory fields in every response. Record actual versions before real integration; do not assign fixture versions to real models. The team-approved intent registry version is shared with backend/frontend releases so parameter schemas remain aligned.

JSON responses carry request ID and contract version in the body; duplicate custom headers are not required. Binary TTS uses `X-Request-ID`, `X-Contract-Version` and `X-Execution-Mode` because it has no JSON body. Nour supplies these headers and exposes them through CORS when needed. User-derived inference responses use `Cache-Control: no-store`.

### 2.3 Scores, labels and uncertainty

Public label IDs are stable strings. Raw numeric class indices stay internal unless the owner supplies a versioned mapping. Arabic display text is separate from the stable ID. A model index such as `7` must never be guessed to mean a particular sign or object.

Every documented `score` field is optional and has type `number | null`. Omit it or return null if the module does not expose a meaningful score. When present and non-null it must be finite. No nested score object, calibration field or calibration study is required to agree the interface.

For any score actually returned, the owner documents its meaning, range and interpretation in the module handoff, for example a probability-like value in [0,1] or an unbounded decision score. The adapter validates the agreed range; it does not infer one. Do not compare scores across models without evidence. Never fabricate a score, replace a missing score with 0 or 1, or treat a probability-like score as guaranteed correctness. Model-specific rejection thresholds remain owner-controlled and must be tested before real integration; there is no shared `0.5` cutoff.

Valid inference can return unknown, unsupported, no detection or clarification with HTTP 200. Warning codes include `LOW_CONFIDENCE`, `UNSUPPORTED_SIGN`, `NO_HANDS_DETECTED`, `NO_SPEECH`, `UNSUPPORTED_COMMAND`, `AMBIGUOUS_COMMAND`, `NO_OBJECTS_DETECTED`, `MISSING_IMAGE`, and `PARTIAL_RESULT`. Their use depends on evidence the module actually supplies. These are not automatically infrastructure failures.

### 2.4 Common error response and HTTP mapping

Every non-2xx application response uses this shape, including errors from the binary TTS endpoint:

```json
{
  "request_id": "example-error-001",
  "contract_version": "0.1-draft",
  "error": {
    "code": "INVALID_INPUT",
    "message": "النص مطلوب ولا يمكن أن يكون فارغاً.",
    "details": [{"field": "text", "reason": "must_not_be_blank"}],
    "retryable": false
  }
}
```

`error.code` and `error.message` are nonempty strings; `details` is an array of objects with `field: string | null` and `reason: string`; `retryable` is boolean. Every key is required. Details must exclude raw submitted content, filesystem paths, secrets and stack traces. Return `Content-Type: application/json` on errors. Proxy-generated errors may require separate deployment handling; do not claim application control over every network failure.

| HTTP | Code | Use |
| --- | --- | --- |
| 400 | `INVALID_INPUT` | Malformed JSON/multipart or conflicting inputs |
| 413 | `PAYLOAD_TOO_LARGE` | Upload byte limit exceeded |
| 415 | `UNSUPPORTED_FORMAT` | Unsupported content type, media container/codec or requested output format |
| 422 | `INVALID_INPUT` | Well-formed request violates field, duration, decoded-media or dimension constraints |
| 422 | `UNSUPPORTED_LANGUAGE` | Language/dialect/sign-language ID outside the agreed supported registry |
| 429 | `SERVER_BUSY` | Admission limit exceeded; retry may help |
| 500 | `INFERENCE_FAILED` | Unexpected inference failure; no fabricated result |
| 500 | `INVALID_MODEL_OUTPUT` | Module returned data that cannot satisfy the agreed boundary |
| 500 | `INTERNAL_ERROR` | Unexpected application failure outside inference, including health handling |
| 503 | `MODEL_UNAVAILABLE` | Required component missing, not loaded or unhealthy |
| 503 | `INFERENCE_TIMEOUT` | Local inference/orchestration exceeded its budget; service cannot complete now |

Nour normalizes framework validation errors into this shape. Owner-known domain abstentions map to 200 outcomes, not exceptions. `retryable` is true only where retry can plausibly help, e.g. busy/unavailable/timeout; not an instruction to retry indefinitely. Use bounded user-initiated retry in the MVP. HTTP 503 for local timeouts is a deliberate proposal; 504 is reserved for a future actual upstream gateway timeout, if needed.

### 2.5 Candidate media profiles and limits

**PROPOSED / PENDING TEAM CONFIRMATION AND EXPERIMENTAL VERIFICATION.** These are concrete review targets, not accepted formats already implemented. Do not advertise them as supported until decoder, browser and owner-module tests pass.

| Profile | Candidate public input/output | Candidate limits |
| --- | --- | --- |
| Video input | MP4/H.264 (`video/mp4`), WebM/VP8 or VP9 (`video/webm`), no required audio track | 1 file; >0 to 5 seconds; 20 MiB; at most 1920x1080 or 1080x1920 decoded pixels |
| Audio input | WAV/PCM16 (`audio/wav`), WebM/Opus (`audio/webm`) | 1 file; >0 to 10 seconds; 10 MiB; mono/stereo; decoded 8-48 kHz |
| Image input | JPEG (`image/jpeg`), PNG (`image/png`); reject animated images | 1 image; 5 MiB; max 4096 per dimension and 12,000,000 pixels |
| TTS output | WAV/PCM16 (`audio/wav`) | Owner-confirmed output sample rate/channels; text limit below |
| JSON/text | Unicode Arabic; `ar` is broad language preference, not dialect certification | 1-500 Unicode code points after trimming for lookup/intent/assistant; TTS 1-1000 |

MiB means 1,048,576 bytes. Video geometry means width<=1920, height<=1920 and width*height<=2,073,600 after orientation correction. Minimal usable resolution and sign frame rate must be confirmed before real integration; only choices that change the public input boundary block interface agreement. Public decoding limits and model-required input shapes are different: owners specify correct resizing/resampling/normalization, and supply or approve the reusable preprocessing function. Nour does not invent it. Candidate sample rates/channels are upload-profile proposals, not instructions for model preprocessing.

Request body limits include multipart overhead: proposed caps are 21 MiB sign, 11 MiB STT/sound, 6 MiB vision, 16 MiB assistant and 64 KiB JSON. Per-file and decoded limits also apply. Unsupported browsers should receive clear guidance or a tested upload option; changing a file extension is not conversion. A fallback codec such as browser-produced MP4/AAC remains unapproved until STT decoding is checked.

Proposed inference budgets: 15 seconds per recognition/STT/intent/lookup/vision/sound call, 20 seconds TTS, and 45 seconds overall assistant execution (excluding upload and separate TTS). These are configurable scheduling targets, not measured performance. Start with one active inference request per process and reject excess work with 429 instead of building an unbounded queue. Benchmark before approval. A response timeout does not necessarily stop an in-process native model call; see architecture for cleanup and capacity implications.

Raw uploads and generated speech are request-scoped; no persistent media/transcript storage or training reuse by default. Temporary data is deleted after processing/transmission finishes or safely unwinds. Crashed-process leftovers require age-based cleanup in an application-owned temp location at later implementation. No absolute deletion-time guarantee is made while a model still holds a file. Operational logs retain only request IDs, stage names, durations and sanitized errors; retention duration remains a deployment decision.

## 3. POST /api/sign/recognize

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Mohammed Ali; HTTP integration: Nour. Recognize one supported isolated sign from a short video, not a sentence.

Request: `multipart/form-data`.

| Input | Type | Required | Rules |
| --- | --- | --- | --- |
| `video` | binary file | Yes | Candidate video profile; exactly one |
| `sign_language_id` | string | Yes | Nonempty ID from the team-approved sign-language registry |

Video is the proposed public boundary. Mohammed owns landmark extraction and its configuration, whether his callable accepts a video or an extracted sequence. If only landmarks can be supported, reopen this contract before v1.0; do not add an undocumented second input. A landmark contract would need extractor/version, point order, coordinates, timestamps, missing-point mask, sequence length, mirroring and normalization.

Response `data`:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"recognized" \| "unknown"` | Owner-agreed abstention policy |
| `sign_language_id` | string | Resolved registry ID |
| `prediction` | `SignPrediction \| null` | Non-null only for recognized |
| `reason` | `"low_confidence" \| "unsupported_sign" \| "no_hands" \| "unrecognized" \| null` | Null for recognized; otherwise supported reason |

`SignPrediction`: required `label_id: string` and `display_text: string`; optional `score: number | null`. Unknown outputs must not invent an unsupported-sign detector: use `unrecognized` when the model cannot distinguish causes.

Illustrative multipart request (file bytes are placeholders):

```http
POST /api/sign/recognize
Content-Type: multipart/form-data; boundary=noor-example

--noor-example
Content-Disposition: form-data; name="sign_language_id"

example-sign-language
--noor-example
Content-Disposition: form-data; name="video"; filename="sign.webm"
Content-Type: video/webm

<binary video bytes>
--noor-example--
```

```json
{
  "request_id": "example-sign-001",
  "data": {
    "status": "recognized",
    "sign_language_id": "example-sign-language",
    "prediction": {"label_id": "example_greeting", "display_text": "مرحبا", "score": null},
    "reason": null
  },
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Validation: reject missing/duplicate file, empty/invalid video, out-of-limit media and unsupported sign-language ID. `example-sign-language` is a fixture ID only, never a claim of an Arabic or ASL vocabulary.

Behavior/statuses: 200 recognized or unknown; unknown uses `prediction: null` and a non-null reason. Add `LOW_CONFIDENCE`/`UNSUPPORTED_SIGN`/`NO_HANDS_DETECTED` only when justified. Errors: 400, 413, 415, 422, 429, 500 and 503 using section 2.4.

Dependencies: reproducible extractor, model, versioned label mapping and evaluated rejection policy. Questions: Q-SIGN-01 through Q-SIGN-06 in the owner checklist.

## 4. POST /api/sign/lookup

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Eman Sawalha; sign asset curator and language reviewer unassigned. Prepare an ordered list of supported recorded clips from Arabic input. Do not describe clip concatenation as unrestricted grammatical translation.

Request: `application/json`.

| Input | Type | Required | Rules |
| --- | --- | --- | --- |
| `text` | string | Yes | Trimmed nonblank, 1-500 code points |
| `language` | string | No | Default `ar`; only approved language values allowed |
| `sign_language_id` | string | Yes | Approved registry ID; Arabic input alone does not select the sign language |

Response `data`:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"complete" \| "partial" \| "unsupported"` | Coverage of the owner's mapping units |
| `sign_language_id` | string | Resolved target |
| `normalized_text` | string | Actual owner-produced normalized text |
| `items` | `SignAssetItem[]` | Ordered available clips |
| `missing_units` | `MissingUnit[]` | Unsupported units; never silently omitted |

`SignAssetItem`: required `position: integer >=0`, `source_text: string`, `label_id: string`, `display_text: string`, `asset_id: string`, `asset_url: string`, `mime_type: string`. `MissingUnit`: required `position: integer >=0`, `source_text: string`, `reason: "unsupported_sign" | "asset_unavailable"`.

Positions refer to Eman's ordered mapping units (words or phrases), not character offsets. Across both arrays positions are unique and cover 0..N-1. Each array is sorted by position. `complete`: items nonempty, missing empty; `partial`: both nonempty; `unsupported`: items empty, missing nonempty. `complete` means coverage, not verified grammatical quality. A nonblank input that produces no mapping units returns 200 unsupported with one missing unit containing the original trimmed text.

```json
{"text": "مرحبا", "language": "ar", "sign_language_id": "example-sign-language"}
```

```json
{
  "request_id": "example-lookup-001",
  "data": {
    "status": "complete",
    "sign_language_id": "example-sign-language",
    "normalized_text": "مرحبا",
    "items": [{"position": 0, "source_text": "مرحبا", "label_id": "example_greeting", "display_text": "مرحبا", "asset_id": "example-greeting-clip-v1", "asset_url": "/media/signs/example-greeting-clip-v1.mp4", "mime_type": "video/mp4"}],
    "missing_units": []
  },
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

The clip URL is a fictional future static resource, not an additional inference endpoint created by this task. Resolve root-relative URLs against the API/media origin, not blindly against a separately hosted frontend. Only curated local/approved asset origins are returned. Asset format, rights, delivery and browser playback require approval.

Behavior/statuses: 200 for complete, partial or unsupported coverage; missing units add warning `UNSUPPORTED_SIGN`. Invalid text or unsupported language uses 422, not a missing-sign response. Asset catalog unavailable as a whole uses 503; individual missing assets are coverage outcomes. Other errors: 400, 413 (body cap), 415, 429, 500, 503.

Dependencies: normalization rules, mapping units, shared vocabulary IDs, licensed clips, curated asset manifest/version and sign-language review. Questions: Q-NLP-03 through Q-NLP-06 and Q-TEAM-03.

## 5. POST /api/speech/transcribe

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Mohammad Saleh. Transcribe one short Arabic recording. Arabic dialect support is unconfirmed.

Request: `multipart/form-data`.

| Input | Type | Required | Rules |
| --- | --- | --- | --- |
| `audio` | binary file | Yes | Candidate audio profile |
| `language` | string | No | Default `ar`; not automatic language detection |
| `dialect_hint` | string | No | Only owner-approved hint IDs; omit when unknown |

Response `data`: required `status: "transcribed" | "no_speech" | "unintelligible"`, `text: string | null` and `language: string`; optional `score: number | null`. `language` is the selected processing language, not a detected-language claim. `text` is nonblank only for transcribed; otherwise null. No timestamps or dialect identification are promised.

```http
POST /api/speech/transcribe
Content-Type: multipart/form-data; boundary=noor-example

--noor-example
Content-Disposition: form-data; name="language"

ar
--noor-example
Content-Disposition: form-data; name="audio"; filename="command.wav"
Content-Type: audio/wav

<binary PCM WAV bytes>
--noor-example--
```

```json
{
  "request_id": "example-stt-001",
  "data": {"status": "transcribed", "text": "شو قدامي؟", "language": "ar", "score": null},
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Validation: check decode, nonzero duration, size, channels, sample rate and approved language/hints. Until dialect hints are agreed, omitted is the only supported option. Do not silently ignore a hint or claim dialect coverage based on `ar`.

Behavior/statuses: 200 transcribed, no_speech or unintelligible according to confirmed owner detection behavior; add `NO_SPEECH` or `LOW_CONFIDENCE` where evidenced. If the model cannot distinguish silence and unclear speech, owner and team must choose a conservative mapping before v1.0. Errors: 400, 413, 415, 422, 429, 500, 503. Invalid bytes are not silence.

Dependencies: decoder compatibility, owner-provided resampling/preprocessing, speech model and representative Arabic/noise evaluation. Questions: Q-STT-01 through Q-STT-05.

## 6. POST /api/intent/predict

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Eman Sawalha. Interpret one text command and return a supported intent or clarification outcome.

Request: `application/json`. Required `text: string` (trimmed 1-500 code points); optional `language: string` (default `ar`).

Response `data`:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"recognized" \| "needs_clarification" \| "unsupported"` | Domain outcome |
| `intent` | string or null | Stable ID from the versioned, team-approved intent registry; null when unresolved |
| `parameters` | object | Must match that intent's approved parameter schema; `{}` when intent is null |
| `score` | number or null; optional | Owner-provided score, omitted or null when unavailable |
| `clarification` | string or null | Nonblank only when needs_clarification |
| `reason` | `"ambiguous" \| "low_confidence" \| "missing_parameters" \| "unsupported_command" \| null` | Null for recognized |

Recognized implies a registered non-null intent, schema-valid parameters and null clarification/reason. Needs_clarification implies null intent, `{}` parameters, nonblank clarification and reason ambiguous/low_confidence/missing_parameters. Unsupported implies null intent/clarification, `{}` parameters and reason unsupported_command. Missing required parameters require clarification, not invented values.

`describe_scene` with an empty parameter schema (`{}`, no extra keys) is the proposed first registry entry, not a permanent restriction on Eman's component. The versioned registry must define each approved intent ID, parameter field names/types/requiredness, Arabic examples and clarification behavior. Eman and Nour agree which entries have an assistant handler and its evidence requirements. Additional entries need team review before use; no other command is claimed as supported here. Unregistered IDs are invalid model output, not permission to execute an arbitrary action.

```json
{"text": "شو قدامي؟", "language": "ar"}
```

```json
{
  "request_id": "example-intent-001",
  "data": {"status": "recognized", "intent": "describe_scene", "parameters": {}, "score": null, "clarification": null, "reason": null},
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Illustrative successful clarification, not an API failure:

```json
{
  "request_id": "example-intent-002",
  "data": {"status": "needs_clarification", "intent": null, "parameters": {}, "score": null, "clarification": "هل تريد وصف ما أمامك؟", "reason": "ambiguous"},
  "warnings": [{"code": "AMBIGUOUS_COMMAND", "message": "يرجى توضيح الطلب.", "stage": "intent"}],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Validation: nonblank bounded text, approved language and strict request keys. Validate returned intent IDs and parameter types/required fields against the approved registry before dispatch. Expected missing parameters produce clarification; malformed owner output inconsistent with its declared status produces INVALID_MODEL_OUTPUT. 200 outcomes above; 400, 413, 415, 422, 429, 500, 503 use the common error shape.

Dependencies: approved intent registry, Arabic examples, rejection/clarification rules, class mapping and evaluation. Questions: Q-NLP-01, Q-NLP-02 and Q-NLP-05.

## 7. POST /api/vision/analyze

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Zahraa Altekreeti. Detect supported objects in a single still image. Scene captioning, exact depth and navigation advice are excluded.

Request: `multipart/form-data`, required `image: binary file` matching the candidate image profile. No external image URLs.

Response `data`:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"analyzed" \| "no_detections"` | Detection outcome, not proof of safety |
| `image` | object | Required `width: positive integer`, `height: positive integer`; orientation-corrected public image |
| `detections` | `Detection[]` | Empty only for no_detections |

`Detection`: required `detection_id: string` unique within request, `label_id: string`, `display_text: string` and `bbox: BoundingBox`; optional `score: number | null`.

`BoundingBox`: required finite numbers `x_min`, `y_min`, `x_max`, `y_max`, normalized to the orientation-corrected uploaded image; origin top left, x rightward, y downward; `0 <= x_min < x_max <= 1`, `0 <= y_min < y_max <= 1`. Adapter must reverse the owner's documented resizing/letterboxing before normalization. Do not silently clamp wildly invalid model boxes to conceal a mapping error. No `distance_meters` field is defined.

```http
POST /api/vision/analyze
Content-Type: multipart/form-data; boundary=noor-example

--noor-example
Content-Disposition: form-data; name="image"; filename="scene.jpg"
Content-Type: image/jpeg

<binary JPEG bytes>
--noor-example--
```

```json
{
  "request_id": "example-vision-001",
  "data": {
    "status": "analyzed",
    "image": {"width": 1280, "height": 720},
    "detections": [{"detection_id": "d1", "label_id": "example_chair", "display_text": "كرسي", "score": null, "bbox": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.9}}]
  },
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Validation: size, actual decode, dimensions, decompression limits and orientation. `example_chair` is a fixture, not confirmed object coverage. 200 analyzed/no_detections; empty detections may carry `NO_OBJECTS_DETECTED` and must not be described as an empty or safe room. Errors: 400, 413, 415, 422, 429, 500, 503.

Dependencies: owner label mapping, coordinate transform, preprocessing, evaluated detection threshold and object coverage. Questions: Q-VISION-01 through Q-VISION-05.

## 8. POST /api/speech/synthesize

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Khuzama Alabdulhamid. Generate Arabic speech from bounded plain text.

Request: `application/json`.

| Input | Type | Required | Rules |
| --- | --- | --- | --- |
| `text` | string | Yes | Trimmed 1-1000 code points; plain text, no SSML interpretation |
| `language` | string | No | Default `ar`; owner-approved coverage |
| `output_format` | string | No | Candidate default `wav`; no other value until approved |

No voice, emotion or rate controls are promised. Success is binary bytes, not the JSON success envelope. Required response headers: `Content-Type` (candidate `audio/wav`), `X-Request-ID`, `X-Contract-Version`, `X-Execution-Mode` (`mock` or `model`), and `Cache-Control: no-store`. Nour supplies these HTTP fields; Khuzama supplies actual audio and format information. `Content-Disposition: inline` is optional. Model version is recorded in the backend release/handoff, not required in a response header. Output sample rate/channels must match the actual WAV header; no rate is invented here.

```json
{"text": "تم رصد كرسي في الصورة.", "language": "ar", "output_format": "wav"}
```

```http
HTTP/1.1 200 OK
Content-Type: audio/wav
X-Request-ID: example-tts-001
X-Contract-Version: 0.1-draft
X-Execution-Mode: mock
Cache-Control: no-store
Content-Disposition: inline

<illustrative binary PCM WAV audio, not JSON>
```

Validation: reject blank/oversized text, unsupported language/format and extra options. Generate and validate the full output before committing success headers in the MVP, so synthesis failures can return the standard JSON error. Return 500 INVALID_MODEL_OUTPUT for empty, corrupt or mismatched generated media. Do not substitute silent audio and report success.

Behavior/statuses: 200 binary success; no generic confidence field exists for this endpoint. Pronunciation quality is evaluated by the owner, not inferred from a fake score. Errors: 400, 413, 415, 422, 429, 500, 503 with JSON error bodies. Clients check status and content type before playback; release object URLs after playback/replacement. Retain response text in the UI if speech fails.

Dependencies: synthesis model, text normalization, real output format, pronunciation tests, memory and runtime measurements. Questions: Q-TTS-01 through Q-TTS-05.

## 9. POST /api/assistant/ask

**PROPOSED / PENDING TEAM CONFIRMATION.** Nour owns orchestration. Mohammad supplies STT, Eman intent and reviewed response wording, Zahraa vision. Khuzama's TTS is a separate follow-up call in this proposal.

Request always uses `multipart/form-data`, including text-only requests, to avoid two competing body schemas.

| Input | Type | Required | Rules |
| --- | --- | --- | --- |
| `audio` | binary file | Conditional | Exactly one of audio or text |
| `text` | string | Conditional | Exactly one of text or audio; 1-500 code points trimmed |
| `language` | string | No | Default `ar` |
| `dialect_hint` | string | No | Only with audio and approved by STT; otherwise reject |
| `image` | binary file | No | Candidate image profile; used only for a visual intent |

Audio and text together or neither yields 400 INVALID_INPUT. Media is validated before inference. Proposed capture strategy: user captures audio plus a current still image for the same request after consent. If the resolved intent needs an image and none is provided, return clarification; the client submits a new stateless request with confirmed text and a fresh image. Do not secretly retain the earlier recording or transcript.

Use a simple user-triggered camera capture for the current request, with a clear retake action. The MVP has no image timestamp field or server freshness window. Do not silently reuse a previous scene image. Results describe the submitted image; the server cannot certify that it still represents the user's surroundings. Missing images trigger clarification. Strict timestamp/freshness enforcement can be revisited only if a demonstrated need justifies it.

Response `data`:

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"completed" \| "needs_clarification" \| "unsupported" \| "partial"` | Overall outcome |
| `transcript` | string or null | Actual STT text; null for text requests or unsuccessful transcription |
| `input_text` | string or null | Actual supplied/transcribed text used by intent; null if no usable transcript |
| `intent` | string or null | Recognized ID from the approved registry; otherwise null |
| `parameters` | object | Recognized intent's schema-valid parameters; `{}` if intent is null |
| `response_text` | string | Nonblank grounded result, clarification or fallback |
| `vision` | vision `data` object or null | Evidence from section 7, if successful |
| `stages` | `StageResult[]` | Ordered execution plan; describe_scene uses stt, intent and vision, including skipped stages |

`StageResult`: required `stage: string`, `status: "completed" | "skipped" | "needs_clarification" | "unsupported" | "failed"`, `error: StageError | null`. Stage IDs must come from the team-approved handler plan; the current candidate plan defines `stt`, `intent`, `vision` in that order. Additional intents require an approved handler/plan before execution; they do not automatically require vision. Unresolved or assistant-unsupported requests report stt and intent, with any unstarted planned stage skipped. `StageError`: required `code: string`, `message: string`, `retryable: boolean`; only non-null for failed. A completed stage can yield no detections. Stage outcomes describe completed processing, not live progress.

```http
POST /api/assistant/ask
Content-Type: multipart/form-data; boundary=noor-example

--noor-example
Content-Disposition: form-data; name="text"

شو قدامي؟
--noor-example
Content-Disposition: form-data; name="language"

ar
--noor-example
Content-Disposition: form-data; name="image"; filename="scene.jpg"
Content-Type: image/jpeg

<binary JPEG bytes>
--noor-example--
```

The image bytes represent a user-triggered capture for this illustrative request; no timestamp is required.

```json
{
  "request_id": "example-assistant-001",
  "data": {
    "status": "completed",
    "transcript": null,
    "input_text": "شو قدامي؟",
    "intent": "describe_scene",
    "parameters": {},
    "response_text": "تم رصد كرسي في الصورة.",
    "vision": {"status": "analyzed", "image": {"width": 1280, "height": 720}, "detections": [{"detection_id": "d1", "label_id": "example_chair", "display_text": "كرسي", "score": null, "bbox": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.9}}]},
    "stages": [{"stage": "stt", "status": "skipped", "error": null}, {"stage": "intent", "status": "completed", "error": null}, {"stage": "vision", "status": "completed", "error": null}]
  },
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

### 9.1 Orchestration and failure rules

| Condition | HTTP / outcome | Behavior |
| --- | --- | --- |
| STT finds no usable speech | 200 needs_clarification | Transcript/input_text/intent/vision null; STT needs_clarification; later stages skipped; ask to repeat |
| Intent ambiguous or required parameters missing | 200 needs_clarification | Preserve input; intent null, parameters {}; intent stage needs_clarification; action stages skipped |
| Intent unsupported | 200 unsupported | Intent null; intent stage unsupported; vision skipped; explain supported scope |
| Registered intent has no approved assistant handler | 200 unsupported | Preserve recognized intent and parameters; skip action stages; explain supported scope |
| Visual intent but missing image | 200 needs_clarification | Preserve recognized intent and parameters; vision null and stage skipped; request capture |
| Vision returns no detections | 200 completed | Preserve empty detection evidence; say no supported objects were detected, not that no objects exist |
| Vision technically fails after intent succeeds | 200 partial | Preserve input and recognized intent; vision null; failed vision stage and PARTIAL_RESULT warning; no scene description |
| STT or intent technically fails | Non-2xx common error | Essential language pipeline unavailable; no successful assistant result |
| Overall deadline before useful intent | 503 INFERENCE_TIMEOUT | Standard error |
| Overall deadline after useful intent while vision pending | 200 partial | Same as vision timeout failure; preserve useful result, omit unverified scene claims |
| Optional subsequent TTS fails | Separate TTS non-2xx | Assistant text result stays available; UI shows audio failure and retry |

Example partial result for the same text request:

```json
{
  "request_id": "example-assistant-002",
  "data": {
    "status": "partial",
    "transcript": null,
    "input_text": "شو قدامي؟",
    "intent": "describe_scene",
    "parameters": {},
    "response_text": "فهمت طلب وصف الصورة، لكن تحليل الصورة غير متاح الآن.",
    "vision": null,
    "stages": [{"stage": "stt", "status": "skipped", "error": null}, {"stage": "intent", "status": "completed", "error": null}, {"stage": "vision", "status": "failed", "error": {"code": "MODEL_UNAVAILABLE", "message": "تحليل الصورة غير متاح الآن.", "retryable": true}}]
  },
  "warnings": [{"code": "PARTIAL_RESULT", "message": "تعذر إكمال تحليل الصورة.", "stage": "vision"}],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

Correlate internal calls and configured component versions using the parent request ID in backend logs, without exposing raw model diagnostics or adding per-component metadata to every response.

Proposed scene wording uses owner-reviewed templates populated only from returned detections. Do not infer distances, unseen objects or safe routes. Requests for navigation outside scope should be unsupported, not turned into advice. After receiving response_text, the frontend can call `/api/speech/synthesize` for spoken output, including clarification. A later TTS failure requires an accessible UI fallback; a text-only error is insufficient for blind users.

Other errors: 400, 413, 415, 422, 429, 500, 503 as appropriate before useful partial results exist. Dependencies: STT/intent/vision interfaces, response templates, capture consent, browser audio playback and end-to-end benchmark. Questions: Q-TEAM-04, Q-STT-01, Q-NLP-01/05, Q-VISION-01/04, Q-TTS-01/04.

## 10. GET /api/health

**PROPOSED / PENDING TEAM CONFIRMATION.** Owner: Nour. Report backend liveness and a snapshot of component availability without loading models or running inference per health request.

Request: no body, no request content type and no parameters. A functioning health handler returns HTTP 200 with the JSON success envelope, even when models are unavailable. HTTP status answers whether the backend can serve this check; the body separately reports real-component readiness.

Response `data`: required `status: "ok"`, `service: string` (value `noor-ai`), `models_ready: boolean`, `components: HealthComponent[]`.

`HealthComponent`: required `module: "sign" | "sign_lookup" | "stt" | "intent" | "vision" | "tts"` and `status: "ready" | "unavailable" | "mock"`. Return exactly one entry per core component. `ready` means its real inference/rule/asset component is initialized and usable; `mock` means only its explicit fixture adapter is available; `unavailable` includes missing, loading or failed initialization. Optional sound is excluded.

`models_ready` is true only when all six real core components have status `ready`. It is false if any component is `mock` or `unavailable`. It summarizes operational availability for the full demo, not model accuracy. A false value does not disable unrelated working endpoints. There is no `degraded` state or model-driven 503 rule on this route. Actual inference routes return 503 MODEL_UNAVAILABLE when a component they need cannot run; mocks are never substituted silently.

| Backend/check condition | HTTP | Body interpretation |
| --- | --- | --- |
| All real core components available | 200 | status ok; models_ready true |
| Any mock or unavailable component | 200 | status ok; models_ready false; inspect component statuses |
| Health handler itself fails | 500 | Common INTERNAL_ERROR shape; no healthy result claimed |
| Backend unreachable | No application response guaranteed | Client/network failure; do not infer readiness |

```http
GET /api/health
Accept: application/json
```

```json
{
  "request_id": "example-health-001",
  "data": {
    "status": "ok",
    "service": "noor-ai",
    "models_ready": false,
    "components": [{"module": "sign", "status": "mock"}, {"module": "sign_lookup", "status": "mock"}, {"module": "stt", "status": "mock"}, {"module": "intent", "status": "mock"}, {"module": "vision", "status": "mock"}, {"module": "tts", "status": "mock"}]
  },
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "system"}
}
```

No inference, scores, secrets, device paths or stack traces are returned. Unexpected handler failures use 500 INTERNAL_ERROR. Invalid body/query uses 400 INVALID_INPUT. Cached component initialization state is the dependency. Nour maintains these statuses; owners supply initialization/error behavior, not a separate health service. Questions: Q-TEAM-05/06 on resources and lifecycle.

## 11. POST /api/sound/classify (deferred)

**DEFERRED / NOT APPROVED FOR IMPLEMENTATION.** Potential owner: Nour. Experimental environmental sound classification, separate from STT. No model or dataset has been selected; no route should be added to the core skeleton without separate authorization.

Candidate request: `multipart/form-data` with required `audio: binary file`, using the audio profile only if sound evaluation validates it. Recording window and preprocessing may differ from STT and must be confirmed.

Candidate `data`: required `status: "classified" | "unknown"`, `prediction: SoundPrediction | null`, `reason: "low_confidence" | "unrecognized" | null`. `SoundPrediction`: required `label_id: string` and `display_text: string`; optional `score: number | null`. Classified requires prediction and null reason; unknown requires null prediction and non-null reason. Tentative labels such as knocking, baby crying, selected alarms and background are dataset-dependent proposals. A learned background class is distinct from model abstention.

```http
POST /api/sound/classify
Content-Type: multipart/form-data; boundary=noor-example

--noor-example
Content-Disposition: form-data; name="audio"; filename="sound.wav"
Content-Type: audio/wav

<binary environmental audio bytes>
--noor-example--
```

```json
{
  "request_id": "example-sound-001",
  "data": {"status": "unknown", "prediction": null, "reason": "unrecognized"},
  "warnings": [],
  "meta": {"contract_version": "0.1-draft", "execution": "mock"}
}
```

If later approved: validate media/duration, use 200 for classified/unknown and common errors 400/413/415/422/429/500/503. No UNSUPPORTED_LANGUAGE requirement applies to environmental audio. Dependencies: licensed dataset, leakage-aware held-out split, baseline/model evaluation, score semantics, preprocessing and false-alert study. Confirm window size, thresholds and alert smoothing experimentally. Repeated predictions do not establish calibrated certainty, especially for overlapping windows. This is not a certified alarm system and browser background/closed monitoring is not promised.

## 12. Owner callable handoff and contract acceptance

The public HTTP shapes are stable targets for review, not a requirement that every raw model emits the same dictionary. Proposed in-process interfaces appear in [architecture](architecture.md#4-owner-callable-boundaries). For review, owners can provide a planned output shape clearly labeled illustrative. Before real integration, each owner supplies an actual raw-output example, its mapping to this contract and supported abstention/error behavior. Adapters must reject unmappable outputs rather than guess.

Minimum P0 review before approving v1.0 (see the per-interface table in [owner questions](model-owner-questions.md#minimum-p0-interface-decisions)):

- [ ] Each owner reviews their interface using Accepted, Accepted with changes, or Not yet decided; minimum P0 decisions are listed in the owner checklist.
- [ ] Approve sign-language ID registry, supported signs, intent IDs, object labels and asset curator.
- [ ] Confirm Arabic/dialect coverage and language-review responsibilities.
- [ ] Agree on candidate public upload profiles and who supplies preprocessing; label any remaining experimental limits explicitly.
- [ ] Agree on optional score meaning/range or no score, and unknown/clarification mapping; remove unsupported promised outcomes.
- [ ] Agree on the public bbox coordinate convention and mapping responsibility.
- [ ] Confirm TTS binary format and separate assistant synthesis flow.
- [ ] Approve partial failure, user-triggered image capture and the common error/response conventions.

P1/P2 checks before real integration or the final demo, not prerequisites for discussing/accepting the planned interface:

- [ ] Test actual browser recordings, decoding, owner preprocessing and corrupt/empty media handling.
- [ ] Confirm bbox transforms with a known image and expected coordinates; evaluate any model rejection thresholds.
- [ ] Verify retry/cancellation behavior and cleanup after model work actually stops.
- [ ] Benchmark limits, concurrent memory use, timeouts and CPU viability on the demo hardware.
- [ ] Verify module, model, dataset and clip licensing and SIC training requirements.
- [ ] Provide versioned handoff examples, dependency manifests and owner tests.
- [ ] Check every contract outcome has an accessible Figma state, including missing permissions and speech failure.
- [ ] Review privacy/temporary-file cleanup and future public-demo exposure.

Future meaningful tests: successful and uncertain results for every domain; strict missing/extra fields; invalid media and limits; mapping/label mismatch; malformed model output; assistant clarification and partial vision failure; TTS success versus JSON error handling; mock/model health distinction; cleanup after success/failure; end-to-end Arabic capture and playback. No tests or implementation are created by this documentation task.

## 13. Reference basis

Primary project source: `../Noor_AI_Project_Documentation.docx`, read without modification on 2026-11-06. User authorization defines current scope and ownership boundaries.

Technical references consulted during planning: [FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/), [FastAPI file/binary responses](https://fastapi.tiangolo.com/advanced/custom-response/), [browser camera/microphone requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia). These explain mechanisms, not confirmation of any team's model capabilities.
