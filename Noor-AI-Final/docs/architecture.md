# Noor AI proposed application architecture

Status: **PROPOSED / PENDING TEAM CONFIRMATION**. Date: 2026-11-06.

Scope: a three-week SIC academic prototype beginning November 25, 2026. This document describes a design, not implemented infrastructure. Primary source: `../Noor_AI_Project_Documentation.docx`, read without modification. Public fields and outcomes are defined by [API contracts v0.1](api-contracts-v0.1.md); unresolved assumptions are in [owner questions](model-owner-questions.md) and [decision status](api-decisions.md).

## 1. Goals and boundaries

Deliver three accessible workflows: limited-vocabulary Sign-to-Text, Arabic text to supported recorded signs, and a limited Arabic voice/visual assistant. Prefer short recordings/still images and measurable model behavior. Avoid promises of continuous translation, autonomous navigation or reliable background monitoring.

Recommended stack: React, Vite, TypeScript and Tailwind CSS; Python, FastAPI and Pydantic; Figma for UI design. This recommendation is authorized for documentation, not approved on behalf of all teammates. No database, user account system, paid service or microservice deployment is required by the current MVP.

## 2. Components and ownership

| Component | Owner | Responsibility |
| --- | --- | --- |
| Web UI | Nour | Accessible RTL screens, camera/mic consent, capture, playback, status/error recovery |
| FastAPI routes | Nour | HTTP parsing, application limits, status codes and response types |
| Pydantic schemas | Nour | Public input/output structure and cross-field invariants |
| Workflow services | Nour | Required-stage ordering, deadlines, partial results and domain-outcome handling |
| Model adapters | Nour, with owner-supplied mappings | Convert agreed inputs/outputs; validate versions, labels and coordinate conversions |
| Sign inference/preprocessing | Mohammed Ali | Dataset, extraction, training, model inference and evaluation |
| STT inference/preprocessing | Mohammad Saleh | Audio decoding requirements, model-specific transformations, transcription and evaluation |
| Vision inference/preprocessing | Zahraa Altekreeti | Image preparation, detections, class/box semantics and evaluation |
| TTS inference/preprocessing | Khuzama Alabdulhamid | Text preparation, synthesis, waveform semantics and evaluation |
| NLP/intent/sign preparation | Eman Sawalha | Arabic understanding, unknown handling, sign mapping and reviewed response wording |
| Sign clip curation/review | Pending assignment | Recording rights, metadata, quality, language suitability and sequence review |

Nour has confirmed Eman Sawalha owns NLP, intent recognition, text-to-sign preparation and lookup.

FastAPI routes resemble Express route handlers. A Pydantic schema declares what data is accepted and returned; it is not the ML model. An adapter resembles an SDK wrapper: it converts documented representations without changing the underlying model's learned behavior. A workflow service is the application logic that composes those wrappers.

## 3. Module relationships

```mermaid
flowchart TD
  Client["React web client"] --> API["FastAPI routes and schemas"]
  API --> Services["Workflow services"]
  Services --> Adapters["Validated model adapters"]
  Adapters --> Sign["Sign module: Mohammed"]
  Adapters --> STT["STT module: Mohammad"]
  Adapters --> NLP["NLP and lookup: Eman"]
  Adapters --> Vision["Vision module: Zahraa"]
  Adapters --> TTS["TTS module: Khuzama"]
  NLP --> Catalog["Curated sign asset manifest"]
```

Diagram groups are logical boundaries, not independently deployed servers. Prefer direct Python calls within one backend where dependencies permit. The web client never imports model frameworks or assumes the shape of a raw tensor/model result.

If a module cannot coexist due to verified Python/CUDA/framework conflicts or hardware requirements, isolate that component behind the same adapter interface. A separate process or service is a later evidence-based option, not a requirement for five Flask servers. No model-specific rewrite should be assigned to Nour to make the monolith possible.

## 4. Owner callable boundaries

**PROPOSED / PENDING TEAM CONFIRMATION.** The following names are interface sketches, not source code or required existing functions. Owners may preserve their own callable names if the mapping is documented.

| Component | Conceptual callable | Owner-provided input/output agreement |
| --- | --- | --- |
| Sign | `recognize_sign(video, sign_language_id)` | Validated local media reference or agreed sequence; label/unknown outcome and optional actual score |
| STT | `transcribe(audio, language, dialect_hint)` | Media reference/prepared waveform with explicit sample rate; transcript/domain outcome |
| Intent | `predict_intent(text, language)` | Arabic text; intent ID, parameters and uncertainty behavior |
| Lookup | `lookup_signs(text, language, sign_language_id)` | Text; ordered mapping units, known asset IDs and missing units |
| Vision | `analyze_image(image)` | Explicit orientation/color/shape; class IDs, actual boxes and optional scores |
| TTS | `synthesize(text, language)` | Plain text; playable bytes/path or waveform with exact rate/channels |

Media reference means a request-scoped handle/path owned by the application; clients never send filesystem paths. If owners require decoded arrays, they supply or approve decoding/normalization. The boundary must state dtype, dimensions, rate, units and lifetime where applicable. Owner modules should not require an HTTP server just to be called.

Before integration each owner provides a versioned artifact, dependencies, initialization function, inference signature, examples, error mapping, thread-safety statement and basic tests. Loading occurs once during startup/explicit lifecycle management, not on every request. If a model is unavailable, dependent inference endpoints report 503 while health can still report a live backend with models_ready false. Owners supply initialization behavior; Nour maintains availability status.

For contract approval, owners need only the minimum P0 interface decisions in the owner checklist; completed training and final benchmarks are not prerequisites. Nour builds the HTTP envelope with request_id, warnings and two metadata fields (contract_version and execution). Model/label/intent-registry versions are recorded in the handoff and backend release configuration, not required in every model return or API response. An explicitly mixed mock/model workflow is labeled mixed; real failures never silently trigger fixtures.

Scores are optional finite numbers or null, with meaning/range documented only when a score is exposed. Owners may omit scores. No nested score metadata or calibration study is required; tested thresholds and inference correctness remain owner responsibilities.

Adapters may map a supplied numeric index to a stable label, serialize framework-specific scalars, or reverse a documented image transform. They must not guess a label mapping, invent a confidence value, infer distances from box size or silently repair arbitrary invalid model output. Unknown mappings or nonfinite numbers fail the boundary with INVALID_MODEL_OUTPUT.

## 5. Workflow coordination

### 5.1 Sign-to-Text

1. User selects the confirmed sign language and records one short sign after camera consent.
2. `/api/sign/recognize` validates the upload, then invokes the sign adapter and owner module.
3. The UI displays a recognized sign or a specific available uncertainty outcome with retake guidance.
4. Optional speech uses `/api/speech/synthesize` after recognition. Speech failure does not discard the recognized text.

The video public boundary is proposed. If Mohammed supplies landmarks-only inference, extraction must match his training pipeline. Browser-side landmarks are not assumed interchangeable with Python extraction. Reopen the API before implementation if landmarks must be the public input.

### 5.2 Text-to-Sign

1. `/api/sign/lookup` receives bounded Arabic text and an explicit target sign-language ID.
2. Eman's module normalizes and maps text into ordered units and asset IDs.
3. A curated manifest resolves permitted asset IDs to playback URLs.
4. The client shows available clips and missing units in context.

Do not silently skip missing words, fabricate a sign asset or call word-by-word coverage a grammatical translation. An assigned reviewer should assess the vocabulary and sequence. Static clip delivery needs its own rights, origin and browser-playback checks; a database is not required for a small versioned manifest.

### 5.3 Voice and visual assistant

```mermaid
flowchart TD
  Input["Text or audio plus optional captured image"] --> Audio{"Audio input?"}
  Audio -->|Yes| STT["STT"]
  Audio -->|No| Intent["Intent recognition"]
  STT -->|Usable transcript| Intent
  STT -->|No usable speech| Clarify["Ask user to clarify"]
  Intent -->|Unknown or ambiguous| Clarify
  Intent -->|Visual intent| Image{"Image supplied?"}
  Image -->|No| Clarify
  Image -->|Yes| Vision["Vision inference"]
  Vision -->|Evidence| Answer["Grounded Arabic response"]
  Vision -->|Technical failure| Partial["Partial response with failure status"]
```

Essential STT/intent technical failures use the API error envelope; domain uncertainty uses 200 clarification. The graph's no-usable-speech branch is a domain result, not a blanket catch for model crashes.

The proposed `/api/assistant/ask` returns text, intent, evidence and stage outcomes. The frontend separately requests TTS for response_text and plays the returned audio. This keeps structured evidence available when synthesis fails. Internal services call adapters directly, not their own public HTTP endpoints.

Proposed image strategy: the user explicitly captures a still image for the current interaction, can retake it, and is asked to capture one if a visual intent needs it. No image timestamp or server freshness window is required. Do not silently reuse an earlier scene. Results describe the submitted image, not a certified current or safe environment. A clarification submission contains the relevant text again; the MVP has no server-side conversation state.

`describe_scene` is the proposed first entry in a versioned, team-approved intent registry. Each additional entry defines an ID, parameter schema (field types and requiredness), Arabic examples and clarification behavior. Eman and Nour agree its assistant handler and evidence needs before execution. The assistant validates parameters and reports an unsupported result for a registered intent without an approved handler; it never dispatches arbitrary model output. Missing parameters trigger clarification. Handler stage plans can vary; the diagram and examples show describe_scene, not a permanent restriction on NLP.

Descriptions use reviewed templates grounded in detections. No detections does not establish an empty or safe scene. Optional audio fallback must be usable by blind users and cannot assume local browser speech is installed.

## 6. Media, privacy and resource handling

- JSON carries structured text; multipart carries media and string metadata. Decoding limits are separate from model preprocessing requirements.
- Validate bytes, MIME/container/codec, duration, dimensions, orientation and decompressed size. Public candidates and provisional limits live in API section 2.5 so they do not drift across documents.
- Camera/microphone capture requires explicit consent. Show when recording is active and release capture tracks when stopping/leaving the feature.
- Generate server-owned temporary names in an application-owned directory during future implementation. Reject arbitrary file paths and remote inference URLs.
- Do not persist raw media, transcripts or generated audio by default. Clean temporary data after the consumer finishes, including error paths. Do not use uploads for training without a separate consent policy.
- A client disconnect or timeout is not proof that a native model stopped. Track running work, keep its file handles valid, and clean them when it actually exits. Use age-based startup cleanup for abandoned application-owned files; never delete unknown user directories.
- Log request IDs, component names, timing and sanitized errors. No raw media/text, stack traces in user responses, or sensitive path disclosure. Agree operational log retention before deployment.
- Return `Cache-Control: no-store` for user-derived inference responses and generated audio. Curated sign clips may use separately defined static-asset caching.

## 7. Dependency compatibility, performance and hosting

Use a single Python environment only after checking the owners' Python, framework and system-decoder requirements. Different ML frameworks are allowed. Pin the agreed set during the later implementation milestone; no installation is part of Step 1.

CPU inference is the first benchmark target where feasible. Measure per-module load time, inference time, memory and complete assistant latency; test the total resident model set, not just each model alone. Hosted process workers may each load model weights, multiplying memory. Start with one process and one admitted inference request as a provisional demo default.

CPU-heavy inference must not block unrelated application handling. Later implementation can use an appropriate bounded execution mechanism; marking a function async does not make model computation nonblocking. Response deadlines, inference cancellation and busy admission are separate concerns. Do not accept unlimited work after returning timeouts while old computations continue.

A static frontend and an API on different origins need explicit CORS configuration and HTTPS for browser capture in deployment. No hosting provider, GPU service or cost is committed. Choose deployment only after compatibility and memory/latency measurements. Prepare a reproducible local demo option if online inference is impractical; do not claim five models fit a free tier.

## 8. Proposed repository layout

Only the four Step 1 documentation files exist as deliverables of this task. Everything else below is a future suggestion, to be created only after authorization.

| Future path | Purpose |
| --- | --- |
| `docs/` | Contracts, decisions, owner handoffs and later setup/evaluation notes |
| `backend/app/main.py` | Application construction and lifecycle |
| `backend/app/api/` | Thin FastAPI routes |
| `backend/app/schemas/` | Public request/response and cross-field validation |
| `backend/app/services/` | Workflow orchestration and response assembly |
| `backend/app/adapters/` | Owner interface wrappers and boundary normalization |
| `backend/app/core/` | Configuration, errors, logging and resource controls |
| `backend/tests/` | Boundary, route, adapter and orchestration tests |
| `frontend/src/features/` | The three workflow screens and UI states |
| `frontend/src/components/` | Shared accessible components |
| `frontend/src/api/` | HTTP client and TypeScript public types |
| `frontend/src/styles/` | Design tokens, RTL and global styles |
| `frontend/tests/` | UI behavior and end-to-end interaction tests |
| `modules/` | Owner-maintained packages if shared-repository delivery is approved |
| `assets/signs/` | Versioned curated manifest and permitted small clips |

Large datasets/weights should have reproducible acquisition instructions, not automatic Git inclusion. Owners may deliver packages separately if the team chooses that arrangement. No repository initialization, Git writes or artifact downloads are authorized here.

## 9. Mock-first integration and validation

`GET /api/health` separates three facts: HTTP 200/status ok means the backend health handler is live; models_ready is true only when all six real core components are initialized; each component is ready, mock or unavailable. Mock availability never proves real-model readiness. Missing models do not turn health into a 503; inference routes return 503 when their required component is unavailable. An unexpected health-handler failure uses 500 INTERNAL_ERROR. This single health route needs no optional/required flags or degraded state.

1. Review v0.1 using Accepted, Accepted with changes, or Not yet decided per interface. Resolve minimum P0 answers; retain draft status until the team approves v1.0 semantics and provisional limits.
2. After separate implementation authorization, create the FastAPI skeleton with deterministic success, uncertainty and failure fixtures. Mock status must remain visible in metadata/health.
3. Build frontend screens against those same shapes and fixtures; do not scatter raw model details into UI components.
4. Integrate one owner package at a time after its handoff satisfies the boundary. Keep mock and model modes explicit; never silently fall back to mocks when a real model fails.
5. Run meaningful contract and workflow checks before moving to the next component.
6. Test complete workflows on the demo hardware and representative Arabic inputs; verify privacy cleanup and accessible recovery paths.

Tests should check behavior, not duplicate code structure: malformed/oversized inputs, unknown labels, nonfinite scores, bbox transforms, missing clips, silence, uncertainty, partial vision failure, TTS JSON errors, model readiness and cleanup after actual work finishes. Owners test inference correctness; Nour tests boundary consistency and workflows. Mixed-module failures need collaborative diagnosis.

## 10. Figma, accessibility and future Flutter

Work on low-fidelity screens alongside contract review. Map recognized, unknown, unsupported, clarification, partial and unavailable outcomes to explicit UI states. Avoid progress percentages that the backend cannot provide. Include permission denial, busy/retry, loading, cancellation, missing assets and speech playback failure.

Prepare three palette proposals and check actual text/control/focus contrast before team selection. Arabic RTL, readable labels, keyboard navigation, screen-reader status announcements, large controls, reduced motion and non-color-only feedback belong in the component system from the start. Do not announce complete WCAG conformance without an audit.

TypeScript is proposed for compile-time API/UI checking; runtime data still needs validation. UI types should track the approved schema. A future Flutter client can reuse the same JSON/multipart contracts, stable IDs, audio bytes and media URLs. Browser-specific capture permissions and codecs stay in the client layer. Flutter implementation, streaming and mobile background monitoring are deferred.

## 11. Suggested delivery gates

| Gate | Required evidence |
| --- | --- |
| Before implementation | Reviewed v1.0 contract, P0 answers and separate user authorization |
| First capstone week | Mock-connected UI and reproducible owner handoffs; narrow supported scope |
| Second capstone week | Incremental real-model integration and complete-workflow benchmarks |
| Final capstone week | Scope freeze, accessibility/recovery checks, evaluation evidence and demo rehearsal |

This schedule is proposed, not a commitment made on behalf of teammates. Sound Guardian proceeds only if separately approved and core integration is stable; it must not delay required workflows.

## 12. Technical reference notes

- [FastAPI multipart uploads](https://fastapi.tiangolo.com/tutorial/request-files/): file inputs and multipart versus JSON mechanics.
- [FastAPI custom/file responses](https://fastapi.tiangolo.com/advanced/custom-response/): binary audio transport options.
- [MDN getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia): secure contexts and browser permission behavior.
- [TypeScript basic types](https://www.typescriptlang.org/docs/handbook/2/basic-types.html): static type checking does not supply runtime validation.

These support framework/browser mechanics. Candidate model formats, performance and hardware suitability must still be established by owners and experiments.
