# Noor AI model-owner questions and handoff checklist

Status: **PROPOSED / PENDING TEAM CONFIRMATION**. Date: 2026-11-06.

Purpose: resolve [v0.1 API contract](api-contracts-v0.1.md) blockers before agreeing v1.0. Owners can answer before training finishes. An honest `Not yet decided` is preferable to an invented capability. No teammate has been contacted by this task. Nour has confirmed Eman Sawalha owns NLP, intent recognition, text-to-sign preparation and lookup.

Priority definitions:

- **P0: contract blocker**. Needed to settle public fields, semantics or ownership before v1.0.
- **P1: integration blocker**. Needed before replacing mocks with real inference.
- **P2: evaluation/deployment gate**. Needed before claiming a working, reliable demo.

The remaining questions are **OPEN**. Candidate formats, limits and fixture labels are review proposals, not actual model outputs. Respond per interface with **Accepted**, **Accepted with changes** (list exact fields/behavior to change), or **Not yet decided** (name the unresolved choice and next action). Record the reviewer, interface, proposed changes and date. No response is treated as approval; v0.1 remains a draft until the team agrees.

### Minimum P0 interface decisions

These are the minimum decisions needed to agree the public interfaces. A planned shape and an honestly labeled example are sufficient for review; trained weights, benchmarks, complete preprocessing internals and calibration are not P0 requirements. Actual preprocessing details and tested artifacts remain required before real integration. Owners do not implement HTTP envelopes, metadata, headers or health endpoints.

| Interface / reviewer | Minimum P0 answer | Related questions |
| --- | --- | --- |
| Sign recognition / Mohammed | Target sign language and initial labels; video versus landmark boundary and extraction owner; recognized/unknown shape; score absent or documented if exposed | Q-SIGN-01/02/04/05 |
| STT / Mohammad | Candidate public audio profile and preprocessing owner; Arabic scope; transcript and silence/unclear-speech outcomes; score absent or documented | Q-STT-01/02/03/04 |
| Vision / Zahraa | Initial label set; input image boundary; box-coordinate mapping responsibility; detections/empty outcome and optional score meaning; no distance claims | Q-VISION-01/02/03/04 |
| TTS / Khuzama | Text/language limits; raw return type and public playable format; synthesis failures; agreement on separate synthesis call | Q-TTS-01/02/03/04 |
| Intent / Eman | First registry entries and each parameter schema; supported Arabic scope; unknown, missing-parameter and clarification outcomes; optional score meaning | Q-NLP-01/02 |
| Sign lookup / Eman with Mohammed | Target sign vocabulary/IDs; ordered mapping and missing-unit shape; asset-manifest boundary and curator | Q-NLP-03/04, Q-TEAM-03 |
| Assistant / Nour with owners | Registry-to-handler mapping; required input/evidence; capture/clarification, grounded output and partial-failure behavior | Q-TEAM-04, Q-NLP-05 |
| Health / Nour | 200 means live backend; models_ready requires all real core components; mock/unavailable are separate component states | Contract section 10 |

For mixed P0 questions below, agree only interface-affecting choices now. Detailed transforms, final thresholds, sample artifacts, licenses and measurements are P1/P2 evidence. A label list may be provisional while drafting, but the agreed initial IDs and parameter shapes must be fixed for v1.0. The full numeric mapping is needed when the actual model is integrated. No score can be published with an unknown meaning; omit it or use null instead.

## 1. Questions for the whole team

| ID | Priority | Question / requested decision | Decision owner |
| --- | --- | --- | --- |
| Q-TEAM-02 | P1 | What exactly must SIC members train/adapt, and which pretrained models are permitted? Resolve before model selection; interface discussion can proceed meanwhile. | Team / course clarification |
| Q-TEAM-03 | P0 | Which sign language or regional variety and initial vocabulary are supported? Who sources clips, checks rights, maintains the asset manifest and arranges sign-language review? | Mohammed, Eman and team |
| Q-TEAM-04 | P0 | Approve user-triggered capture without a mandatory timestamp, stateless clarification and separate TTS. Start with proposed describe_scene; which additional registry entries, parameter schemas and assistant handlers should the team approve, if any? | Team with Nour |
| Q-TEAM-05 | P1 | Which machine will run the demo? Supply OS, RAM, CPU, available GPU/VRAM and whether the presentation must work without internet. Can the complete model set coexist? | All owners and Nour |
| Q-TEAM-06 | P1 | Verify provisional media limits, inference budgets and concurrency after measurements. What initialization/error behavior should Nour use for component availability, and how is each artifact version recorded? | All owners and Nour |
| Q-TEAM-07 | P0/P1 | P0: accept the shared public shapes/errors. P1: approve the proposed stack and framework compatibility before implementation. Nour owns request IDs, response metadata, HTTP headers and health reporting. | Team |
| Q-TEAM-08 | P2 | Confirm media consent, request-scoped retention, log retention duration, test participant permissions and any public-demo access controls. | Team with Nour |

## 2. Mohammed Ali: sign recognition

| ID | Priority | Questions to answer | Expected evidence |
| --- | --- | --- | --- |
| Q-SIGN-01 | P0 | Which sign language/variety, dataset and initial signs? Are examples isolated signs? Does the dataset actually match the proposed target language? | Dataset provenance/license and vocabulary list; ASL explicitly identified as ASL |
| Q-SIGN-02 | P0 | Can the module accept a short video? If it only accepts landmarks, can you supply the matching extraction/preprocessing function? Where should it run? | Proposed callable signature and one real input/output example |
| Q-SIGN-03 | P1; P0 if public landmarks | What extractor/version, point order, coordinate system, mirroring, frame rate, sequence length, masks, padding and normalization are required? What happens with missing hands or multiple people? | Owner-controlled preprocessing before integration; landmark schema required earlier only if it is the public input |
| Q-SIGN-04 | P0 | What do numeric model classes map to? What stable label IDs and Arabic display text should the API use? How do these align with the sign clip catalog? | Versioned complete mapping, not a few guessed examples |
| Q-SIGN-05 | P0 | Can score be omitted/null, or what meaning/range does a returned number have? How can the module abstain, and can it distinguish no hands, unsupported signs and low confidence? | Simple outcome agreement; no calibration metadata required; evaluated threshold is P1/P2 |
| Q-SIGN-06 | P1/P2 | What dependencies, artifacts, CPU/GPU needs and latency apply? How will you evaluate unseen signers/examples and recognition failures? | Reproducible setup, owner tests, evaluation split/results and benchmark |

Suggested first reply: target language + vocabulary, video/landmark boundary, preprocessing owner, one raw-output example and unknown-result behavior. Training can continue after this interface is agreed.

## 3. Mohammad Saleh: Arabic speech-to-text

| ID | Priority | Questions to answer | Expected evidence |
| --- | --- | --- | --- |
| Q-STT-01 | P0 | Which containers/codecs can be decoded? What sample rate/channels does inference require? Who supplies decoding and resampling? Are the draft WAV/PCM16 and WebM/Opus candidates feasible? | Input profile and callable example; identify unsupported browser formats |
| Q-STT-02 | P0 | Which Arabic varieties are in scope? Does `ar` select a model or language mode? Are dialect hints meaningful or should they be removed? | Supported language/hint registry and representative commands |
| Q-STT-03 | P0 | How are silence, unclear speech, empty transcripts and mixed-language recordings handled? Can no_speech and unintelligible be distinguished reliably? | One example for each supported outcome; conservative fallback otherwise |
| Q-STT-04 | P0 | What transcript format is returned? Can score be omitted/null, or what meaning/range does it have? Who owns normalization before Eman's input? | Planned or actual output clearly labeled; no score is acceptable; normalization details before integration |
| Q-STT-05 | P1/P2 | What duration and latency are practical on CPU? What dependencies/model license and training/adaptation approach apply? How do errors vary across speakers and noise? | Setup, benchmark, held-out evaluation and known limitations |

Suggested first reply: actual audio requirements, Arabic coverage, transcript shape and silence/error behavior. Nour integrates uploads; your module remains responsible for correct audio preprocessing and recognition.

## 4. Zahraa Altekreeti: computer vision

| ID | Priority | Questions to answer | Expected evidence |
| --- | --- | --- | --- |
| Q-VISION-01 | P0 | Which objects are supported and which are excluded? Supply the numeric-to-stable-ID mapping and Arabic display labels. Is object detection alone sufficient for the initial demo? | Complete versioned object registry |
| Q-VISION-02 | P0 | What image dimensions, color order, orientation and resizing/letterboxing are required? Which coordinate system does the raw model return? Can it map to the original oriented image? | Known image with raw boxes and expected normalized xyxy boxes |
| Q-VISION-03 | P0/P1 | P0: optional score meaning/range or no score, detection/empty/error shapes. P1: what owner-tested detection threshold and low-light behavior apply? | Clearly labeled output examples now; tested threshold/evaluation before real integration |
| Q-VISION-04 | P0 | Approve no metric distance, obstacle-safety or navigation claim in v0.1. Is any proximity output actually validated? If proposed later, what method and evidence support it? | Clear supported/unsupported capability list; experimental evidence for any extension |
| Q-VISION-05 | P1/P2 | What implementation and weight licenses, framework versions, dependencies and hardware requirements apply? What are latency, memory use and detection results on representative scenes? | Setup, licenses, owner tests, evaluation and benchmark |

Suggested first reply: class list, one raw detection output, bounding-box convention, preprocessing and empty-detection behavior. A fixture chair in the contract does not establish chair support in your chosen model.

## 5. Khuzama Alabdulhamid: Arabic text-to-speech

| ID | Priority | Questions to answer | Expected evidence |
| --- | --- | --- | --- |
| Q-TTS-01 | P0 | What does synthesis return: waveform, bytes or a path? Which actual codec/container, sample rate and channel count? Is WAV/PCM16 a practical public output? | Playable sample, format metadata and raw return shape |
| Q-TTS-02 | P0 | What Arabic varieties/text forms are supported? Who handles diacritics, punctuation, digits, names and Latin words? What text length is safe? | Text normalization rules and accepted/rejected examples |
| Q-TTS-03 | P0 | How does the module report unsupported text, synthesis failure, empty audio or unavailable model? Can it produce a complete validated clip before HTTP success begins? | Error/result examples and buffering requirements |
| Q-TTS-04 | P0/P1 | P0: approve separate synthesis after assistant text. P1: agree an accessible fallback if speech fails without assuming an installed browser/system voice. | Separate-call agreement now; usable playback/retry/fallback before integrated demo |
| Q-TTS-05 | P1/P2 | What model/license, training/adaptation, dependencies and compute are required? What are time-to-audio, memory use and pronunciation/clarity results for the agreed phrases? | Reproducible setup, sample audio, human evaluation and benchmark |

Suggested first reply: callable result type, playable output format, text rules and failure behavior. No confidence score is required for TTS.

## 6. Eman Sawalha: NLP, intent and sign lookup

Ownership is confirmed by Nour. Eman reviews both interfaces; agreeing the intent contract does not automatically approve the sign asset workflow.

| ID | Priority | Questions to answer | Expected evidence |
| --- | --- | --- | --- |
| Q-NLP-01 | P0 | Is describe_scene with no parameters an appropriate first entry? Which additional intents, if any, should enter the versioned team-approved registry, with what field types, required parameters and Arabic examples? Which have an approved assistant handler? | Initial registry and parameter schemas; no permanent one-intent restriction or invented commands |
| Q-NLP-02 | P0 | How are ambiguity, missing parameters and unsupported commands reported? Can score be omitted/null, or what meaning/range does it have? Which clarification behavior is supported? | Clearly labeled recognized/clarification/unsupported examples; no calibration requirement |
| Q-NLP-03 | P0 | What text normalization and word/phrase segmentation does sign lookup use? How are missing units reported? Can every ordered unit be accounted for without silently dropping words? | Text-to-units-to-assets example, including partial/unsupported input |
| Q-NLP-04 | P0 | How do lookup IDs match Mohammed's vocabulary and the asset manifest? Who supplies recordings, reviews grammar and approves playback order? | Shared IDs, asset metadata, rights and named reviewer/curator |
| Q-NLP-05 | P0 | Who approves Arabic scene and fallback wording? Can we use deterministic templates based only on detections, without unsupported distance or safety claims? How should STT text be normalized before intent inference? | Approved response templates and STT/NLP boundary examples |
| Q-NLP-06 | P1/P2 | What models/rules, dependencies, versions and training requirements apply? How are intent accuracy, abstention behavior and sign lookup coverage evaluated? | Reproducible setup, owner tests, evaluation examples and benchmark |

Suggested first reply: intent list, raw intent output and fallback examples, then one text-to-sign mapping with missing units. Response wording must remain grounded even if NLP internally uses a generative model.

## 7. Required module handoff before real integration

Each owner supplies the following for their component; this is an agreement proposal, not an assignment to Nour to manufacture missing pieces.

| Item | Minimum useful handoff |
| --- | --- |
| Entry point | Import path, callable signature, input type, output type and load/unload requirements |
| Preprocessing | Runnable or precisely documented owner-controlled preprocessing; raw/public input mapping |
| Examples | One ordinary success, one domain uncertainty, one invalid input and one technical failure where applicable |
| Labels and scores | Full stable mapping/version and agreed intent registry; optional numeric score meaning/range or explicit no score; owner-tested threshold policy where used |
| Artifacts | Source/version, model/rule/asset version and applicable label/intent-registry version, acquisition instructions and checksums where practical; backend records versions instead of requiring per-response lists |
| Dependencies | Python/framework versions, decoder/system packages and device requirements |
| Lifecycle | Thread safety, reentrancy, concurrency limit, timeout/cancellation behavior and temporary-file ownership |
| Evaluation | Task-specific results, split method, known limitations and realistic latency/memory measurements |
| Rights | Dataset, code, weights and clip provenance/licenses; recording consent if needed |
| Tests | Owner-owned basic inference checks and fixtures that may legally be used for integration |

Nour verifies the public boundary and workflow. If preprocessing or label correctness fails, the owner fixes their component and supplies a corrected handoff; Nour updates only authorized adapter/application mappings. Cross-module issues require joint diagnosis.


