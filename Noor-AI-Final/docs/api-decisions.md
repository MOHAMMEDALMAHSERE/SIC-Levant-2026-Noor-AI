# Noor AI API and architecture decision register

Date: 2026-11-06. Contract draft: `0.1-draft`.

This register distinguishes source requirements, user direction, proposals and unanswered questions. No entry claims team approval unless evidence is recorded. [API contracts](api-contracts-v0.1.md), [architecture](architecture.md) and [owner questions](model-owner-questions.md) comprise the Step 1 review package.

## 1. Status definitions

| Status | Meaning |
| --- | --- |
| CONFIRMED PROJECT REQUIREMENT | Explicitly stated in the source documentation or current user authorization; source is recorded |
| PROPOSED | Concrete recommendation for review, not an implemented capability |
| PENDING TEAM CONFIRMATION | Team/owner acceptance or missing evidence is still required |
| OPEN TECHNICAL QUESTION | An answer is not available yet |
| DEFERRED | Excluded from the core implementation scope unless separately authorized |

User approval to draft a proposal is not collective approval of the proposal. An illustrative payload is not evidence of a trained model or accepted language vocabulary.

## 2. Confirmed project requirements and constraints

| ID | Requirement | Evidence/source | Boundary |
| --- | --- | --- | --- |
| R-01 | Support sign recognition, recorded-sign lookup and Arabic voice/visual assistance | Original project documentation and master handoff | Limited supported vocabulary/commands/objects, not unrestricted translation |
| R-02 | Six module/application owners; Eman Sawalha owns NLP, intent recognition, text-to-sign preparation and lookup | Original role sections and Nour's explicit Step 1B confirmation | Eman's ownership is confirmed; interface proposals still need review |
| R-03 | Owners supply inference, setup, examples, evaluation and limitations; team collaborates on integration | Original documentation and authorization section 6 | Nour is not responsible for rebuilding teammates' models |
| R-04 | Nour owns frontend/backend, schemas, adapters, orchestration and application testing | Current authorization | Model internals remain owner-controlled |
| R-05 | API contract review precedes implementation | Master handoff and Step 1 authorization | v0.1 draft, owner review, v1.0 agreement, then separately authorized mocks |
| R-06 | Modify only the four existing authorized Markdown files in Step 1B | Step 1B authorization | No additional files, implementation, training, installation, deployment or Git writes |
| R-07 | Work only in `C:\Users\user\Noor-AI-SIC` and preserve the original Word document | Step 1 authorization | No alternate project root or outside artifact |
| R-08 | Academic prototype, three-week capstone beginning November 25, 2026 | Master handoff | Timeline is user-provided; exact submission date not independently confirmed |
| R-09 | Arabic and appropriate RTL/accessibility behavior; explicit camera/mic consent | Master handoff | Detailed UI and actual language/dialect coverage still require review |
| R-10 | No unsupported object/distance claims, navigation guarantee or invented scores | Documentation and master handoff | No detection is not proof of absence/safety |
| R-11 | Sound Guardian and Flutter remain optional/deferred | Current handoff and authorization | Neither blocks the core review package |

## 3. Proposed decisions awaiting team approval

All decisions in this table are **PROPOSED / PENDING TEAM CONFIRMATION**. No team approval has yet been recorded.

| ID | Proposed decision and rationale | Trade-off / alternative | Approval or evidence needed |
| --- | --- | --- | --- |
| D-01 | React + Vite + TypeScript + Tailwind; FastAPI + Pydantic; Figma | TypeScript adds a modest learning cost but helps API/UI consistency | Team acceptance; runtime validation remains necessary |
| D-02 | One modular Python backend with direct adapter calls | Separate environments/processes if real incompatibility emerges | Owner dependency matrix and total-memory test |
| D-03 | Eight public core routes at the specified `/api/...` paths | Route-path versioning such as `/api/v1` can be agreed before implementation | Team accepts path stability; do not silently change provided URLs |
| D-04 | JSON for text and multipart for uploads; assistant always multipart | Separate request schemas would add complexity | Browser and owner format tests; strict field rules |
| D-05 | Public sign input is short video; owner supplies matching extraction | Public landmarks could reduce transfer but couple client to extractor/version | Mohammed confirms feasible extraction boundary |
| D-06 | Short capture-based inference and still images first | Streaming adds scheduling, segmentation and cancellation complexity | Team acceptance and demo interaction test |
| D-07 | Candidate audio/video/image profiles and limits in contract section 2.5 | Actual supported subset may be smaller; conversion adds decoder dependencies | Owner decode/preprocessing confirmation and browser samples |
| D-08 | Stable string label IDs with versioned numeric-class mapping | Raw numeric outputs are simpler internally but unsafe as unlabeled public semantics | Complete owner registries and shared sign vocabulary |
| D-09 | Optional numeric score or null; meaning/range documented in the module handoff | No calibration fields or study needed for contract approval; no invented values | Owner confirms score meaning if exposed; tested threshold before integration |
| D-10 | 200 for domain uncertainty; errors for invalid input and technical failure | Clients must inspect domain status rather than only HTTP success | Owners approve abstention/clarification distinctions |
| D-11 | Common JSON envelope; metadata only contract_version and execution; binary TTS uses three custom headers | Component versions move to handoff/release records; explicit mixed mode where configured | Nour supplies transport metadata; team reviews shapes and invariants |
| D-12 | Candidate WAV binary TTS with JSON failures; separate frontend synthesis request | Adds one request but preserves assistant text when speech fails | Khuzama confirms output; accessible failure path approved |
| D-13 | Versioned, team-approved intent registry; describe_scene with empty parameters is the proposed first entry | Additional entries require typed parameter schemas, examples and approved assistant handlers | Eman/Nour/team approve initial entries; no permanent one-intent restriction |
| D-14 | Assistant returns structured stage outcomes; downstream vision failure may be partial | A partial answer is not a fulfilled visual request and UI must say so | Team reviews essential versus optional-stage semantics |
| D-15 | User-triggered image capture with retake; no timestamp or strict freshness window | Server cannot certify scene freshness; describe only the supplied image | Team reviews simple capture flow and missing-image clarification |
| D-16 | Reviewed Arabic templates grounded only in returned detections | Less fluent/flexible than generative descriptions but auditable | Eman/Zahraa approve wording and labels |
| D-17 | Normalized xyxy boxes in oriented original-image coordinates | Adapter must reverse owner preprocessing accurately | Zahraa supplies transform and reference example |
| D-18 | Request-scoped media, no default transcript storage or training reuse | Limits history and requires fresh requests | Team approves consent, cleanup, logs and retention rules |
| D-19 | Provisional bounded concurrency/timeouts; CPU benchmark first | May limit throughput; native calls may outlive response deadlines | Benchmark full model set and confirm thread/cancellation behavior |
| D-20 | Mock-first deterministic integration; never silent model-to-mock fallback | Requires clear fixture management but enables parallel progress | v1.0 agreement and separate implementation authorization |
| D-21 | Health 200/status ok for backend liveness; models_ready true only when all six real core components are ready; per-component ready/mock/unavailable | No degraded/required flags; health stays 200 for missing models, dependent inference returns 503 | Nour implements status reporting; owners supply initialization behavior |
| D-22 | No database/accounts/complex infrastructure for the current MVP | No persistence or multi-user history | Revisit only for an agreed requirement |
| D-23 | Root-relative curated sign URLs resolved against the API/media origin | Static asset serving and licenses still need work | Assign asset curator, approve manifest and playback formats |

Document version, public API compatibility, model artifact version, label-set version and intent-registry version are distinct. `0.1-draft` still describes this review contract. IDs prefixed `example_` in payloads are fixtures. Before real integration supply actual provenance and agreed registries through the handoff/release record. Per-response component-version lists and X-Model-Version are not required. JSON bodies carry request IDs/version; binary TTS alone needs custom headers for request ID, contract version and mock/model mode.

## 4. Open technical questions

| ID | Open question | Required resolution | Linked questions |
| --- | --- | --- | --- |
| O-02 | Target sign language/variety and vocabulary not fixed | Explicit language ID, data suitability and supported labels; ASL experiments are not Arabic sign evidence | Q-TEAM-03, Q-SIGN-01/04 |
| O-03 | SIC training/adaptation requirements and permitted pretrained use unknown | Obtain authoritative course requirement before model commitments | Q-TEAM-02 |
| O-04 | Actual model input/output shapes and optional score behavior unknown | Minimum planned shapes and P0 choices first; actual callable examples and mappings before integration | Minimum P0 interface table in owner questions |
| O-05 | Browser recording compatibility and preprocessing ownership unsettled | Verify files from intended browsers, decode support and matching training preprocessing | Q-SIGN-02/03, Q-STT-01, Q-VISION-02 |
| O-06 | Arabic dialect and text normalization coverage unknown | Explicit supported scope and tests; do not infer from `ar` | Q-STT-02/04, Q-NLP-01/05, Q-TTS-02 |
| O-07 | Clip curator, rights and language reviewer unassigned | Assign people, manifest, license/provenance and reviewed sequence policy | Q-TEAM-03, Q-NLP-03/04 |
| O-08 | Model/dataset/weight/asset licensing not yet reviewed | Verify before selecting or distributing artifacts | Owner P1/P2 handoffs |
| O-09 | Total memory, CPU suitability, concurrency and demo hosting unmeasured | Benchmark modules together on intended hardware | Q-TEAM-05/06 |
| O-10 | TTS output codec/rate and accessible unavailable-speech fallback unconfirmed | Playable sample plus user-tested recovery strategy | Q-TTS-01/04 |
| O-11 | Owner uncertainty policies may not support proposed distinctions | Remove or merge unsupported outcomes before v1.0 | Q-SIGN-05, Q-STT-03, Q-NLP-02 |
| O-12 | Retention duration for sanitized operational logs and public-demo exposure unknown | Agree before deployment; no media persistence by default | Q-TEAM-08 |

## 5. Deferred functionality

| Item | Why deferred | Reopening condition |
| --- | --- | --- |
| Sound Guardian and `/api/sound/classify` | Optional additional model could delay integration | Core contracts/foundation stable and separate explicit authorization |
| Flutter mobile client | Website is the three-week priority | Core APIs stable and separate mobile scope approved |
| 3D avatar and rigging | Asset/animation effort exceeds core recorded-clip need | Relevant skills, reviewed motion data and time available |
| Continuous sign/voice streaming | Sequence segmentation, buffering and latency add complexity | Capture-based workflows work and streaming requirement is justified |
| Large-vocabulary translation | Dataset, grammar and evaluation requirements exceed bounded prototype | Suitable data and sign-language expertise available |
| Exact depth, safe navigation and obstacle guarantees | No validated method/evidence provided | Separate validation and scope approval; never implied by object boxes |
| Generative captioning / VQA | Grounding/evaluation and resource costs beyond initial detection | Clear need, owner evidence and review |
| Accounts, databases, conversation history | No agreed persistence requirement | Concrete user workflow requires them |
| Multiple independent model services | Complexity without demonstrated necessity | Dependency/device isolation proven necessary |
| Paid hosting/GPU commitment | Resource requirements unknown | Benchmark and explicit spending/deployment authorization |
| Continuous background sound monitoring | Browser lifecycle cannot support the claimed reliability | Separately scoped, validated platform design |

## 6. Review record and next milestone

| Event | Status / evidence |
| --- | --- |
| User authorized Step 1 documentation | Confirmed by current authorization prompt |
| User confirmed Eman Sawalha's ownership | Confirmed in Step 1B; no ownership question remains |
| User authorized targeted Step 1B revisions | Existing four files only; technical proposals remain at v0.1 |
| Original project documentation reviewed | Local Word document read on 2026-11-06 without modification |
| Draft proposals prepared | Four Markdown documents; no implementation |
| Team approval of v0.1 choices | Not yet received |
| Owner P0 answers | Not yet received |
| Contract v1.0 | Not yet approved |
| FastAPI/frontend/Git implementation authorization | Not granted by this task |

Next milestone: Nour reviews the revised v0.1 and shares it with the team when ready. Collect Accepted, Accepted with changes, or Not yet decided per interface and resolve the minimum P0 decisions in the owner checklist. Record reviewer/date and exact proposed changes; do not treat silence or an illustrative payload as approval. After owners agree v1.0 and Nour separately authorizes implementation, create a modular FastAPI skeleton with deterministic mocks and meaningful contract checks. No messages are sent by this task.

When updating a decision, record its ID, accepted/revised/rejected status, who agreed, date, evidence and affected contract sections. Do not retroactively mark this draft team-approved simply because code is later written.
