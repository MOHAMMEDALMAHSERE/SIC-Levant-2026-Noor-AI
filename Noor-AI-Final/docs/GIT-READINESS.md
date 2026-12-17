# Git readiness review — November 21, 2026

The original repository preparation was limited to documentation, safe configuration examples, ignore rules and a Windows dependency snapshot. The subsequently authorized frontend regression corrections are recorded in section H. No Git write operation, upload, remote connection, deployment or real-model integration was performed.

**Readiness:** the 74-file candidate set is ready for a reviewed private initial commit of the mock application, with no detected secret/model-artifact blocker. Section F preserves the initial browser failures; section H records the corrections; section I records fresh passing backend, frontend and browser checks and the server-teardown limitation. Section J records the verified TTS checkpoint and blocked runtime test. Commit readiness is not a claim of release readiness or real-model integration.

## A. Existing Git state

The project directory is not a Git repository and is not nested inside a parent repository. `git rev-parse --is-inside-work-tree`, `git rev-parse --show-toplevel`, branch, remote and status inspection all reported that no repository exists. There is no current Git root, branch, remote, index or tracked history. Initialization will be needed later, at this project root only.

Existing ignore files were in `backend/` and `frontend/`; no root `.gitignore` existed. No Git configuration was changed. Because nothing is tracked, there are no already tracked secrets/generated files to remove. In a future repository, ignore rules alone cannot untrack a file or remove it from history; exposed credentials would also need revocation/rotation.

## B. Prepared files

All paths below are relative to the project root.

| Path | Change and purpose |
| --- | --- |
| `.gitignore` | New root exclusions for environments, generated output, private configuration, model artifacts and exact local reference/duplicate documents. |
| `README.md` | New project overview, tested prerequisites, architecture, complete setup/test/demo commands, environment reference, model boundaries and troubleshooting. |
| `docs/SETUP.md` | New beginner Windows restore guide with explicit directories and server shutdown instructions. |
| `docs/GIT-READINESS.md` | This review, validation record and future Git procedure. |
| `backend/.gitignore` | Expanded Python cache, environment, coverage and private configuration rules. |
| `backend/.env.example` | New safe reference for supported backend settings; explicitly not auto-loaded. |
| `backend/constraints-windows.txt` | New version-only dependency constraints for the Windows/Python 3.14.6 application/test dependency closure, without unrelated Anaconda packages or machine paths. |
| `backend/README.md` | Replaced the machine-specific setup path and unavailable `py` launcher with portable instructions; added constraints, setup link and fresh-checkout pytest directory creation. |
| `backend/DEMO.md` | Replaced three absolute command paths with repository-relative commands; ensured pytest's scratch parent exists and uses a unique directory. |
| `frontend/.gitignore` | Added coverage, Vite caches, TypeScript build metadata and example exceptions. |
| `frontend/.env.example` | Explained optional local configuration, public Vite values and demo behavior. |
| `frontend/README.md` | Replaced the absolute setup path and linked current setup/validation. |

The original Word document and the four shared files (`docs/api-contracts-v0.1.md`, `docs/api-decisions.md`, `docs/architecture.md`, `docs/model-owner-questions.md`) were verified against pre-edit SHA-256 hashes and remain unchanged. Application sources and tests were unchanged during the initial preparation; the later authorized frontend changes are listed in section H. Frontend manifests/lockfile and original backend requirements remain unchanged.

Verification produced ignored files under `backend/.work/git-prep-restore/`, pytest scratch directories, frontend build/test output and local package caches. The separate restore workspace contains a new venv and frontend installation; the original development environments were preserved. No setup automation script was added because the explicit commands suffice.

## C. Recommended commit contents

- `backend/app/`, `backend/tests/`, runtime/development requirements and Windows constraints.
- `frontend/src/`, `frontend/tests/`, `index.html`, package manifest and **frontend** lockfile, TypeScript/Vite/ESLint/Playwright configuration and the safe project `.npmrc`.
- Root/frontend/backend ignore rules and safe `.env.example` files.
- README files, `backend/DEMO.md`, historical `frontend/VALIDATION.md`, the four shared documents, this review and `docs/SETUP.md`.
- `backend/assets/demo.mp4` (4,301 bytes), the required simulated card fixture. Font dependencies are restored through npm; do not commit installed packages.

## D. Exclusions and sensitive-content review

The ignore-aware file inventory retains the application, tests, required small fixture and examples while excluding:

- `.venv/`, `venv/`, dependencies, Python caches/coverage and npm/Vite caches.
- `dist/`, `dist-demo/`, browser reports, traces, profiles, validation tools and logs.
- Real `.env` variants, common key/certificate/credential files and local credential folders.
- Model weights/checkpoints (`pt`, `pth`, `ckpt`, `safetensors`, `onnx`, `h5`, `hdf5`, `tflite`, `pb`, `gguf`, `ggml`, named PyTorch binary weights) and model caches.
- `.work/`, uploads, recordings and generated inference outputs. Media extensions are not blanket-ignored, so necessary fixtures remain eligible.
- Exact local-only files: `Noor_AI_Project_Documentation.docx`, `docs/docs.rar`, `last in model owner questions.md`, and the empty root `package-lock.json`. These files remain on disk. The root lockfile has no root package manifest and is not used for installation.

Text review searched intended source/configuration/documentation for token/key patterns, credential assignments, authentication cookies, personal paths and sensitive-log references. No actual credentials, authentication cookies or private keys were identified in intended commit contents. Secret/cookie markers in tests are synthetic fixtures; package-lock matches are dependency names. No model weights, unexplained large application files or leftover `input.mp4` recordings were found in the project inventory outside generated dependencies/caches.

`backend/.work/ffmpeg-path.txt` points to a decoder inside a machine-specific installed application. It is excluded and must be replaced by an explicit FFmpeg installation/path on the next machine. Operational absolute paths in the component READMEs/demo commands were made relative. The protected `docs/api-decisions.md:29` and historical `frontend/VALIDATION.md` still mention the original workspace path; these are historical references, not runtime dependencies. They were preserved as history.

The excluded Word file and RAR archive are not part of the reviewed commit set; their embedded contents were not audited. The loose note is a duplicate planning fragment with relative links that do not resolve at the root; it stays local. No files were uploaded. The separately stored TTS handoff and its ZIP/checkpoint were not inspected, extracted, executed or modified. A scan is evidence, not a guarantee against every possible secret format; review the actual staged diff under the next authorization.

## E. Reproducibility

Follow [SETUP.md](SETUP.md) from a fresh checkout. Detailed settings are in the [root README](../README.md). The tested host uses Python 3.14.6, Node 22.18.0, npm 10.9.3, Edge and FFmpeg 4.0 with H.264 decoding. FFmpeg and browser hardware/permissions remain machine-specific prerequisites; the old decoder path is not portable. `python` is available here; the optional `py` launcher is not.

The original backend venv has `include-system-site-packages = true` and inherits Anaconda packages. It must not be copied to a new computer or used as a full dependency freeze. Fresh setup creates a normal isolated venv. The new constraints contain only the relevant runtime/test dependency closure. They pin versions, not wheel hashes or operating-system components; they are a Windows/Python 3.14.6 snapshot, not a universal cross-platform lock. The existing frontend lockfile is retained unchanged.

Clean-install verification uses an ignored separate copy. Restricted network access initially prevented pip from finding distributions and caused npm's `Exit handler never called!` error. With network access, the unconstrained pip attempt still failed to resolve Pillow on that attempt; the constrained retry is recorded below. The online npm attempt ended with `EIDLETIMEOUT` for `registry.npmjs.org:443`. A clean `npm.cmd ci --offline --no-audit --cache <existing-project-cache>` then installed 200 locked packages successfully in the verification copy. Its typecheck, lint, normal build and demo build all passed. This proves cache-backed locked installation; a complete uncached npm download was not verified. A new machine needs registry access or a separately preserved npm cache.

There are no default API credentials, real-model downloads or hidden external services. Backend environment files are not auto-loaded. The demo is mock-only and local; GitHub repository creation will not deploy it.

## F. Initial repository-preparation validation (historical)

| Check | Result |
| --- | --- |
| Existing backend: `python -m pytest -q --basetemp=.work/pytest-git-prep-original` | **77 passed**, one Starlette/httpx TestClient deprecation warning. |
| Existing backend: `python -m pip check` | Passed; this alone does not establish isolation. |
| Existing frontend: `npm.cmd run typecheck` | Passed. |
| Existing frontend: `npm.cmd run lint` | Passed with zero ESLint warnings. |
| Existing frontend: `npm.cmd run build` | Passed. |
| Existing frontend: `npm.cmd run build:demo` | Passed. |
| Existing frontend: `npm.cmd run test:e2e` | **47 passed, 1 failed** out of 48. Mobile `tests/live.spec.ts:51` observed the second track still `live` immediately after navigation, instead of `ended`. |
| Existing frontend: `npm.cmd run test:demo -- --output=.work/playwright-demo` | **53 passed, 1 failed** out of 54. Desktop `tests/foundation.spec.ts:38` timed out waiting for heading focus after browser Back to `/assistant`. |
| Isolated frontend: locked `npm.cmd ci` using offline cache | Passed, 200 packages installed. |
| Isolated frontend: typecheck, lint, build, build:demo | All passed. |
| Isolated backend: constrained installation and `pip check` | Passed; system and user site packages disabled. |
| Isolated backend: pytest after creating the scratch parent | **77 passed**, one TestClient deprecation warning. |
| Isolated backend + rebuilt demo smoke check | Passed for `/`, SPA `/assistant`, disabled `/docs` and mock-only health using the allowed loopback host. |
| Documentation / preservation review | 24 PowerShell blocks parsed, relative Markdown links resolved, required assets/examples retained, protected-document and implementation hashes unchanged. |

The first full browser run completed all assertions but stalled while stopping its spawned Vite/Uvicorn servers under the restricted environment. Only those identified test server processes were terminated to let the runner exit. npm reported a deprecation notice for the existing pinned ESLint 9.39.1; browser tooling emitted `NO_COLOR`/`FORCE_COLOR` warnings. Dependency upgrades are outside this preparation task. No application or test code was changed to suppress failures.

The constrained clean backend install completed successfully using the declared requirements and all 25 version constraints. `pip check` passed with `include-system-site-packages = false` and user site packages disabled. Its first pytest run exposed a setup-guide omission: `.work/` did not exist, resulting in 41 passes and 36 fixture-setup errors (`FileNotFoundError`). The guides now create that directory before selecting a unique `--basetemp`. The corrected clean run passed **all 77 tests**, with the same single TestClient deprecation warning. No implementation changes were needed.

The failed mobile camera test was repeated with `npm.cmd run test:e2e -- --project=mobile --grep 'camera windows yield' --repeat-each=3 --output=.work/playwright-retry`: **1 passed, 2 failed**. Both new failures timed out at `tests/live.spec.ts:44` waiting 20 seconds for the stable mock label. These are additional intermittent failures, not a passing replacement for the original full run. Their root cause was not established during repository preparation. Failure evidence remains in ignored `frontend/test-results/` and `frontend/.work/playwright-retry/`.

The single-origin demo completed **53 passing checks and one failure**. The failing desktop route test expected focus on the assistant heading after browser Back; it remained inactive beyond the 5-second assertion timeout. Mobile and narrow versions passed. Evidence is retained in ignored `frontend/.work/playwright-demo/`. A Windows asyncio `ConnectionResetError` (`WinError 10054`) was also logged during that run. These observations remain unresolved; no passing result from historical reports is substituted for the current failures. The demo run shut down its own server normally.

## G. Next Git step — commands for later authorization only

No commands in this section were executed. After authorizing the initial commit/push, create an **empty private** GitHub repository named `Noor-AI-SIC` in your account using GitHub's website. Do not initialize that remote with a README, license or ignore file; those would create a separate initial history. Replace `YOUR-ACCOUNT` with the actual owner below.

From the project root, initialize and review before staging:

```powershell
git init -b main
git status --short --ignored
git add .
git diff --cached --stat
git diff --cached --check
git diff --cached
```

Review the actual staged contents against sections C and D. Do not use `git add -f` for excluded files. Then, after that review:

```powershell
git commit -m "Initial Noor AI mock application and reproducible setup"
git remote add origin https://github.com/YOUR-ACCOUNT/Noor-AI-SIC.git
git remote -v
git push -u origin main
```

If Git asks for author identity, configure your own name/email locally rather than overwriting existing global settings. Authenticate through your normal GitHub credential flow, never a token embedded in the remote URL. If a repository or remote already exists when work resumes, reinspect instead of rerunning initialization or replacing it. Do not force-push over an existing history.

## H. Browser regression follow-up — November 22, 2026

This follow-up was separately authorized after the initial audit. It changes only [capture.ts](../frontend/src/media/capture.ts), [live.spec.ts](../frontend/tests/live.spec.ts), [foundation.spec.ts](../frontend/tests/foundation.spec.ts) and this validation document. The API, adapters, Arabic RTL, styles, router/focus implementation, model-owner artifacts and protected documents remain unchanged.

### Causes established from traces and instrumented reproduction

1. **Actual recording defect:** the 1.5-second sign-clip timer started when `MediaRecorder.start()` was called, before asynchronous encoder startup. In an instrumented failure, `start()` was called at 2212 ms, `stop()` at 3724 ms, the native `start` event arrived at 3726 ms and `dataavailable` contained zero bytes. The saved failing traces also contained the empty-recording error and no `/api/sign/recognize` requests. Recognition stabilization never ran; increasing the label assertion timeout would not fix this.
2. **Cleanup assertion race:** Playwright's link click finished before React Router's concurrent route transition committed and before the outgoing component's effect cleanup. Reading `readyState` immediately after the click could therefore observe the still-mounted camera's live track. The component already aborts the job and stops tracks on unmount; it also releases streams whose permission request resolves after cancellation. The tests now wait for the destination heading and poll actual track state. Stop-button checks still directly verify ended tracks.
3. **Back/focus assertion race:** the test clicked Home and immediately traversed Back. Instrumentation reproduced a Home click at 1370 ms followed by `popstate` back to `/assistant` at 1403 ms while the assistant heading was still mounted. There was no Home render or focus call between them. React Router schedules transitions; the intermediate navigation could be superseded before commit. The application saw no committed pathname change, so its route-focus effect correctly did not run. Waiting for Home's heading and focus before Back exercises the intended completed-navigation behavior. Forward navigation and heading focus are now checked too; first-load skip-link behavior is preserved.

An instrumented pre-fix diagnostic run reproduced these causes: **9 passed, 3 failed** (two empty clips and one Back-focus race). Its scripts, traces and outputs are preserved under ignored `frontend/.work/regression/`.

### Corrections and lifecycle coverage

The recorder now starts its existing clip-duration timer on the native `start` event. A separate 5-second startup deadline returns an explicit recoverable error if the encoder never starts. This is a maximum startup bound, not a sleep or a retry. The 1.5-second sign window, 8-second microphone duration, 1-second sign cadence, two-consecutive-result stabilization and 50-second request budget are unchanged. Completion, error and abort remove timers, handlers and abort/finish listeners, so late events cannot restart canceled timers or publish a discarded recording.

Three new regression cases run at all three viewport sizes:

- A controlled recorder and Playwright's virtual clock verify delayed startup, the full recording window, cancellation of late events and startup failure recovery without wall-clock sleeps. Native recorder/API coverage remains in the existing live tests.
- Deferred camera permissions are released after Stop and after navigation/unmount; a deferred microphone permission is also released after unmount. Every acquired track must end.
- A real sign response is held during JSON parsing and delivered after Stop. The existing abort check discards it, camera preview stays live when only analysis stops, and a restarted job needs two fresh matching predictions before displaying a stable result. Stopping the camera then ends its track. Previously completed results remain available; canceled work cannot publish a new result.

Microphone tests now wait for the native recorder and a measurable signal from Chromium's fake microphone instead of sleeping 1100/500 ms. An intermediate attempt that waited only for encoded bytes exposed the fake device's initial silence (the backend correctly returned `needs_clarification`); the intermediate focused run was **6 passed, 1 failed**. The next helper sampled the signal only at assertion polling intervals and could miss the fake device's brief tone. The interrupted run's saved last-run file and error contexts identify three microphone-helper failures; no final console summary was recovered after resumption. The final helper samples on animation frames and retains the first detected signal, then disconnects/closes its test-only audio probe. No production microphone or backend behavior was changed for these test conditions, and no assertion timeout was increased.

### Final verification

Recovery inspected the saved JSON reports in `frontend/.work/regression/`: `resumed-normal.json` records 57 passed, `resumed-demo.json` records 63 passed, and `repeat-normal.json` / `repeat-demo.json` each record 36 passed. All four reports record zero unexpected, flaky or skipped tests. These are recovered November 22 results, not new November 29 runs. The three additional lifecycle tests at three viewports explain the increase from 48/54 to 57/63 checks. The earlier failures above remain historical evidence.

## I. Recovery verification - November 29, 2026

Compared the current source against the saved pre-regression restore copy and hash baselines. The regression changes span `frontend/src/media/capture.ts`, `frontend/tests/live.spec.ts`, `frontend/tests/foundation.spec.ts` and this document. The most recent microphone helper change is in `live.spec.ts`; the overall recovery is not limited to two files. The changes fix one actual encoder-startup defect and genuine synchronization races, retaining end-state assertions and native recorder/API coverage. No focus implementation change or weakened assertion is needed.

This recovery changes only this validation document among source/documentation files. Build outputs and test scratch artifacts are regenerated under ignored directories. No packages are installed, application source is changed, or Git commands are performed.

| Fresh check | Result |
| --- | --- |
| Backend `pytest -q` with a unique `.work/pytest-final-*` basetemp | 77 passed in 12.32 seconds; one existing Starlette/httpx TestClient deprecation warning. |
| Frontend typecheck | Passed. |
| ESLint with zero warnings allowed | Passed. |
| Production build | Passed, Vite 7.3.7. |
| Single-origin demo build | Passed, Vite 7.3.7. |
| Normal Playwright suite | 57 passed, exit 0, 5.2 minutes including assisted server cleanup. No failed, skipped or retried checks. |
| Demo Playwright suite | 63 passed, exit 0, 5.1 minutes including assisted server cleanup. No failed, skipped or retried checks. |

Each browser suite ran once with a six-minute global timeout; no new repetitions or retries were used. Commands were `npm.cmd run test:e2e -- --output=.work/final-normal-20261129 --global-timeout=360000` and `npm.cmd run test:demo -- --output=.work/final-demo-20261129 --global-timeout=360000`. Both saved last-run records report passed with no failed tests. Browser coverage uses synthetic devices, real MediaRecorder and local HTTP, not physical-device or real-model validation. Camera/microphone cleanup, late permissions, stale-response suppression, fresh prediction stabilization, Back/Forward focus, keyboard navigation, RTL layout, uploads, mock playback and assistant partial/error results passed across all three viewports. Existing tooling emits harmless NO_COLOR/FORCE_COLOR warnings.

At entry, no listener was found on ports 8000, 4173 or 5173. Existing Edge processes and Node PID 17720 could not be attributed to previous test execution because process command-line inspection was denied; none was killed. The normal suite completed all 57 assertions but stalled in server teardown, as in the prior restricted-environment run. Only its identified Vite PID 21000 and Uvicorn PID 21368 were stopped; the runner then exited 0 with 57 passed. The demo likewise completed all 63 assertions but retained its listener beyond the shutdown grace period; stopping its identified Python PID 9332 released the runner, which exited 0. This is a test-process cleanup limitation, not a camera-track cleanup failure. Final port inspection found no listener on 8000, 4173 or 5173.

Ignore-rule enumeration using the already installed `ignore` package reproduces the same 74-file candidate set: no additions or omissions relative to the saved manifest. Source, frontend lockfile, backend requirements/constraints, safe environment examples and the 4,301-byte simulated sign fixture are included. Environments, dependency trees, builds, scratch media, private environment files and checkpoint extensions are excluded. The sibling TTS handoff is outside this root. No private-key, GitHub-token, OpenAI project-key or AWS access-key signature was detected in the candidate set; this is a bounded signature scan, not a guarantee against every possible secret. The four shared API documents and original Word file match the saved SHA-256 baseline. Relative links in README, SETUP and this document resolve.

README and SETUP preserve isolated venv creation, constrained backend installation, `npm.cmd ci`, explicit FFmpeg setup and sequential test/demo commands. The current backend venv inherits system packages; a new clone must use the documented normal isolated venv. The earlier isolated restore passed; a fresh uncached online restore was not repeated in this recovery.

## J. Separate TTS package assessment - November 29, 2026

The external `Noor-AI-TTS-Handoff/drive-download-20261120T161754Z-1-001.zip` is 1,928,188,229 bytes. Its 18 archive entries passed path checks for traversal, absolute paths, alternate separators/streams, duplicate case-insensitive names and symlinks. It contains the inference source, README, requirements, checksums, model/config/vocabulary, four reference WAVs with provenance and four sample WAVs with an index. The checkpoint is 2,079,317,474 bytes. A bundled Python bytecode cache is not needed and would be omitted from extraction.

Checkpoint SHA-256 was calculated by streaming the complete ZIP entry, without extracting or loading it:

```text
checksums.txt: 35ab19db6bc361e8a65980e95bab94e58fbc12520b75699167b2bacd60a6ee4e
actual:       35ab19db6bc361e8a65980e95bab94e58fbc12520b75699167b2bacd60a6ee4e
```

The match passes package integrity verification. The README's different hash is stale; Khuzama designated `checksums.txt` authoritative. Hash matching does not establish inference correctness.

**Runtime blocked:** creating `C:\Users\user\Noor-AI-TTS-Handoff\review-extracted-20261129` failed with `PermissionError: [WinError 5] Access is denied`. No alternative extraction location was used. No handoff files, environment, installed dependencies or newly synthesized WAV were created. Direct package-index metadata requests also failed with WinError 10013 (socket access forbidden). No installation or model execution was attempted after the extraction blocker.

Resource inspection found Python 3.14.6 (Anaconda), Intel i7-7820HQ, approximately 7.88 GiB total RAM and 1.00 GiB available during browser testing, and about 218 GiB free disk space. Display enumeration returned Intel HD Graphics 630; no supported NVIDIA GPU was established. A registered Microsoft Store Python 3.11 executable exists but launching it was access-denied. CPU inference is the candidate; adequate free-memory headroom and dependency installation remain prerequisites, not proven capabilities.

The source parses without execution. Import requires NumPy and Torch; construction imports Coqui, loads local checkpoint/config/vocabulary, moves to the selected device and computes conditioning from all `ref_*.wav` files. A `latents.pt` fallback is unnecessary when those references work. `synthesize(text, emotion="calm", alert=False)` returns a float32 waveform and nominal 24,000 Hz, not WAV bytes. It uses Arabic inference and text splitting. Disable alerts explicitly to avoid automatic warning tones. Missing files, invalid emotions and inference errors propagate as exceptions. Blank/oversized input and finite/nonempty waveform checks remain the integration boundary's responsibility. Training-only `/content/...` paths remain in config; their irrelevance to the selected inference loader must be confirmed in runtime. No automatic checkpoint download appears in the wrapper, but dependency internals were not executed.

All eight supplied WAV files have structurally complete mono PCM16 data. Existing samples are 24 kHz and 3.477-5.429 seconds; references are 22.05 kHz and 2.46-3.18 seconds. These are Khuzama's existing outputs, not a successful local synthesis, listening assessment or measured model evaluation. No local initialization time, synthesis time, inference memory peak or generated duration exists.

Declared pins: coqui-tts 0.28.0, coqui-tts-trainer 0.4.0, torch 2.14.1, torchaudio 2.11.0, torchcodec 0.17.0, transformers 5.22.1, tokenizers 0.23.3, numpy 2.4.6, soundfile 0.14.0, librosa 0.11.0 and huggingface-hub 1.33.0. Official [Coqui installation guidance](https://coqui-tts.readthedocs.io/en/latest/installation.html) covers Python >=3.10,<3.15, so Python 3.14 is not categorically unsupported. Official [TorchAudio guidance](https://docs.pytorch.org/audio/stable/installation.html) says 2.11 supports PyTorch 2.11 and newer; differing version numbers alone are not proof of incompatibility. Exact Windows wheels, transitive resolution, TorchCodec/FFmpeg support and this checkpoint remain unverified. The README's reported Colab Python 3.13 environment is not a Windows validation result.

**Integration recommendation, not implemented:** retain public `POST /api/speech/synthesize` JSON and binary `audio/wav` contract. Load one model, wrap the tuple return as validated PCM16 WAV bytes, fix emotion to calm and alerts off, map failures through the existing application errors, and mark execution as model only after successful readiness. Benchmark before changing the 20-second synthesis budget. The existing 1,000-character API input cap also needs checking against tokenizer/text-splitting behavior.

The audio-limit conflict is reproduced through `Calls.run`: a structurally valid 10-second PCM16 WAV passes; an 11-second WAV returns HTTP error metadata 500/`INVALID_MODEL_OUTPUT`. `Calls.run(..., bytes, ...)` uses `media.pcm_frames`, which hardcodes STT's 10-second maximum. The smallest safe correction is an explicit duration policy in the shared PCM validator: retain the 10-second default for uploaded STT/assistant audio and pass a separately bounded TTS output maximum, with byte-size, PCM format, nonempty and complete-frame validation preserved. Validate finite waveform values before encoding. Do not globally lift STT limits or truncate generated speech. Add boundary tests for valid TTS over 10 seconds, the selected TTS cap, malformed output and unchanged STT rejection. No public field rename is required; choose the TTS cap from the controlled benchmark.

Next prerequisites: make the handoff directory writable in the execution workspace, allow package-index access, establish sufficient free memory, then install into a separate TTS venv and run the single requested Arabic synthesis with downloads disabled. Ask Khuzama to reconcile the README checksum, provide a reproducible dependency/runtime record and evaluation evidence, and confirm reference-audio use permissions noted in her README. Real FastAPI integration remains a separate milestone after runtime success; the mock application stays unchanged.
