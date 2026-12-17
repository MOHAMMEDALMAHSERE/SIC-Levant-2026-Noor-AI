# Local production-build demo

This preview runs the compiled React app and the existing FastAPI endpoints at
**http://127.0.0.1:8000**. It is a separate entry point, uses only mock adapters,
and does not start Cloudflare, publish files, change Git, or deploy anything.

## Build, start, stop

The existing installed frontend dependencies, backend virtual environment and
configured FFmpeg are used. No new dependencies or services are required locally.
Stop the development Uvicorn server first if it occupies port 8000. Do not run
the demo and development backend on that port simultaneously.

```powershell
# From the repository root
Set-Location .\frontend
npm.cmd run build:demo
if ($LASTEXITCODE -ne 0) { throw 'Demo build failed' }

Set-Location ..\backend
.\.venv\Scripts\python.exe -m app.demo
```

Open **http://127.0.0.1:8000**. Keep this PowerShell terminal open.
To stop, press **Ctrl+C once in that terminal** and allow in-flight validation
to finish (up to 50 seconds). Do not use `--reload`, multiple workers, `0.0.0.0`,
or Vite's development server for sharing. The module fixes its bind address,
port and single-process settings; no environment switch is needed.

Rebuild after frontend changes and restart after backend changes. The demo is
not a development server. `dist-demo/` is independent of the existing `dist/`.

## What the separate mode changes

| Files | Change |
| --- | --- |
| `frontend/vite.demo.config.ts`, `frontend/package.json` | Adds `build:demo` with a separate `dist-demo/` output and `test:demo`. No `.env` loading, `public/` copying or source maps. |
| `frontend/src/api/config.ts` | Demo builds use relative `/api` URLs. Existing builds and Vite development keep their previous API base URL behavior. |
| `frontend/src/api/client.ts` | Resolves recorded sign assets against the current origin in demo mode; includes same-origin cookies for the future email login; adds an 85-second demo fetch deadline. Existing live-capture 50-second deadlines remain. |
| `frontend/.gitignore`, `frontend/eslint.config.js` | Excludes generated `dist-demo/` output. No Git operations are involved. |
| `frontend/tsconfig.json` | Includes both demo configuration files in the existing typecheck. |
| `backend/app/demo.py` | Adds the loopback server, fixed mock settings, restricted build-file responses, SPA route handling and demo security boundaries. |
| `backend/app/main.py` | Adds an optional docs switch to the existing factory; the default development behavior is unchanged. |
| `backend/app/config.py`, `backend/app/transport.py` | Adds an optional total upload deadline; enabled at 30 seconds only by the demo. |
| `backend/tests/test_demo.py` | Adds demo security, routing, mock workflows, upload deadlines, cleanup and inference-capacity regression tests. |
| `frontend/playwright.demo.config.ts`, `frontend/tests/demo.spec.ts` | Tests the compiled app directly through FastAPI, same-origin cookies, playback and blocked paths. Demo traces are disabled. |
| `frontend/playwright.config.ts`, `frontend/tests/foundation.spec.ts` | Keeps demo-only tests out of the normal suite; lets route tests use either configured local origin. |
| `backend/DEMO.md` | This local runbook and validation report. Shared API documents and the Word document are untouched. |

Only compiled `index.html`, hashed JS/CSS/font assets and the existing fixed
`/media/signs/demo.mp4` fixture are served. There is no directory mount or file
listing. Unexpected build files, links/junctions, source maps and incomplete
builds cause startup to fail. API misses, docs routes, dotfiles, nested unknown
paths and file-like paths return errors rather than the SPA. The four current
React routes support direct navigation and refresh. Unknown simple page URLs
show React's not-found screen with HTTP 404.

`/docs`, `/redoc`, `/openapi.json` and the Swagger callback are unavailable.
All eight existing `/api` endpoints and the recorded sign fixture are preserved.
The demo forces `mock` and fixed limits regardless of valid `NOOR_MODE` or limit
overrides. It loads no real model adapters. Existing invalid environment values
can still cause the imported development factory to fail closed at startup.

## Upload, timeout and abuse review

| Boundary | Demo behavior |
| --- | --- |
| Upload byte limits | MP4 20 MiB; WAV 10 MiB; JPG/PNG 5 MiB. Multipart envelopes have 1 MiB additional overhead; assistant permits WAV plus image. JSON is capped at 64 KiB. Declared and streamed sizes are checked before parsing. |
| Video validation | Existing H.264/MP4 decoding through FFmpeg, at most 5 seconds, 600 frames, maximum dimension 1920 and decoder pixel cap 2,073,600. Decode timeout 15 seconds; subprocess protocols restricted to local files. |
| Audio validation | Existing PCM16 WAV, mono/stereo, 8–48 kHz, at most 10 seconds, actual frame-length checks. Browser recording conversion is unchanged. |
| Image validation | Existing JPEG/PNG decode/verify, no animation, maximum dimension 4096 and 12 million pixels. MIME, extension and actual format must agree. |
| Parsing | Maximum two files, five text fields, 4 KiB text parts; unknown/duplicate fields rejected. Multipart file spooling stays in memory. |
| Request lifetime | 30-second total body receive deadline, including slow chunked sends. Existing inference budgets: 15 seconds, synthesis 20 seconds, assistant 45 seconds. |
| Capacity | One upload/processing slot and one inference worker; timed-out inference retains capacity until the worker finishes. Uvicorn caps concurrency at 16; keep-alive is 5 seconds. |
| Rate limit | Global 60 modifying requests per rolling minute, across all visitors; excess returns 429. It resets on restart and does not identify visitors by spoofable forwarded IP headers. |
| CORS / origin | No allowed cross-origin browser clients in demo mode. Modifying browser requests must match their Host/Origin, and cross-site requests are rejected. Allowed hosts are loopback names and `*.trycloudflare.com`; forwarded headers are ignored. These checks are not authentication. |
| Response privacy | `Cache-Control: no-store`, no referrers, no indexing, no framing, MIME sniffing disabled. CSP limits network activity to the same origin; camera/microphone remain available to that origin. |
| Logs | No HTTP access log, body/media/cookie logging or raw unhandled exception text in demo requests. Uvicorn can still print generic lifecycle/capacity warnings. |

The request budgets are appropriate for a few cooperating teammates. They are
not comprehensive denial-of-service protection: a visitor can consume the
global budget, download static assets repeatedly or occupy capacity temporarily.
Keep this temporary and supervised. Mock scenario headers remain available for
the existing deterministic test workflows; they cannot enable real adapters.

## Media privacy and source visibility

There is no media database, upload archive, analytics or application request
history. Images and audio are processed in memory. **Video validation still
creates a request-scoped `backend/.work/<temporary-directory>/input.mp4`** for
the existing seekable FFmpeg validation path. It is removed after success or
failure when that worker exits, including after a request deadline. Cleanup is
tested. This is transient disk use, not a promise that media never touches disk.

A forced kill, power loss or OS failure can leave a temporary MP4; check for
leftovers before and after sharing, with the preview stopped:

```powershell
# From the repository root
Get-ChildItem .\backend\.work -Recurse -File -Filter input.mp4
```

Do not send sensitive recordings. If an absolute zero-disk-media guarantee is
required, this existing video decoder path must be replaced before sharing.
OS swap, browser memory, browser permissions and Cloudflare processing are also
outside the application's retention controls. The compiled frontend JavaScript
and CSS must be downloadable by authenticated visitors and can be inspected;
the original TS/TSX/Python, environment files, private documents and source maps
are not served. Never put secrets in frontend code or frontend environment values.

## Future email-restricted sharing — not started

The origin to expose later is **http://127.0.0.1:8000**, not port 5173 or 4173.
Cloudflare added protected Quick Tunnels in October 2026. Its documented
`--allowed-mail` option requires an email one-time PIN and accepts repeated
flags for specific addresses. See the [official instructions](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
and [release announcement](https://developers.cloudflare.com/changelog/post/2026-10-02-protected-quick-tunnels/).

No `cloudflared` command was found on PATH during preparation; nothing was
installed or started. Before separately authorizing sharing, use a current
client and confirm `cloudflared tunnel --help` lists `--allowed-mail`. Use
individual teammate addresses rather than a domain wildcard. Never fall back
to an unrestricted tunnel. The local app has no email login of its own.

When the protected tunnel is later authorized, verify in a signed-out browser
that the home page, `/api/health`, compiled assets and `/media/signs/demo.mp4`
all require authentication, that an unlisted email cannot enter, and that a
listed teammate can complete the camera/upload workflow over HTTPS. Test an
expired login as well. Only then share the URL. Cloudflare edge authentication,
TLS, session expiry and actual remote hardware have not been verified locally.
The HTTPS hostname changes each run and browser device permissions are tied to
that hostname. Stop the tunnel before stopping the preview when sharing ends.

## Repeat validation

```powershell
# From the repository root
Set-Location .\backend
New-Item -ItemType Directory -Path .work -Force | Out-Null
$pytestTemp = '.work/pytest-' + [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m pytest -q --basetemp=$pytestTemp
if ($LASTEXITCODE -ne 0) { throw 'Backend tests failed' }

Set-Location ..\frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build:demo
npm.cmd run test:demo
```

The browser suite uses installed Microsoft Edge and synthetic camera/microphone
devices. It starts the local demo if port 8000 is free. If the demo is already
running in a separate terminal, set `$env:NOOR_REUSE_DEMO='1'` in the test
terminal first, then remove it with `Remove-Item Env:NOOR_REUSE_DEMO` afterward.
That setting is only for tests. On Windows, manually stop any test-managed
preview left running after Playwright exits; the regular terminal start plus
reuse option gives a direct Ctrl+C shutdown path.

The ordinary development commands remain `npm.cmd run dev` in `frontend/`
and `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`
in `backend/`. Their two-server ports, CORS allowlist and API configuration are
unchanged. `npm.cmd run build`, `preview` and `test:e2e` keep their original roles.

## Verified on 2026-11-14

| Check | Result |
| --- | --- |
| Existing backend baseline before changes | 42 passed |
| Complete backend suite after changes | 77 passed; one existing Starlette/httpx deprecation warning |
| Frontend typecheck (including both demo configs) | Passed |
| Frontend lint | Passed with zero lint warnings |
| `build:demo` and ordinary `build` | Both passed; separate outputs preserved |
| Full single-origin demo browser suite | 54 passed across 1440, 390 and 320 pixel widths in Microsoft Edge |
| Original two-server foundation + integration regression | 24 passed using Vite preview on 4173 and ordinary `app.main:app` on 8000 |
| Browser-to-FastAPI flows | Sign MP4 upload and synthetic camera windows, PNG/JPEG analysis, WAV upload, recorded microphone + camera assistant, grounded mock response, WAV playback and sign MP4 playback passed |
| Recovery | Permission denial, unsupported codecs, malformed media, interrupted requests, track release on stop/navigation, and six bounded automatic snapshots passed |
| Origin and session behavior | Browser API/media requests stayed same-origin; a synthetic HttpOnly cookie reached FastAPI. This does not verify Cloudflare login. |
| Build exposure audit | 15 compiled HTML/JS/CSS/font files, no source maps, no hardcoded API origin or Vite development client |
| Network binding | Observed `127.0.0.1:8000` listener only for the demo |
| Media cleanup | No retained `input.mp4` files after verification |
| Protected documents | SHA-256 hashes of the original Word file and all files in `docs/` matched the pre-change values |
| Final process state | Verification servers stopped; no listener remained on 8000, 4173 or 5173. No tunnel was started. |

An initial new playback assertion checked metadata before initiating playback;
the test was corrected to play the clip. The final full demo rerun passed all
54 cases. No product change was needed for that test correction. Physical
microphone/camera hardware, other browser engines and Cloudflare's remote email
gate remain untested in this task.
