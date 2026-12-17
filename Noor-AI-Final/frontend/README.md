# Noor AI frontend · Phase 2, Stage A

The Arabic RTL React application uses the existing FastAPI REST endpoints. Set `NOOR_MODE=mock` on the backend for Stage A. Each result carries its server-reported execution mode.

## Run locally

Start the [backend](../backend/README.md) in one PowerShell terminal. Open another terminal in the frontend directory. Use Node 22.12+ within the 22.x line or Node 24+. On a fresh setup with the checked-in lockfile, run `npm.cmd ci` once. The existing workspace has its dependencies installed.

```powershell
# From the repository root
Set-Location .\frontend
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. The API defaults to `http://127.0.0.1:8000`. To use another local origin, set `VITE_API_BASE_URL` before starting Vite or building the app. See [.env.example](.env.example). Vite uses its runner config loader so a Windows workspace can build without enumerating the parent user directory.

## Try the workflows

- In the assistant, enter **شو قدامي؟** and submit. Attach a JPG or PNG and submit again to get a labeled mock scene description. A separate button requests audio. The mock returns a short tone.
- On the text-to-sign page, submit **تلفزيون** to see the simulated clip. Add a second, unsupported word to exercise partial coverage.
- On the sign-to-text page, choose a short H.264 MP4, or use the [simulated demo card](../backend/assets/demo.mp4). The returned Arabic label is part of an isolated ASL fixture.
- Start the sign camera to preview, then start recognition. The browser records an independent 1.5-second H.264/MP4 window, waits for its response and pauses one second before recording again. Hold one isolated ASL sign steady for two matching predictions. Unsupported recorders can use the MP4 upload.
- Start the assistant camera for a single JPEG snapshot or up to six automatic snapshots, separated by at least four seconds after each response. Stop analysis to keep previewing or stop the camera to release it.
- Start the microphone, then stop to send, or let the eight-second limit finish the recording. The browser checks recorder support and decodes the actual audio before converting it to mono 16 kHz PCM16 WAV. An active camera contributes a snapshot, otherwise the selected image is attached. Typed requests and WAV/image uploads remain available after capture stops.
- Use localhost or HTTPS and grant browser device access. Stop or navigate away to release tracks and cancel pending client work. Live requests have a 50-second deadline and media is kept in memory on the client.

## Validation

```powershell
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run build
npm.cmd run test:e2e
```

Build before running Playwright. Tests use a production preview on port 4173, the mock backend on port 8000 and installed Microsoft Edge. Set `PLAYWRIGHT_CHANNEL` to `chrome` to use installed Chrome. To reuse a preview you have already started for this project, set `NOOR_REUSE_PREVIEW=1`. [VALIDATION.md](VALIDATION.md) documents validation history.

For the current restore procedure and rerun results, see [SETUP.md](../docs/SETUP.md) and [Git readiness](../docs/GIT-READINESS.md).

## Source layout

| Path | Responsibility |
| --- | --- |
| `index.html` | Arabic document language, RTL and viewport |
| `src/main.tsx` | React root, BrowserRouter, locally bundled font imports |
| `src/app/App.tsx` | Four routes, fallback route, landmarks, route titles/focus |
| `src/app/navigation.ts` | Shared route labels and typed paths |
| `src/pages/` | Home, three interactive workflows, not-found recovery |
| `src/components/` | Button, Navigation, SiteHeader, SiteFooter, PageContainer, FeatureCard, StatusMessage, FeaturePageShell |
| `src/styles/tokens.css` | Approved palette, semantic colors, typography, spacing |
| `src/styles/global.css` | Tailwind integration, RTL layout, shared styles, focus/reflow/reduced motion |
| `src/api/` | Typed API client, envelope and domain validators, request cancellation and configuration |
| `tests/foundation.spec.ts` | RTL layout, keyboard navigation and reflow checks |
| `vite.config.ts`, `tsconfig.json`, `eslint.config.js` | Vite, TypeScript and lint configuration |
| `playwright.config.ts` | Desktop 1440px, mobile 390px, narrow 320px checks |

No empty feature/hooks/lib/assets/public directories were created. Add feature folders when actual workflow logic exists, and hooks/helpers when they have real callers. Font assets are bundled from the two Fontsource packages; no Google Fonts/CDN call is added. Retain the font package license notices when distributing font assets.

## Routes

| URL | Arabic page |
| --- | --- |
| `/` | الرئيسية: مساحة أقرب للتواصل |
| `/sign-to-text` | الإشارة إلى نص |
| `/text-to-sign` | النص إلى إشارات |
| `/assistant` | المساعد الصوتي والبصري |

Home is the feature hub. There is no dashboard, login or Sound Guardian link. The wildcard route provides a visible recovery link. `BrowserRouter` requires an eventual production host to serve `index.html` for these URLs; no hosting/deployment configuration is part of this milestone.

## Tokens and typography

| Role | Value |
| --- | --- |
| Primary / hover / pressed | `#114B5F` / `#0D3E50` / `#092F3D` |
| Secondary / accent | `#117C77` / `#F4C95D` |
| Background / surface | `#E7F5F1` / `#FFFFFF` |
| Text / secondary text | `#172B36` / `#50636B` |
| Border / focus | `#6B7D86` / `#005FCC` |
| Success / background | `#166534` / `#F0FDF4` |
| Warning / background | `#854D0E` / `#FFFBEB` |
| Error / background | `#B91C1C` / `#FEF2F2` |

Noto Sans Arabic for Arabic; Noto Sans for Latin; Tahoma/Arial/system fallbacks. Regular, semibold and bold, with Arabic/Latin subsets only. Sizes use rem: 14/16/18/24/32px at the default browser size. Spacing: 4/8/12/16/24/32/48px equivalents. Control minimum height: 48px; radii: 8/12px. Accent is used with dark text, never white text. Text sizes remain user-scalable.

Contrast correction: secondary teal on mint measures about 4.49:1, below the 4.5:1 threshold for normal text. The eyebrow therefore uses primary teal. Secondary teal is reserved for white surfaces (about 5.03:1). The approved token values are unchanged.

## Accessibility behavior

- First Tab stop is the skip link. Header, navigation, main and footer use semantic elements. Each route has one h1 and a unique title.
- Route changes focus the h1; initial load preserves normal Tab order. Current navigation has an underline and `aria-current`, not color alone.
- Mobile navigation is an inline disclosure (not a modal/menu widget): a labeled button exposes `aria-expanded`/`aria-controls`; Escape closes it and restores toggle focus. Hidden links are not keyboard targets. There is no unnecessary focus trap.
- RTL is document-wide. DOM order is heading, input/workflow, result; layout flows right to left. Latin brand text uses bidi isolation. Media is not mirrored.
- Textual status titles convey state. Static instructions are not live announcements. `StatusMessage` accepts explicit polite/assertive announcements for later changing results.
- Visible focus uses blue plus white separation; controls have minimum heights; layouts wrap rather than clip. Reduced motion and forced-colors focus rules are included.
- Desktop displays three feature cards and two workflow columns; below 1024px navigation uses a disclosure and feature cards stack; below 768px workflow panels stack.

Playwright covers keyboard focus, navigation and reflow. The integrated webcam passed a preview and snapshot check. Physical microphone and screen-reader testing remain pending. Text results remain visible if audio synthesis fails.


The [live integration tests](tests/integration.spec.ts) submit React forms to the running API. The [API boundary notes](src/api/README.md) explain how JSON, multipart and binary responses reach the pages.
