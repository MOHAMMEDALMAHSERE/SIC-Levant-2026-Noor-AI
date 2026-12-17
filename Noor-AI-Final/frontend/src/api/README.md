# Frontend API boundary

The [draft contract](../../../docs/api-contracts-v0.1.md) defines the public shape. The [backend guide](../../../backend/README.md) describes the runnable mock profiles and owner handoffs.

- `config.ts` selects the API origin from `VITE_API_BASE_URL` and lists the eight paths. Opening a page does not submit a request.
- `contracts.ts` provides TypeScript types. `client.ts` validates the returned envelopes and workflow fields at runtime and passes the request ID with server errors. Each call accepts an optional AbortSignal.
- JSON carries text. FormData carries user-selected files, with the browser setting the multipart boundary. The client checks asset origins before presenting sign playback links.
- Pages render the domain status and explicit mock or mixed execution labels. A clarification and a partial result can both arrive with HTTP 200.
- TTS has its own success path. The client checks the media type, execution/version headers and nonempty payload before the player uses a temporary object URL. The text result stays available on failure.
- `useAction.ts` cancels stale submissions when input changes or a page unmounts. Users can resubmit after an error. Model fixtures live in the backend.
