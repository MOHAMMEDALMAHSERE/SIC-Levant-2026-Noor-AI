# Changelog — Eman Sawalha sign retrieval

## v1.0-integration (13 Dec 2026) — independent fixes, NOT by the owner
Original component: `Sign_Retrieval_Handoff_Final.zip` by Eman Sawalha (SHA-256 22a573fa…06859d2), unchanged except as listed.
Exact diffs: `patches/*.diff`.

| ID | File / function | Change | Verified |
|---|---|---|---|
| E1 | `concepts.py` `extract_concepts()` | article/clitic prefixes (ال، بال، لل، كال، فال، و…) before keywords; single-letter ب/ل/ك/ف only before keywords ≥ 4 letters | 12 Dec + v1.0 tests |
| E2 | `concepts.py` `normalize_arabic()` | one normaliser (hamza, ى→ي, diacritics, tanween, tatweel) with index map | 12 Dec + v1.0 tests |
| E4 | `sign_lookup.py` `extract_missing_units()` | و stripped per word after keyword removal; all occurrences removed | 12 Dec + v1.0 tests |
| E5 | `concepts.py` | regex patterns compiled once (`lru_cache(re.compile)`) | 12 Dec: 120 → 7 ms |
| E6 | `sign_lookup.py` `select_semantic_units()` + new `_top2_batched()` | all candidate windows encoded in one batched call; results identical to per-phrase search | v1.0 tests |
| E6/N3 | `sign_router.py` | input cap `SIGN_LOOKUP_MAX_CHARS` (default 300, was 2000) | v1.0 tests |
| N1 | `sign_router.py` | relative video URLs by default (`/sign-videos/x.mp4`), `SIGN_VIDEO_URL_MODE=absolute` restores old form | v1.0 tests |
| N4 | `sign_router.py` | `mount_sign_videos(app)` helper | v1.0 tests (HTTP 206) |
| E13 | `sign_lookup.py` `get_video_paths()` | SQLite connection closed (`contextlib.closing`) | v1.0 test (file deletable) |
| E14 | `sign_lookup.py` `select_semantic_units()` | `matched_dictionary_phrase` filled | v1.0 test |
| E16 | `sign_lookup.py` | model name/path from `SIGN_EMBED_MODEL`; offline with `HF_HUB_OFFLINE=1`; pinned requirements | v1.0 laptop run |
| E16 | `sign_lookup.py` new `_video_is_valid()` | corrupted/truncated MP4 reported in `missing_videos` instead of returned | v1.0 test |
| E15 | `backend/videos/*.mp4` | remuxed with `-movflags +faststart` (stream copy, no re-encode; video packets byte-identical, all 203 decode) | v1.0 test |

Not changed (owner decisions, see LIMITATIONS.md): function-word keywords (E3), shared phrases (E7), dialect clash بكره (E8),
duplicate clips (E9), `feef` (E10), DB/JSON drift (E11), semantic thresholds (E12), provisional gold labels (E18).
