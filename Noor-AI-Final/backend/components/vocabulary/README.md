# Noor AI — shared sign vocabulary (13 Dec 2026)

Links Mohammed Ali's **recognition classes** (250 ASL glosses, `sign2idx` of his checkpoint) with Eman Sawalha's **retrieval clips**
(203 MP4, `signs_template.json`). Both components stay independently usable; this file is only a bridge.

## `shared_sign_vocabulary.csv` (262 rows, UTF-8 with BOM)
| Column | Meaning |
|---|---|
| `recognition_label`, `recognition_class_id` | Mohammed's class (empty for retrieval-only clips) |
| `english_gloss` | gloss (recognition label, or Eman's sign id for retrieval-only rows) |
| `arabic_display_meaning`, `arabic_source` | Eman's `meaning` field — **not reviewed by a signer** |
| `retrieval_sign_id`, `video_path` | Eman's sign id and clip path inside her package (`backend/videos/…`) |
| `mapping_status` | `verified_name_match` (177: identical gloss strings) · `probable_alias_UNCONFIRMED` (18 clips → 14 classes) · `no_retrieval_clip` (59 classes) · `retrieval_only_no_recognition_class` (8 clips) |
| `known_ambiguity` | merged meanings, duplicate clips, fingerspelled variants |

"verified_name_match" means the two owners use the **same gloss string**; it does not prove that the clip shows the same sign variant the model learned.
Nothing was invented: no Arabic meaning was added where Eman has none, no clip was created, and aliases are marked unconfirmed.

`recognition_arabic_labels_verified_names_only.json` — 177 `label → Arabic` pairs usable as `arabic_map` for the recognition adapter
(only identical-gloss rows; aliases excluded until confirmed).

## Questions both owners must answer
1. Which sign language and variant do the 203 clips show (ASL? from which dictionary/signers)? Mohammed's model is ASL (Google ISLR).
2. Source and licence of each clip (needed before public redistribution).
3. Confirm or reject each of the 18 aliases (e.g. `call`/`phone` → `callonphone`, `he`/`she` → `hesheit`, `father-1_id…` → `dad`).
4. Are `he.mp4`/`she.mp4` and `phone.mp4`/`callonphone.mp4` intentionally identical?
5. Can the 59 classes without a clip (mostly `night` … `sleep`) be given clips (a missing video batch?).
6. Review the Arabic meanings before showing them as recognition results.

Also included: `vocabulary_compatibility_203.csv` (per clip, with the 13 Dec recognition result) and `labels_without_video.json`.
