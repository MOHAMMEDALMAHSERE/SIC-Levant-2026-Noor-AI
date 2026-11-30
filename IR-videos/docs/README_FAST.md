# Noor-AI — Fast Text-to-ASL Retrieval

Add-on for the existing WLASL project. Requires Python 3.10+ and the existing dataset and Arabic lexicon. It does not change original Python files or copy/delete videos.

## Windows PowerShell

1. Extract the modular patch ZIP into the project root. Keep WLASL_v0.3.json and arabic_lexicon.json under data/, and videos under storage/videos/. Stop the server before replacing files. Rebuild the database after moving videos. Legacy code is not modified. Use an SSD and ensure OneDrive files are available offline.
2. Activate your existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-fast.txt
python -m retrieval.fast_index
```

`storage/fast_data/signs.db` and `storage/fast_data/index_report.json` are created. Check the number of matched videos and any unmapped lexicon entries. Filenames must match WLASL numeric `video_id` values exactly, including leading zeroes. The index accepts a dictionary keyed by English gloss with `meaning`, `phrases`, `aliases`, `canonical_name` or `gloss` fields; the original lexicon file on your machine has not been tested. `signs_template.json` is used only if the Arabic lexicon is missing.

3. Exact-only test (no semantic model loaded):

```powershell
python -X utf8 fast_cli.py --exact-only
```

4. Full retrieval (first model use needs internet if MiniLM isn't cached):

```powershell
python -X utf8 fast_cli.py --warmup
```

5. Web interface and API (one worker):

```powershell
$env:NOOR_WARMUP = '1'
python -m uvicorn api.fast_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 or http://127.0.0.1:8000/docs. To test without the embedding model, use `$env:NOOR_EXACT_ONLY='1'` before starting; use `Remove-Item Env:NOOR_EXACT_ONLY -ErrorAction SilentlyContinue` to re-enable semantic search. Use Ctrl+C to stop the server.

6. Tests and benchmarks:

```powershell
python -m unittest testing.test_fast -v
python -X utf8 -m testing.benchmark_fast --runs 100
python -X utf8 -m testing.benchmark_fast --semantic --runs 100
```

The benchmark reports index startup, first query and repeated cached query latency (p50/p95). It excludes video decoding/network time and is not a comparison with the original implementation.

## API

POST `/api/sign/lookup` with JSON `{"text":"كتاب سيارة تفاحة"}`. The response contains `status`, `normalized_text`, ordered `items`, `missing_units`, `sign_language_id`, and `retrieval_ms`. Each item includes `gloss`, `source_text`, `method`, `score`, `video`, and `alternatives`. Paths are project-relative, not Windows absolute paths. For a browser, use `/media/` plus the returned path (URL-encode each segment). The API is a local standalone demo, not the finalized Noor integration contract. Production deployment needs additional validation/security and a review of WLASL licensing.

## Updating data

Stop running processes, modify your videos/lexicon, and run `python -m retrieval.fast_index` again. Restart the API/CLI to reload indexes and clear result caches. Embeddings are keyed by model identifier and indexed phrases; delete `storage/fast_data/embeddings_*.npy` if the model revision changes or a full rebuild is wanted. Base model is not pinned to a revision. Database stores paths only. Keep original files unchanged.

## Video playback

The HTML uses two video elements and preloads the next sign; browser preload is a hint rather than a guarantee. MP4 alone does not guarantee browser decoding. If a particular video fails, test an additional converted copy using FFmpeg (do not overwrite your original):

```powershell
ffmpeg -i storage/videos/07068.mp4 -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p -an -movflags +faststart tested_book.mp4
```

Review finger/hand clarity before using converted clips. No bulk conversion is performed.

## Limitations

- This is ordered isolated ASL clip retrieval, not grammatical Arabic Sign Language or ASL translation.
- Semantic matching uses thresholds .85 / .04; these are not calibrated. Exact ambiguous matches are marked missing instead of arbitrarily picking a sign.
- The full dataset, MiniLM inference, browser playback and real-machine latency have not been verified in this environment. Unit tests use synthetic video placeholders; no actual MP4 decoding is tested.
- No need for Redis or a vector database for this vocabulary size. Existing project integration may need an adapter, since this is an additive implementation, not a drop-in replacement of the original modules.
- Add `storage/fast_data/`, `.venv/`, `__pycache__/` to your existing `.gitignore`; avoid uploading dataset clips unless license permits it.
