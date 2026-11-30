# Noor AI — Arabic Text-to-ASL video retrieval

Adapted from Eman Sawalha's retrieval component. WLASL metadata is included; videos are not. Academic use only per WLASL dataset terms: https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed

## Setup (Windows PowerShell)
Extract the project, put the extracted WLASL numeric MP4 files in `videos/` (or pass `--videos "D:\path\videos"`). Do not rename the numeric IDs or remove leading zeros.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dataset.py
.\.venv\Scripts\python.exe main.py
```

`dataset.py` optionally writes the generated signs_template.json and video_inventory.json. Main loads directly from metadata and actual local files. For testing without model or GUI:

```powershell
.\.venv\Scripts\python.exe main.py --exact-only --no-play --text "كتاب تفاحة"
.\.venv\Scripts\python.exe -m unittest test_retrieval
```

The first semantic search downloads the MiniLM model. Exact matching preserves existing Arabic aliases; English glosses are searchable across all locally available classes. Arabic semantic matching against English glosses is experimental; thresholds .85 and .04 are uncalibrated. Existing Arabic phrases and explicit alias mappings need linguistic review. Unknown words are returned, not fabricated. One clip per matched concept is selected deterministically (train, variation 0 preferred); alternatives are returned. Repeated signs remain in sequence. This is isolated ASL retrieval, not grammatical Arabic sign language translation. Original backup/demo and stemming experiment are superseded by the new application and tests. Video quality and semantic accuracy require real-data testing. For recognition evaluation, keep test data separate from training; retrieval here may use any available split.
