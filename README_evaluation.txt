SIGN LANGUAGE RETRIEVAL + VIDEO RESOLUTION - EVALUATION PACK

FILES
- evaluation_cases.json: 40 labelled Arabic test sentences (10 per category).
- evaluation.py: runs lookup_signs(), calculates retrieval metrics, and checks the returned video paths.

SETUP
1. Copy evaluation_cases.json and evaluation.py into the project folder beside sign_lookup.py.
2. Ensure lookup_signs() returns these fields:
       sign_ids
       video_paths  # list of {"sign_id": ..., "video_path": ...}
       missing_videos  # list of sign IDs (may be empty)
3. Keep the same Python virtual environment and dependencies used by the project.
4. Run from the project folder:
       python evaluation.py

OUTPUTS
The script creates:
- evaluation_results.csv: case-level retrieval results plus resolved video IDs, missing video IDs, and video paths.
- evaluation_summary.json: overall/category metrics, video-resolution metrics, and per-case video paths.

METRICS
- Micro Precision, Recall, and F1-score over predicted Sign IDs.
- Exact-match accuracy per sentence.
- Per-category retrieval metrics.
- Correct-rejection rate for unsupported sentences.
- Mean, median, minimum, and maximum inference time.
- Video resolution rate: predicted Sign IDs with a returned video path whose file exists.
- Number of cases where all predicted videos were found, and number with missing video files.

IMPORTANT VIDEO NOTE
This evaluation checks that lookup_signs() returns a video path for every predicted Sign ID and that the referenced file exists on disk. It does NOT play the video files during evaluation. Playback is a separate test already performed using main.py and video_player.py.

NOTES
- Expected Sign IDs are provisional gold labels. Have the project team verify every intended meaning against the target sign-language vocabulary.
- Do not tune thresholds on this same test set and then report the resulting score as an untouched final test score. Use a separate development set for tuning.
- Recall@K is not included because lookup_signs() returns accepted final Sign IDs rather than a ranked top-K list.
- Inference latency excludes model and phrase-embedding initialization, which happen during import.
- Some dictionary phrases are shared by multiple Sign IDs. Review dictionary_and_evaluation_notes.json before interpreting errors for those aliases.
