# Evaluation Materials

This folder contains the 40-case evaluation set, the Recall@1/2/3 evaluation script, and the recorded CSV/JSON outputs. These materials are separate from the runtime API and are not required for application integration.

To rerun the evaluation from the handoff root after installing `backend/requirements.txt`:

```bash
python evaluation/evaluation_recall_at_k.py
```

The script imports the retrieval implementation from `backend/` and reads `evaluation_cases.json` from this folder. It overwrites the two result files in this folder. The evaluation checks video-path existence; it does not automatically play every video. The 40-case reference labels are provisional and should be reviewed before treating the set as a final benchmark.
