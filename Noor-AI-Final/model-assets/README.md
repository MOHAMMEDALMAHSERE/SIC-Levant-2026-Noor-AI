# Noor-AI-Model-Assets

## External model assets and integration fixes

**Nour Al Houda Tabaja, AI Systems Engineer and Integration Lead**, tested the team's models, debugged integration issues and prepared the corrected versions for Noor AI. Each team member retains credit for their original model.

**Restricted Google Drive folder for the corrected versions**  
[Fixed models by Nour Al Houda Tabaja](https://drive.google.com/drive/folders/1WE9JWmDs9vpSw0NeOi1RgqZn-FwXueAb?usp=sharing)

Access is restricted to authorized team members, instructors and evaluators. If prompted, request access using your team or school account. The original model licenses apply. The public branch omits the model weights, MediaPipe task, speech classifier, audio samples and videos. References to bundled assets in the setup instructions describe the full local delivery.

Large model files that are **not** inside `Noor-AI-SIC-Final-Integrated.zip` (size and licence).
`SETUP_NOOR` copied them here from the original project folder and wrote `SHA256SUMS.txt`.

| File | Owner / model | Size | SHA-256 starts with | Where the app expects it |
| --- | --- | --- | --- | --- |
| `vision/mobileclip2_b.ts` | Zahraa – YOLOE open-vocabulary text encoder (MobileCLIP2-B) | 253,794,476 B | `35d7f213e4d75f38` | `backend/components/vision/models/` (SETUP makes a hard link) |
| `tts/model/model.pth` | Khuzama – fine-tuned Arabic XTTS-v2 checkpoint | 2,079,317,474 B | `35ab19db6bc361e8` | any folder; `NOOR_TTS_MODEL_DIR` points to `tts/model` |
| `tts/model/config.json`, `vocab.json` | Khuzama – XTTS config and tokenizer | small | see SHA256SUMS.txt | same folder as `model.pth` |

Already inside the ZIP (small): Mohammed Ali's `sign_recognition/model/model.pt` + MediaPipe task,
Nour's Gentle Camera Guide `best.pt`, Mohammad Saleh's `intent_svm.joblib`, Eman's 203 clips and `signs.db`,
YOLO weights of the vision package.

Downloaded once into the Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`), used offline:
`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, `Systran/faster-whisper-small`,
`intfloat/multilingual-e5-base`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

Full checksums (verified on the laptop, 15 Dec 2026):

```
0917868a28c960209a1c889bc2c0014d19805d8e8aeae3709aaa6b0ac529ed03  tts/model/config.json
35ab19db6bc361e8a65980e95bab94e58fbc12520b75699167b2bacd60a6ee4e  tts/model/model.pth
928260878a59da8a72a2a5b7687fea29d5106137669d90945430fe17e415304a  tts/model/vocab.json
35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f  vision/mobileclip2_b.ts
```

Check a file: `Get-FileHash -Algorithm SHA256 <file>` and compare with `SHA256SUMS.txt`.

Licensing: the XTTS checkpoint is derived from Coqui XTTS-v2 (Coqui Public Model License – non-commercial).
Do not upload these files to public services or redistribute them outside the team without the owners'
permission.
