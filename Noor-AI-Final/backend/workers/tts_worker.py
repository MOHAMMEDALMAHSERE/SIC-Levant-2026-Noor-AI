"""Arabic XTTS worker (Khuzama Alabdulhamid's fine-tuned model), run in its own environment.

    python workers/tts_worker.py [--host 127.0.0.1] [--port 8102] [--device auto]

Needs the checkpoint model.pth (not shipped in the source archive): set NOOR_TTS_MODEL_DIR to the folder
holding model.pth, config.json and vocab.json, or copy model.pth into components/tts/model/.
Licence: Coqui Public Model License (non-commercial).

POST /synthesize   JSON {"text": "...", "emotion": "auto|calm|warning|cheerful|sad"}  ->  audio/wav (24 kHz PCM16)
GET  /health
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPONENTS = Path(os.environ.get("NOOR_COMPONENTS_DIR", HERE.parent / "components"))
sys.path.insert(0, str(HERE))
from common import Worker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("NOOR_WORKER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("NOOR_TTS_WORKER_PORT", 8102)))
    ap.add_argument("--device", default=os.environ.get("NOOR_TTS_DEVICE", "auto"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s tts-worker %(levelname)s %(message)s")
    pkg = COMPONENTS / "tts"
    sys.path.insert(0, str(pkg))

    def load():
        from tts_service import TextToSpeech
        model_dir = os.environ.get("NOOR_TTS_MODEL_DIR") or str(pkg / "model")
        return TextToSpeech(model_dir=model_dir, refs_dir=pkg / "refs", device=a.device)

    w = Worker("tts", load, max_body=64 * 1024)

    @w.route("/synthesize")
    def synthesize(tts, body, _q):
        try:
            req = json.loads(body.decode("utf-8"))
            text, emotion = str(req.get("text", "")), str(req.get("emotion", "auto"))
        except (ValueError, AttributeError):
            return 400, {"status": "error", "code": "invalid_input"}, None
        r = tts.synthesize(text, emotion=emotion)
        if r.get("status") != "ok":
            return (422 if r.get("code") in ("empty_input", "too_long", "unknown_emotion") else 500), \
                {"status": "error", "code": r.get("code")}, None
        return 200, r["wav_bytes"], "audio/wav"

    w.serve(a.host, a.port)


if __name__ == "__main__":
    main()
