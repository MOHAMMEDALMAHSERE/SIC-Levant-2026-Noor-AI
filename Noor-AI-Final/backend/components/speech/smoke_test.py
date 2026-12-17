"""Real-model smoke test. Exit 0 = OK.   python smoke_test.py [auto|cpu|cuda]"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stt_service import SpeechToText, IntentService
dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
s = SpeechToText(device=dev)
r = s.transcribe((HERE / "tests/data/warning.wav").read_bytes())
n = IntentService(HERE / "models")
i = n.predict(r.get("text") or "شو قدامي")
print(json.dumps({"stt": s.info(), "transcript": r, "intent_load_s": n.load_seconds, "intent": {k: i.get(k) for k in ("intent", "confidence", "entities", "is_emergency")}}, ensure_ascii=False))
sys.exit(0 if r["status"] == "transcribed" and i["status"] == "ok" else 1)
