"""Real-model smoke test (GPU recommended). Exit 0 = OK.  python smoke_test.py [auto|cuda|cpu]  -> writes smoke_out.wav"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tts_service import TextToSpeech
t = TextToSpeech(device=sys.argv[1] if len(sys.argv) > 1 else "auto")
r = t.synthesize("قدامك باب على بعد خطوتين، على يمينك.", "calm")
(HERE / "smoke_out.wav").write_bytes(r.get("wav_bytes", b""))
print(json.dumps({k: v for k, v in r.items() if k != "wav_bytes"} | {"load_s": t.load_seconds}, ensure_ascii=False))
sys.exit(0 if r["status"] == "ok" else 1)
