"""Real-model smoke test (~10 s). Exit 0 = OK.   python smoke_test.py [cpu|cuda]"""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sign_recognition"))
from sign_recognition_adapter import SignRecognizer
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
t = time.perf_counter(); rec = SignRecognizer.load(HERE / "model", device=dev); load = time.perf_counter() - t
t = time.perf_counter(); r = rec.recognize_video((HERE / "tests/data/happy.mp4").read_bytes()); ms = (time.perf_counter() - t) * 1000
u = rec.recognize_video(b"broken")
print(f"device={dev} load={load:.2f}s clip={ms:.0f}ms", r, u)
sys.exit(0 if r.get("label") == "happy" and u["status"] == "error" else 1)
