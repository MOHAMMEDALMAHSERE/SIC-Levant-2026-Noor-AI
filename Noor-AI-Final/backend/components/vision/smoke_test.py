"""Real-model smoke test. Exit 0 = OK.   python smoke_test.py [cpu|cuda|auto]"""
import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vision_service import VisionService
dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
t = time.perf_counter(); vs = VisionService(HERE / "models", device=dev); load = time.perf_counter() - t
img = (HERE / "tests/data/bus.jpg").read_bytes()
vs.detect(img)
t = time.perf_counter(); d = vs.detect(img); ms = (time.perf_counter() - t) * 1000
t = time.perf_counter(); a = vs.analyze(img, "describe_scene"); ms2 = (time.perf_counter() - t) * 1000
print(json.dumps({"device": vs.info()["device"], "load_s": round(load, 2), "detect_ms": round(ms, 1), "describe_ms": round(ms2, 1),
                  "labels": [o["label"] for o in d["objects"]], "answer_ar": a.get("answer_ar")}, ensure_ascii=False))
sys.exit(0 if "bus" in [o["label"] for o in d["objects"]] and a.get("answer_ar") else 1)
