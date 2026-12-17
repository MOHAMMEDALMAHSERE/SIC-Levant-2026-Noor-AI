"""Minimal standalone use: python examples/standalone_example.py path/to/photo.jpg"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gentle_camera_guide import GentleCameraGuide, GuideLoadError

try:
    guide = GentleCameraGuide.load(Path(__file__).resolve().parents[1] / "model", device="auto", threads=2)
except GuideLoadError as e:
    print(json.dumps({"status": "error", "code": e.code})); raise SystemExit(2)

for p in sys.argv[1:]:
    print(json.dumps(guide.analyze(Path(p).read_bytes()), ensure_ascii=False))
