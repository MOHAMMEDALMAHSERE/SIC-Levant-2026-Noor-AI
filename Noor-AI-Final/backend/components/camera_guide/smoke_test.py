"""30-second smoke test with the real checkpoint. Exit code 0 = OK."""
import io, sys, time
from pathlib import Path
from PIL import Image, ImageEnhance
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gentle_camera_guide import GentleCameraGuide

t = time.perf_counter(); g = GentleCameraGuide.load(HERE / "model", device="auto"); load = time.perf_counter() - t
img = Image.open(HERE / "tests/data/coffee.png").convert("RGB")
def png(i):
    b = io.BytesIO(); i.save(b, "PNG"); return b.getvalue()
checks = {
    "usable": g.analyze(png(img)).get("label") == "usable",
    "too_dark": g.analyze(png(ImageEnhance.Brightness(img).enhance(0.1))).get("label") == "too_dark",
    "corrupt->error": g.analyze(b"broken")["status"] == "error",
}
print(f"device={g.device} load={load:.2f}s sha256={g.checkpoint_sha256[:12]}", checks)
sys.exit(0 if all(checks.values()) else 1)
