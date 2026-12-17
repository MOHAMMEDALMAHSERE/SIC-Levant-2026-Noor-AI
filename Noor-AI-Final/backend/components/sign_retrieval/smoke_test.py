"""Real-model smoke test (~10 s after the model is cached). Exit 0 = OK.  python smoke_test.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))
t = time.perf_counter()
import sign_lookup as SL
load = time.perf_counter() - t
checks = {}
for text, exp in (("أريد الماء", ["water"]), ("بدي أشرب مي وآكل تفاحة", ["drink2", "water", "food", "apple"]), ("مستشفى", [])):
    t = time.perf_counter(); r = SL.lookup_signs(text); ms = (time.perf_counter() - t) * 1000
    checks[text] = (r["sign_ids"] == exp, r["status"], round(ms, 1))
    for v in r["video_paths"]:
        assert Path(v["video_path"]).is_file()
print(f"model={SL.EMBED_MODEL} load={load:.1f}s", checks)
sys.exit(0 if all(c[0] for c in checks.values()) else 1)
