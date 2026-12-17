"""Compare Whisper configurations on the labelled samples (synthetic XTTS speech!) -> JSON.
python tools/compare_whisper_configs.py out.json"""
import json, sys, time, unicodedata, re
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from stt_service import SpeechToText
idx = json.loads((HERE / "tests/data/index.json").read_text(encoding="utf-8"))
def norm(t):
    t = re.sub(r"[ً-ٰٟـ]", "", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"[^\w\s]", " ", t).split()
def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(b)]
configs = [("cuda", "auto", "float16", 5), ("cuda", "auto", "int8_float16", 1), ("cuda", "auto", "float16", 1),
           ("cuda", "auto", "int8_float16", 5), ("cpu", "auto", "int8", 1), ("cpu", "auto", "int8", 5)]
out = []
for dev, size, comp, beam in configs:
    try:
        s = SpeechToText(device=dev, size=size, compute_type=comp, beam_size=beam)
    except Exception as e:
        out.append(dict(device=dev, compute=comp, beam=beam, error=repr(e)[:200])); continue
    info = s.info()
    if info["device"] != dev:
        out.append(dict(device=dev, compute=comp, beam=beam, skipped=f"ran on {info['device']}")); del s; continue
    rows, E, N, chars_e, chars_n = [], 0, 0, 0, 0
    for it in idx:
        wav = (HERE / "tests/data" / Path(it["audio"]).name).read_bytes()
        s.transcribe(wav)  # warm
        t = time.perf_counter(); r = s.transcribe(wav); ms = (time.perf_counter() - t) * 1000
        ref, hyp = norm(it["text"]), norm(r.get("text", ""))
        e = ed(ref, hyp); E += e; N += len(ref)
        ce = ed(list("".join(ref)), list("".join(hyp))); chars_e += ce; chars_n += len("".join(ref))
        rows.append(dict(file=it["audio"], ref=it["text"], hyp=r.get("text"), wer=round(e / len(ref), 3), ms=round(ms), dur=r.get("duration_s")))
    out.append(dict(device=dev, model=info["model"], compute=info["compute_type"], beam=info["beam"], load_s=info["load_seconds"],
                    wer=round(E / N, 4), cer=round(chars_e / chars_n, 4), median_ms=sorted(x["ms"] for x in rows)[len(rows) // 2], rows=rows))
    print(json.dumps({k: v for k, v in out[-1].items() if k != "rows"}, ensure_ascii=False), flush=True)
    del s
    try:
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    except Exception:
        pass
Path(sys.argv[1] if len(sys.argv) > 1 else "whisper_configs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
