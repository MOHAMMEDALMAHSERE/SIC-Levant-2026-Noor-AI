"""Sign-recognition worker (Mohammed Ali's ASL-250 model + MediaPipe), run in its own environment.

    python workers/sign_worker.py [--host 127.0.0.1] [--port 8101] [--device auto]

POST /recognize?try_rotations=0|1   body: MP4 bytes  ->  JSON from SignRecognizer.recognize_video()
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


DEBUG_DIR = HERE.parent.parent / "logs" / "sign_debug_clips"
DEBUG_FLAG = HERE.parent.parent / "logs" / "SAVE_SIGN_CLIPS.txt"
DEBUG_MAX = 6


def _debug_save(body, r):
    """Temporary troubleshooting, OFF unless logs/SAVE_SIGN_CLIPS.txt contains 'on'. Local disk only, max 6 clips."""
    try:
        if DEBUG_FLAG.read_text(encoding="utf-8").strip().lower() != "on":
            return
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        n = len(list(DEBUG_DIR.glob("clip_*.mp4")))
        if n >= DEBUG_MAX:
            return
        (DEBUG_DIR / f"clip_{n + 1}.mp4").write_bytes(body)
        (DEBUG_DIR / f"clip_{n + 1}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- integration: sign-window search
# The model was trained on short clips that hold ONE sign. A live 3-second recording often holds a pause, the
# sign repeated, then a pause; scored as a whole it can fall below the threshold even when one repetition is
# clear. If the whole clip is not recognised, shorter windows (0.6-2.0 s, 0.2 s apart) are scored as well.
# A window result is accepted only if its best window reaches WIN_THRESHOLD and the same sign is the top
# answer (>= WIN_SUPPORT_P) in at least WIN_SUPPORT windows. Measured on 177 independent labelled clips:
# whole clip only 44 accepted / 42 correct; with windows 55 accepted / 52 correct (3 wrong).
WIN_LENGTHS_S = (0.6, 0.9, 1.2, 1.6, 2.0)
WIN_STEP_S = 0.2
WIN_THRESHOLD = 0.5
WIN_SUPPORT_P = 0.35
WIN_SUPPORT = 5


def window_search(rec, raw, fps):
    scored = []
    n = len(raw)
    step = max(1, int(round(WIN_STEP_S * fps)))
    for length_s in WIN_LENGTHS_S:
        size = max(rec.MIN_HAND_FRAMES, int(round(length_s * fps)))
        if size >= n:
            continue
        for start in range(0, n - size + 1, step):
            x = rec.recognize_landmarks(raw[start:start + size])
            if x.get("top3"):
                scored.append((x["top3"][0][1], x["top3"][0][0], start, size, x))
    if not scored:
        return None
    p, label, start, size, best = max(scored, key=lambda t: t[0])
    support = sum(1 for pp, ll, *_ in scored if ll == label and pp >= WIN_SUPPORT_P)
    logging.getLogger("noor.sign").warning("window search: %d windows, best=%s %.4f at %.2fs (%.2fs), support=%d",
                                           len(scored), label, p, start / fps, size / fps, support)
    if p < WIN_THRESHOLD or support < WIN_SUPPORT:
        return None
    j = rec.words.index(label)
    return {"status": "recognized", "label": label, "label_id": j, "confidence": round(float(p), 4),
            "top3": best["top3"], "arabic": rec.arabic.get(label), "frames": int(n),
            "hand_frames": best.get("hand_frames"), "model": best.get("model"),
            "window": {"start_s": round(start / fps, 2), "length_s": round(size / fps, 2), "support": support}}


def recognize_with_windows(rec, body):
    """Same decoding/landmarks as SignRecognizer.recognize_video(), then the window search if needed."""
    import tempfile
    if not body:
        return {"status": "error", "code": "invalid_input"}
    if len(body) > rec.MAX_BYTES:
        return {"status": "error", "code": "too_large"}
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp.write(body)
        tmp.close()
        frames, fps = rec._decode(tmp.name)
        if frames == "too_long":
            return {"status": "error", "code": "too_long"}
        if not frames:
            return {"status": "error", "code": "decode_failed"}
        raw = rec._landmarks(frames, fps)
        result = rec.recognize_landmarks(raw)
        result["preprocessing"] = {"mirrored_input": False, "cropped": False, "rotation": 0}
        if result.get("status") == "unknown" and result.get("reason") == "low_confidence":
            win = window_search(rec, raw, fps)
            if win:
                win["preprocessing"] = {"mirrored_input": False, "cropped": False, "rotation": 0, "windowed": True}
                return win
        return result
    except Exception:  # noqa: BLE001
        logging.getLogger("noor.sign").exception("sign inference failed")
        return {"status": "error", "code": "inference_failed"}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("NOOR_WORKER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("NOOR_SIGN_WORKER_PORT", 8101)))
    ap.add_argument("--device", default=os.environ.get("NOOR_SIGN_DEVICE", "auto"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s sign-worker %(levelname)s %(message)s")
    pkg = COMPONENTS / "sign_recognition"
    sys.path.insert(0, str(pkg / "sign_recognition"))

    def load():
        import torch
        from sign_recognition_adapter import SignRecognizer
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        f = COMPONENTS / "vocabulary" / "recognition_arabic_labels_verified_names_only.json"
        arabic = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
        return SignRecognizer.load(pkg / "model", device=dev, arabic_map=arabic)

    w = Worker("sign", load, max_body=26 * 1024 * 1024)

    @w.route("/recognize")
    def recognize(rec, body, q):
        if q.get("try_rotations") == "1":
            r = rec.recognize_video(body, try_rotations=True)
        else:
            r = recognize_with_windows(rec, body)
        # One diagnostic line per request (no media is stored): what the model saw and decided.
        logging.getLogger("noor.sign").warning(
            "recognize: %d bytes status=%s reason=%s label=%s conf=%s frames=%s hand_frames=%s top3=%s",
            len(body), r.get("status"), r.get("reason") or r.get("code"), r.get("label"), r.get("confidence"),
            r.get("frames"), r.get("hand_frames"), r.get("top3"))
        _debug_save(body, r)
        return 200, r, None

    w.serve(a.host, a.port)


if __name__ == "__main__":
    main()
