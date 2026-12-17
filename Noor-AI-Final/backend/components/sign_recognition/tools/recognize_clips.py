"""Real sign-recognition test for Mohammed Ali's Noor-AI model (no mocks).

Pipeline exactly as in live_inference.ipynb: MediaPipe Tasks HolisticLandmarker (VIDEO mode,
0.5 confidences, NO horizontal flip) -> (543,3) per frame (NaN = missing) -> preprocess_sequence
-> SignModel -> softmax. Model and preprocessing code are imported verbatim from the notebook.

Usage: python recognize_clips.py <model.pt> <holistic_landmarker.task> <out_dir> <video files/dirs...>
Writes landmarks cache (npz per clip), predictions.json and timing.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moali_model_verbatim as M  # noqa: E402

THRESHOLD_CODE, THRESHOLD_README = 0.45, 0.70
WINDOW, SMOOTH, PREDICT_EVERY, MIN_HAND_FRAMES, BUF_LEN = 45, 5, 3, 8, 90


def load_model(path, device):
    # Checkpoint pickle inspected beforehand: only OrderedDict / tensor rebuild globals,
    # so the safe loader is used (the notebook uses weights_only=False).
    ck = torch.load(path, map_location=device, weights_only=True)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model"].items()}
    model = M.SignModel().to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    words = [None] * M.NUM_CLASSES
    for w, i in ck["sign2idx"].items():
        words[i] = w
    return model, words


@torch.no_grad()
def predict(model, raw, device):
    data, fidx = M.preprocess_sequence(raw)
    logits = model(torch.from_numpy(data)[None].to(device), torch.from_numpy(fidx)[None].to(device))
    return F.softmax(logits.float(), dim=1)[0].cpu().numpy()


def landmarks_for_video(task_path, video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    opts = mp_vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5, min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5)
    frames, i, w, h = [], 0, 0, 0
    with mp_vision.HolisticLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            frames.append(M.extract_tasks(res))
            i += 1
    cap.release()
    if not frames:
        raise ValueError("no decodable frames")
    return np.stack(frames).astype(np.float32), fps, (w, h)


def live_emulation(model, raw, device):
    """Replays the notebook's live loop over the clip; returns the last smoothed distribution
    and the first word that would have been displayed at each threshold."""
    from collections import deque
    buf, recent, shown = deque(maxlen=BUF_LEN), deque(maxlen=SMOOTH), {}
    P = None
    for t, a in enumerate(raw, 1):
        buf.append(a)
        hf = sum(M.hand_visible(b) for b in buf)
        if hf >= MIN_HAND_FRAMES and t % PREDICT_EVERY == 0:
            recent.append(predict(model, np.stack(list(buf)[-WINDOW:]), device))
            P = np.mean(recent, axis=0)
            j = int(P.argmax())
            for th in (THRESHOLD_CODE, THRESHOLD_README):
                if P[j] >= th and th not in shown:
                    shown[th] = j
    return P, shown


def main():
    model_path, task_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    vids = []
    for a in sys.argv[4:]:
        p = Path(a)
        vids += sorted(p.rglob("*.mp4")) if p.is_dir() else [p]
    out.mkdir(parents=True, exist_ok=True)
    (out / "landmarks").mkdir(exist_ok=True)
    device = torch.device(os.environ.get("MOALI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    t = time.perf_counter(); model, words = load_model(model_path, device); load_s = time.perf_counter() - t
    results, tim = [], dict(device=str(device), model_load_s=load_s, clips=[])
    for v in vids:
        rec = dict(file=v.name)
        try:
            t0 = time.perf_counter()
            raw, fps, size = landmarks_for_video(task_path, v)
            t1 = time.perf_counter()
            np.savez_compressed(out / "landmarks" / (v.stem + ".npz"), raw=raw)
            Pfull = predict(model, raw, device)
            t2 = time.perf_counter()
            Plive, shown = live_emulation(model, raw, device)
            hand_frames = int(sum(M.hand_visible(a) for a in raw))
            top = np.argsort(-Pfull)[:5]
            rec.update(frames=len(raw), fps=fps, size=size, hand_frames=hand_frames,
                       full_top5=[(words[i], round(float(Pfull[i]), 4)) for i in top],
                       last45_top1=None, live_final_top3=None,
                       live_first_shown_045=words[shown[THRESHOLD_CODE]] if THRESHOLD_CODE in shown else None,
                       live_first_shown_070=words[shown[THRESHOLD_README]] if THRESHOLD_README in shown else None,
                       landmark_s=t1 - t0, model_ms=(t2 - t1) * 1000)
            P45 = predict(model, raw[-WINDOW:], device)
            rec["last45_top1"] = (words[int(P45.argmax())], round(float(P45.max()), 4))
            if Plive is not None:
                o = np.argsort(-Plive)[:3]
                rec["live_final_top3"] = [(words[i], round(float(Plive[i]), 4)) for i in o]
            tim["clips"].append(dict(file=v.name, frames=len(raw), landmark_s=t1 - t0, model_ms=(t2 - t1) * 1000))
        except Exception as e:  # recorded, not hidden
            rec["error"] = f"{type(e).__name__}: {e}"
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False)[:220], flush=True)
        (out / "predictions.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        import psutil
        tim["peak_rss_mb"] = psutil.Process().memory_info().rss / 1e6
    except ImportError:
        pass
    if device.type == "cuda":
        tim["gpu_max_alloc_mb"] = torch.cuda.max_memory_allocated() / 1e6
        tim["gpu_name"] = torch.cuda.get_device_name(0)
    # model-only latency on a fixed 64-frame input (excludes MediaPipe)
    x = np.random.default_rng(0).random((64, 543, 3)).astype(np.float32)
    for _ in range(5):
        predict(model, x, device)
    lat = []
    for _ in range(50):
        t = time.perf_counter(); predict(model, x, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    tim["model_only_median_ms"], tim["model_only_p95_ms"] = lat[25], lat[47]
    import mediapipe
    tim["versions"] = dict(torch=torch.__version__, mediapipe=mediapipe.__version__, opencv=cv2.__version__, numpy=np.__version__)
    (out / "timing.json").write_text(json.dumps(tim, indent=1))


if __name__ == "__main__":
    main()
