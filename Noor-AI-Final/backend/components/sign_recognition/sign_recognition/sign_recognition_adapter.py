"""Integration adapter v1.0: Mohammed Ali's isolated-ASL-sign recogniser (250 classes) -> structured result.

Original model, checkpoint, MediaPipe task and preprocessing code: Mohammed Ali (unchanged, see moali_model_verbatim.py).
Adapter: independent testing, 12-13 Dec 2026. It recognises ONE isolated sign per clip; it is not continuous
sign-language recognition.

NOT a replacement backend. It wraps the unchanged model (verbatim notebook code in
moali_model_verbatim.py) so Nour can call it from the existing POST /api/sign/recognize handler.

    rec = SignRecognizer.load("best_model")            # once at start-up
    result = rec.recognize_video(video_bytes)          # or recognize_landmarks(frames[T,543,3])

Result (never raises for bad input):
    {"status": "recognized", "label": "happy", "label_id": 103, "confidence": 0.67,
     "top3": [["happy",0.67],["please",0.01],["beside",0.01]], "arabic": "سعيد"|None,
     "hand_frames": 64, "frames": 64, "model": "moali-asl250"}
    {"status": "unknown", "reason": "low_confidence"|"no_hands"|"too_few_hand_frames", ...}
    {"status": "error", "code": "decode_failed"|"too_large"|"too_long"|"invalid_input"}
Confidence is a softmax of a label-smoothed model (smoothing 0.25): not a calibrated probability.
"""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class SignRecognizer:
    MAX_BYTES = 25 * 1024 * 1024
    MAX_SECONDS = 10.0
    MIN_HAND_FRAMES = 8          # same gate as live_inference.ipynb
    THRESHOLD = 0.45             # value in the owner's notebook code (his README says 0.7). Not tuned on any
                                 # evaluation set. Measured on 195 independent clips: 25.6% accepted, 96% of
                                 # those correct; at 0.7: 8.7% accepted, 94% correct.

    def __init__(self, model, words, device, task_path, arabic=None, threshold=None):
        import torch
        self.model, self.words, self.device, self.task_path = model, words, device, str(task_path)
        self.arabic = arabic or {}
        self.threshold = self.THRESHOLD if threshold is None else threshold
        self._torch = torch
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_dir, device="cpu", arabic_map=None, threshold=None):
        import sys
        import torch
        sys.path.insert(0, str(HERE))
        import moali_model_verbatim as M
        d = Path(model_dir)
        ck = torch.load(d / "model.pt", map_location=device, weights_only=True)  # tensors + dict only
        model = M.SignModel().to(device)
        model.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["model"].items()}, strict=True)
        model.eval()
        words = [None] * M.NUM_CLASSES
        for w, i in ck["sign2idx"].items():
            words[i] = w
        if not (d / "holistic_landmarker.task").is_file():
            raise FileNotFoundError("holistic_landmarker.task missing")
        return cls(model, words, torch.device(device), d / "holistic_landmarker.task", arabic_map, threshold)

    # ---------------------------------------------------------------- inference
    def recognize_landmarks(self, raw: np.ndarray) -> dict:
        import moali_model_verbatim as M
        import torch.nn.functional as F
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != (543, 3) or len(raw) == 0:
            return {"status": "error", "code": "invalid_input"}
        hand_frames = int(sum(M.hand_visible(a) for a in raw))
        base = {"frames": int(len(raw)), "hand_frames": hand_frames, "model": "moali-asl250"}
        if hand_frames == 0:
            return {"status": "unknown", "reason": "no_hands", **base}
        if hand_frames < self.MIN_HAND_FRAMES:
            return {"status": "unknown", "reason": "too_few_hand_frames", **base}
        data, fidx = M.preprocess_sequence(raw)
        with self._lock, self._torch.no_grad():
            logits = self.model(self._torch.from_numpy(data)[None].to(self.device),
                                self._torch.from_numpy(fidx)[None].to(self.device))
            p = F.softmax(logits.float(), dim=1)[0].cpu().numpy()
        order = np.argsort(-p)[:3]
        top3 = [[self.words[i], round(float(p[i]), 4)] for i in order]
        j = int(order[0])
        if p[j] < self.threshold:
            return {"status": "unknown", "reason": "low_confidence", "top3": top3, **base}
        return {"status": "recognized", "label": self.words[j], "label_id": j, "confidence": round(float(p[j]), 4),
                "top3": top3, "arabic": self.arabic.get(self.words[j]), **base}

    # ---------------------------------------------------------------- video helpers (v1.0)
    def _decode(self, path):
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None, None
        try:   # apply rotation metadata (portrait phone videos) when the backend supports it
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:  # noqa: BLE001
            pass
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and np.isfinite(fps) and fps > 1 else 30.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if n and n / fps > self.MAX_SECONDS:
            cap.release()
            return "too_long", fps
        frames = []
        while len(frames) < int(self.MAX_SECONDS * fps) + 1:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames, fps

    def _landmarks(self, frames, fps):
        import cv2
        import mediapipe as mp
        import moali_model_verbatim as M
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision
        opts = mp_vision.HolisticLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=self.task_path),
            running_mode=mp_vision.RunningMode.VIDEO, min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5, min_hand_landmarks_confidence=0.5)
        out = []
        with mp_vision.HolisticLandmarker.create_from_options(opts) as lm:
            for i, frame in enumerate(frames):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
                out.append(M.extract_tasks(res))
        return np.stack(out)

    @staticmethod
    def _person_box(raw, w, h, margin=0.25):
        """Union box of all detected landmarks over the clip (pixels), expanded by `margin`."""
        xy = raw[:, :, :2].reshape(-1, 2)
        xy = xy[~np.isnan(xy).any(axis=1)]
        if len(xy) < 10:
            return None
        x0, y0 = np.clip(np.percentile(xy, 1, axis=0), 0, 1)
        x1, y1 = np.clip(np.percentile(xy, 99, axis=0), 0, 1)
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = max(0.0, x0 - margin * bw), min(1.0, x1 + margin * bw)
        y0, y1 = max(0.0, y0 - margin * bh), min(1.0, y1 + margin * bh)
        if (x1 - x0) * (y1 - y0) > 0.6:            # person already fills the frame: no crop
            return None
        return int(x0 * w), int(y0 * h), int(np.ceil(x1 * w)), int(np.ceil(y1 * h))

    def recognize_video(self, data, mirrored_input: bool = False, crop_to_person: bool = False,
                        try_rotations: bool = False) -> dict:
        """Recognise ONE isolated sign in a short clip.

        mirrored_input: set True if the client sends a selfie-preview (mirrored) video; frames are flipped back.
                        The model expects the camera's real (unmirrored) view, as in the owner's notebook.
        crop_to_person: v1.0 experimental option for signers far from the camera: a first MediaPipe pass finds the
                        person, landmarks are re-extracted on the cropped frames (~2x time). Default off.
        try_rotations:  v1.0 experimental: if nothing is recognised, retry with the frames rotated 90/270 deg
                        (for portrait videos without rotation metadata). Default off (3x time in the worst case).
        """
        import cv2
        tmp = None
        try:
            if isinstance(data, (bytes, bytearray)):
                if not data:
                    return {"status": "error", "code": "invalid_input"}
                if len(data) > self.MAX_BYTES:
                    return {"status": "error", "code": "too_large"}
                tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
                tmp.write(data); tmp.close(); path = tmp.name
            elif isinstance(data, (str, os.PathLike)):
                path = str(data)
            else:
                return {"status": "error", "code": "invalid_input"}
            frames, fps = self._decode(path)
            if frames == "too_long":
                return {"status": "error", "code": "too_long"}
            if not frames:
                return {"status": "error", "code": "decode_failed"}
            if mirrored_input:
                frames = [cv2.flip(f, 1) for f in frames]
            raw = self._landmarks(frames, fps)
            result = self.recognize_landmarks(raw)
            result["preprocessing"] = {"mirrored_input": mirrored_input, "cropped": False, "rotation": 0}
            if crop_to_person:
                h, w = frames[0].shape[:2]
                box = self._person_box(raw, w, h)
                if box:
                    x0, y0, x1, y1 = box
                    r2 = self.recognize_landmarks(self._landmarks([f[y0:y1, x0:x1] for f in frames], fps))
                    r2["preprocessing"] = {"mirrored_input": mirrored_input, "cropped": True, "crop_box_xyxy": list(box), "rotation": 0}
                    result = r2
            if try_rotations and result.get("status") != "recognized":
                for code, deg in ((cv2.ROTATE_90_CLOCKWISE, 90), (cv2.ROTATE_90_COUNTERCLOCKWISE, 270)):
                    r3 = self.recognize_landmarks(self._landmarks([cv2.rotate(f, code) for f in frames], fps))
                    if r3.get("status") == "recognized" and r3["confidence"] > result.get("confidence", 0):
                        r3["preprocessing"] = {"mirrored_input": mirrored_input, "cropped": False, "rotation": deg}
                        result = r3
            return result
        except Exception:  # noqa: BLE001
            return {"status": "error", "code": "inference_failed"}
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass
