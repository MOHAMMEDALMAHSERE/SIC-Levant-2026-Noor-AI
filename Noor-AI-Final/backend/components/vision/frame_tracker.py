"""
frame_tracker.py — Temporal tracking for live camera frames (Noor-AI).

Covers the three gaps for continuous video assistance:
  1) Continuous light perception  — keep a short scene history
  2) Distance / direction stabilization — median + EMA over matched tracks
  3) Transient object handling — ignore one-frame flashes; cooldown repeated alerts

Usage from noor_app:
    tracker = FrameTracker()
    stable = tracker.update(vision_dict)   # call every frame / every monitor tick
    alert_ok = tracker.should_alert(key)  # before speaking a hazard
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


def _iou(a: List[float], b: List[float]) -> float:
    """IoU of two xyxy boxes."""
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(bbox: Optional[List[float]]) -> Optional[Tuple[float, float]]:
    if not bbox or len(bbox) < 4:
        return None
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


@dataclass
class Track:
    track_id: int
    label: str
    label_ar: str = ""
    direction: str = "center"
    bbox: Optional[List[float]] = None
    distance_m: Optional[float] = None
    conf: float = 0.0
    in_path: bool = False
    color_ar: Optional[str] = None
    hits: int = 1
    misses: int = 0
    first_seen: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    dist_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=7))
    dir_hist: Deque[str] = field(default_factory=lambda: deque(maxlen=5))

    def observe(self, obj: dict, now: float):
        self.hits += 1
        self.misses = 0
        self.last_seen = now
        self.label = obj.get("label") or self.label
        self.label_ar = obj.get("label_ar") or self.label_ar
        self.conf = float(obj.get("conf") or self.conf)
        self.in_path = bool(obj.get("in_path", self.in_path))
        if obj.get("color_ar"):
            self.color_ar = obj["color_ar"]
        if obj.get("bbox"):
            self.bbox = list(obj["bbox"])
        d = obj.get("direction")
        if d:
            self.dir_hist.append(d)
            self.direction = max(set(self.dir_hist), key=self.dir_hist.count)
        dist = obj.get("distance_m")
        if dist is not None:
            try:
                dist_f = float(dist)
                self.dist_hist.append(dist_f)
                # median of recent distances (stable)
                vals = sorted(self.dist_hist)
                self.distance_m = round(vals[len(vals) // 2], 2)
            except (TypeError, ValueError):
                pass

    def mark_miss(self):
        self.misses += 1

    def is_stable(self, min_hits: int = 2) -> bool:
        """Reject one-frame flashes."""
        return self.hits >= min_hits

    def to_object(self) -> dict:
        return {
            "label": self.label,
            "label_ar": self.label_ar,
            "direction": self.direction,
            "distance_m": self.distance_m,
            "conf": self.conf,
            "in_path": self.in_path,
            "color_ar": self.color_ar,
            "bbox": self.bbox,
            "track_id": self.track_id,
            "hits": self.hits,
            "stable": self.is_stable(),
        }


class FrameTracker:
    """
    Multi-object tracker over consecutive vision results.

    Matching: same label + (IoU >= iou_thresh OR center distance small).
    Outputs only stable tracks (seen in >= min_hits frames).
    """

    def __init__(
        self,
        history_len: int = 8,
        iou_thresh: float = 0.25,
        max_misses: int = 4,
        min_hits: int = 2,
        alert_cooldown_s: float = 4.0,
        alert_closer_by_m: float = 0.6,
        center_match_px: float = 120.0,
    ):
        self.history_len = history_len
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.alert_cooldown_s = alert_cooldown_s
        self.alert_closer_by_m = alert_closer_by_m
        self.center_match_px = center_match_px

        self._tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._scene_history: Deque[dict] = deque(maxlen=history_len)
        self._alerts: Dict[Tuple[str, str], Tuple[float, Optional[float]]] = {}
        self._last_stable: Optional[dict] = None

    # ------------------------------------------------------------------ public
    def update(self, vision: dict, now: Optional[float] = None) -> dict:
        """
        Ingest one vision result (from perceive/process).
        Returns a stabilized scene dict (only stable objects).
        """
        now = time.monotonic() if now is None else now
        raw_objs = list(vision.get("objects") or [])
        matched_ids = set()

        # Greedy match: for each detection, best track of same label
        for obj in raw_objs:
            label = obj.get("label") or ""
            bbox = obj.get("bbox")
            best_id, best_score = None, 0.0
            for tid, tr in self._tracks.items():
                # one detection per track per frame (else 2 people in the same frame merge into one track)
                if tr.label != label or tid in matched_ids:
                    continue
                score = 0.0
                if bbox and tr.bbox:
                    score = _iou(bbox, tr.bbox)
                if score < self.iou_thresh and bbox and tr.bbox:
                    c1, c2 = _center(bbox), _center(tr.bbox)
                    if c1 and c2:
                        dist_px = ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5
                        if dist_px <= self.center_match_px:
                            score = max(score, 0.15)
                # same direction fallback when no bbox
                if score < 0.1 and obj.get("direction") and tr.direction == obj.get("direction"):
                    score = 0.12
                if score > best_score:
                    best_score, best_id = score, tid

            if best_id is not None and best_score >= 0.1:
                self._tracks[best_id].observe(obj, now)
                matched_ids.add(best_id)
            else:
                tid = self._next_id
                self._next_id += 1
                tr = Track(
                    track_id=tid,
                    label=label,
                    label_ar=obj.get("label_ar") or label,
                    direction=obj.get("direction") or "center",
                    bbox=list(bbox) if bbox else None,
                    conf=float(obj.get("conf") or 0.0),
                    in_path=bool(obj.get("in_path", False)),
                    color_ar=obj.get("color_ar"),
                    first_seen=now,
                    last_seen=now,
                )
                dist = obj.get("distance_m")
                if dist is not None:
                    try:
                        tr.dist_hist.append(float(dist))
                        tr.distance_m = round(float(dist), 2)
                    except (TypeError, ValueError):
                        pass
                if obj.get("direction"):
                    tr.dir_hist.append(obj["direction"])
                self._tracks[tid] = tr
                matched_ids.add(tid)

        # Missed tracks
        dead = []
        for tid, tr in self._tracks.items():
            if tid not in matched_ids:
                tr.mark_miss()
                if tr.misses > self.max_misses:
                    dead.append(tid)
        for tid in dead:
            del self._tracks[tid]

        stable_objs = [
            tr.to_object()
            for tr in self._tracks.values()
            if tr.is_stable(self.min_hits)
        ]
        # nearest first
        stable_objs.sort(key=lambda o: (o.get("distance_m") is None, o.get("distance_m") or 99.0))

        out = dict(vision)
        out["objects"] = stable_objs
        out["n_raw"] = len(raw_objs)
        out["n_stable"] = len(stable_objs)
        out["n_tracks"] = len(self._tracks)

        # stabilize clear_ahead_m with a short median if history available
        ca = vision.get("clear_ahead_m")
        if ca is not None:
            cas = [ca]
            for h in self._scene_history:
                v = h.get("clear_ahead_m")
                if v is not None:
                    cas.append(v)
            if len(cas) >= 3:
                cas_sorted = sorted(cas)
                out["clear_ahead_m"] = round(cas_sorted[len(cas_sorted) // 2], 2)

        self._scene_history.append(dict(vision))
        self._last_stable = out
        return out

    def should_alert(
        self,
        label: str,
        direction: str = "center",
        distance_m: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """
        True if we should speak this hazard now.
        Suppresses repeats unless the object got clearly closer.
        """
        now = time.monotonic() if now is None else now
        key = (label, direction)
        last = self._alerts.get(key)
        if last is None:
            self._alerts[key] = (now, distance_m)
            return True
        t_last, d_last = last
        closer = (
            d_last is not None
            and distance_m is not None
            and (d_last - distance_m) >= self.alert_closer_by_m
        )
        if now - t_last < self.alert_cooldown_s and not closer:
            return False
        self._alerts[key] = (now, distance_m)
        return True

    def filter_alerts(self, candidates: List[dict], now: Optional[float] = None) -> List[dict]:
        """
        candidates: list of dicts with label, direction, distance_m, text (optional).
        Returns only those that pass the cooldown / closer rule.
        """
        now = time.monotonic() if now is None else now
        kept = []
        for c in candidates:
            if self.should_alert(
                c.get("label", ""),
                c.get("direction", "center"),
                c.get("distance_m"),
                now=now,
            ):
                kept.append(c)
        return kept

    @property
    def last_stable(self) -> Optional[dict]:
        return self._last_stable

    def reset(self):
        self._tracks.clear()
        self._scene_history.clear()
        self._alerts.clear()
        self._last_stable = None
        self._next_id = 1
