"""Test all 6 vision functions + hybrid_responder on YOUR photos (no microphone needed).

    python test_noor.py                                  # all photos in the current folder
    python test_noor.py 1.jfif                           # one photo
    python test_noor.py photos/ --only find_object       # only some question types
    python test_noor.py . --only 1.jfif door.jpg         # only some photos
    python test_noor.py --depth metric_outdoor --ocr paddle
(noor_yoloe26n.pt next to the scripts is picked up automatically.)

For every photo it asks the same questions the STT part would send and prints the spoken reply.
Write down wrong answers (photo + question) -> that is the list of things to fix next.
"""
import argparse
import json
import time
from pathlib import Path

import cv2

import hybrid_responder as hr
from noor_vision import VisionConfig, VisionProcessor

def default_weights(given):
    """Use our trained model automatically when it sits next to the scripts (avoids running the untrained one by mistake)."""
    from pathlib import Path as _P
    if given:
        return given
    for name in ("noor_yoloe26n.pt", "noor_yoloe26s.pt"):
        if _P(name).exists():
            print(f"✅ using trained detector: {name}")
            return name
    print("⚠️  no trained detector found (noor_yoloe26n.pt) -> using the UNTRAINED zero-shot YOLOE-26n (much weaker on doors/stairs)")
    return None


QUESTIONS = [
    ("شو قدامي", "describe_scene", {}),
    ("شو اقرب اشي قدامي", "describe_scene", {"mode": "nearest"}),
    ("كم شي قدامي", "describe_scene", {"mode": "count"}),
    ("شو هاد", "describe_scene", {"mode": "identify"}),
    ("وين الباب", "find_object", {"object": "door"}),
    ("وين الكرسي", "find_object", {"object": "chair"}),
    ("شو لون هاد", "check_color", {}),
    ("قديش المسافة", "check_distance", {}),
    ("قديش بعد الحيط عني", "check_distance", {"object": "wall"}),
    ("هل الطريق سالك", "check_obstacles", {}),
    ("هل في درج قدامي", "check_obstacles", {"object": "stairs"}),
    ("اقرالي اللي مكتوب", "read_text", {}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=".", help="folder of photos OR a single photo (default: current folder)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--depth", default="metric_indoor")
    ap.add_argument("--ocr", default="easyocr", choices=["easyocr", "paddle"])
    ap.add_argument("--no-blip", action="store_true")
    ap.add_argument("--only", nargs="*", help="only these photos and/or intents, e.g. --only 1.jfif  or  --only find_object check_obstacles")
    ap.add_argument("--json", default=None, help="save every result to this .jsonl file")
    a = ap.parse_args()
    vp = VisionProcessor(VisionConfig(trained_weights=default_weights(a.weights), depth_mode=a.depth, ocr_engine=a.ocr, use_blip=not a.no_blip))
    print(json.dumps(vp.model_info(), ensure_ascii=False))
    exts = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}
    src = Path(a.folder)
    photos = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
    intents = {q[1] for q in QUESTIONS}
    only_intents = {x for x in (a.only or []) if x in intents}
    only_photos = {x.lower() for x in (a.only or []) if x not in intents}
    if only_photos:
        photos = [p for p in photos if p.name.lower() in only_photos]
    if not photos:
        print(f"no photos found in {src.resolve()} (looked for {sorted(exts)}"
              + (f", names {sorted(only_photos)}" if only_photos else "") + ")")
        return
    log = open(a.json, "w", encoding="utf-8") if a.json else None
    for p in photos:
        img = cv2.imread(str(p))
        if img is None:
            continue
        print(f"\n=================== {p.name} ===================")
        responder = hr.HybridResponder(hr.HybridConfig(), None)     # fresh memory per photo
        for text, intent, ents in QUESTIONS:
            if only_intents and intent not in only_intents:
                continue
            stt = {"text": text, "normalized": text, "intent": intent, "command_id": intent, "entities": ents,
                   "confidence": 0.95, "stt_confidence": 0.9, "source": "cue"}
            t = time.perf_counter()
            v = vp.process(img, stt)
            reply = responder.respond(stt, v)
            ms = (time.perf_counter() - t) * 1000
            print(f"  {text:20} -> {reply.text}   ({ms:.0f} ms)")
            if log:
                log.write(json.dumps({"photo": p.name, "question": text, "intent": intent, "reply": reply.text,
                                      "vision": v}, ensure_ascii=False) + "\n")
    if log:
        log.close()


if __name__ == "__main__":
    main()