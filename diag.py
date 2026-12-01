"""Why is an object (default: door) reported or not?   python diag.py photo.jpg [--weights noor_yoloe26n.pt] [--object stairs]"""
import json
import sys

import cv2

from noor_vision import VisionConfig, VisionProcessor

photo = sys.argv[1]
weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else None
obj = sys.argv[sys.argv.index("--object") + 1] if "--object" in sys.argv else "door"
vp = VisionProcessor(VisionConfig(trained_weights=weights, depth_mode="none", use_blip=False))
img = cv2.imread(photo)
print("model info:", json.dumps(vp.model_info(), ensure_ascii=False))
print(f"{obj} threshold used:", vp.trained_conf.get(obj, vp.cfg.class_conf.get(obj, vp.cfg.conf)))
if vp.trained is not None:
    r = vp.trained.predict(img, conf=0.05, verbose=False)[0]
    print(f"trained model, '{obj}' boxes (conf>=0.05):",
          [(round(float(b.conf[0]), 3), [int(v) for v in b.xyxy[0]]) for b in r.boxes if r.names[int(b.cls[0])] == obj] or "NONE")
    print("trained model, everything (conf>=0.25):",
          sorted([(r.names[int(b.cls[0])], round(float(b.conf[0]), 2)) for b in r.boxes if float(b.conf[0]) >= 0.25], key=lambda t: -t[1]))
r = vp.det.predict(img, conf=0.05, verbose=False)[0]
print(f"zero-shot YOLOE, '{obj}' scores (conf>=0.05):",
      [round(float(b.conf[0]), 3) for b in r.boxes if vp._prompt_to_label.get(r.names[int(b.cls[0])]) == obj] or "NONE")
out = vp.process(img, {"intent": "read_text", "entities": {}})
print("read_text:", out["status"], "| error:", out["error"], "| text:", out["text"])
