"""Noor AI - Vision Processing Module (Computer Vision part).

Receives a camera frame + the intent/entities produced by the STT/NLU part (stt-model.py, IntentResult)
and returns ONE unified JSON for the backend / TTS.

Supported intents (all 6 are required by the CV spec):
    describe_scene   objects, counts, positions; modes: nearest | count | identify; BLIP caption (optional)
    check_color      YOLOE finds the object (mask) -> OpenCV dominant colour inside the mask
    read_text        EasyOCR (Arabic + English); clear "no_text" result
    check_distance   YOLOE + Depth Anything V2; metres ONLY from a metric depth model, else near/far
    find_object      found / not found, left / center / right, depth
    check_obstacles  walking-path check (specific object if the user named one)

Models:
    Object detection : YOLOE-26n (open vocabulary, text prompts)       -> ultralytics
    Depth            : Depth Anything V2 (metric indoor by default)    -> transformers
    Captioning       : BLIP                                            -> transformers (lazy)
    OCR              : EasyOCR                                         -> easyocr (lazy)
    Colour           : OpenCV (k-means in Lab + HSV naming)

Usage:
    from noor_vision import VisionProcessor
    vp = VisionProcessor()                                     # loads YOLOE + depth; BLIP/OCR load on first use
    out = vp.process(bgr_image, intent_result.to_dict())       # dict straight from stt-model.py
    out = vp.process(bgr_image, {"intent": "find_object", "entities": {"object": "chair"}})
    print(out["answer_ar"])

Honesty rules built in:
    * distance_m is only filled when a METRIC depth model produced it (relative depth -> None).
    * Every number that is not validated says so: "distance_source": "metric_depth_unvalidated".
    * This is an assistive aid, not an independent navigation safety system.
"""
from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

VISION_INTENTS = ("describe_scene", "check_color", "read_text", "check_distance", "find_object", "check_obstacles")
EMERGENCY, UNKNOWN = "emergency_stop", "unknown"
SCHEMA_VERSION = "1.0"

# ----------------------------------------------------------------------------------------------
# Vocabulary. Keys are the English object names used by stt-model.py's EntityExtractor.
# value = (prompt given to YOLOE, Arabic singular, Arabic dual, Arabic plural)
# ----------------------------------------------------------------------------------------------
VOCAB: Dict[str, Tuple[str, str, str, str]] = {
    "person":     ("person", "شخص", "شخصان", "أشخاص"),
    "bicycle":    ("bicycle", "دراجة", "دراجتان", "دراجات"),
    "car":        ("car", "سيارة", "سيارتان", "سيارات"),
    "motorcycle": ("motorcycle", "دراجة نارية", "دراجتان ناريتان", "دراجات نارية"),
    "bench":      ("bench", "مقعد", "مقعدان", "مقاعد"),
    "chair":      ("chair", "كرسي", "كرسيان", "كراسي"),
    "table":      ("table", "طاولة", "طاولتان", "طاولات"),
    "stairs":     ("stairs", "درج", "درجان", "أدراج"),
    "door":       ("door", "باب", "بابان", "أبواب"),
    "bus":        ("bus", "حافلة", "حافلتان", "حافلات"),
    "truck":      ("truck", "شاحنة", "شاحنتان", "شاحنات"),
    # objects the NLU can ask about (EntityExtractor._RAW)
    "window":     ("window", "نافذة", "نافذتان", "نوافذ"),
    "key":        ("keys", "مفتاح", "مفتاحان", "مفاتيح"),
    "phone":      ("cell phone", "هاتف", "هاتفان", "هواتف"),
    "bag":        ("bag", "حقيبة", "حقيبتان", "حقائب"),
    "bed":        ("bed", "سرير", "سريران", "أسرّة"),
    "sofa":       ("sofa", "كنبة", "كنبتان", "كنبات"),
    "elevator":   ("elevator door", "مصعد", "مصعدان", "مصاعد"),
    "cup":        ("cup", "كوب", "كوبان", "أكواب"),
    "fridge":     ("refrigerator", "ثلاجة", "ثلاجتان", "ثلاجات"),
    "screen":     ("television", "شاشة", "شاشتان", "شاشات"),
    "computer":   ("laptop", "حاسوب", "حاسوبان", "حواسيب"),
    "bottle":     ("bottle", "زجاجة", "زجاجتان", "زجاجات"),
    "threshold":  ("door threshold", "عتبة", "عتبتان", "عتبات"),
    "hole":       ("hole in the ground", "حفرة", "حفرتان", "حفر"),
    "dog":        ("dog", "كلب", "كلبان", "كلاب"),
    "cat":        ("cat", "قطة", "قطتان", "قطط"),
    "book":       ("book", "كتاب", "كتابان", "كتب"),
    "plant":      ("potted plant", "نبتة", "نبتتان", "نباتات"),
    "tree":       ("tree", "شجرة", "شجرتان", "أشجار"),
    "wardrobe":   ("wardrobe", "خزانة", "خزانتان", "خزائن"),
    "desk":       ("desk", "مكتب", "مكتبان", "مكاتب"),
    # extra obstacles for check_obstacles / describe_scene
    "pole":       ("pole", "عمود", "عمودان", "أعمدة"),
    "trash_can":  ("trash can", "سلة مهملات", "سلتا مهملات", "سلال مهملات"),
    "box":        ("cardboard box", "صندوق", "صندوقان", "صناديق"),
    "traffic_cone": ("traffic cone", "مخروط مروري", "مخروطان", "مخاريط"),
    "stroller":   ("stroller", "عربة أطفال", "عربتا أطفال", "عربات أطفال"),
    "fence":      ("fence", "سياج", "سياجان", "أسيجة"),
    "fire_hydrant": ("fire hydrant", "صنبور إطفاء", "صنبورا إطفاء", "صنابير إطفاء"),
}
STUFF = {"wall": ("جدار",), "floor": ("أرض",)}       # not detectable objects -> answered from depth only
REPORT_DEFAULT = ["person", "bicycle", "car", "motorcycle", "bench", "chair", "table", "stairs", "door"]
OBSTACLE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bench", "chair", "table", "stairs", "door", "bus",
                    "truck", "pole", "trash_can", "box", "traffic_cone", "stroller", "dog", "hole", "threshold",
                    "fence", "fire_hydrant", "sofa", "bed", "plant", "bag", "fridge"]
HAZARD_PRIORITY = {"stairs": 3.0, "hole": 3.0, "threshold": 2.0, "car": 2.0, "motorcycle": 2.0, "bicycle": 1.8,
                   "bus": 2.0, "truck": 2.0}
DIRECTION_AR = {"left": "على يسارك", "center": "أمامك", "right": "على يمينك"}
PROXIMITY_AR = {"very_close": "قريب جداً", "close": "قريب", "far": "بعيد", None: ""}
COLOR_AR = {"black": "أسود", "white": "أبيض", "gray": "رمادي", "red": "أحمر", "orange": "برتقالي",
            "yellow": "أصفر", "green": "أخضر", "turquoise": "تركوازي", "blue": "أزرق", "purple": "بنفسجي",
            "pink": "وردي", "brown": "بني", "beige": "بيج"}


def ar_name(label: str) -> str:
    if label in VOCAB:
        return VOCAB[label][1]
    if label in STUFF:
        return STUFF[label][0]
    return label


AR_DEFINITE = {"motorcycle": "الدراجة النارية", "trash_can": "سلة المهملات", "stroller": "عربة الأطفال",
               "fire_hydrant": "صنبور الإطفاء",
               "traffic_cone": "المخروط المروري", "wall": "الجدار", "floor": "الأرض"}


def ar_def(label: str) -> str:
    """Definite form used by stt-model.py templates: chair -> الكرسي."""
    if label in AR_DEFINITE:
        return AR_DEFINITE[label]
    name = ar_name(label)
    return name if (name.startswith("ال") or not any("\u0600" <= c <= "\u06FF" for c in name)) else "ال" + name


def ar_count(label: str, n: int) -> str:
    """Arabic counted noun: 1 -> كرسي, 2 -> كرسيان, 3-10 -> 3 كراسي, 11+ -> 11 كرسي."""
    v = VOCAB.get(label)
    if v is None:
        return f"{n} {label}" if n > 1 else label
    if n == 1:
        return v[1]
    if n == 2:
        return v[2]
    return f"{n} {v[3]}" if n <= 10 else f"{n} {v[1]}"


def _is_ar(c: str) -> bool:
    return "\u0600" <= c <= "\u06FF" or "\u0750" <= c <= "\u077F" or "\uFB50" <= c <= "\uFEFF"


def visual_to_logical(text: str) -> str:
    """EasyOCR reads Arabic glyphs left-to-right, so Arabic comes back reversed ("ئراوطلا جرذم").
    Reverse the run order and the characters inside Arabic runs; Latin words and numbers keep their order."""
    if not any(_is_ar(c) for c in text):
        return text
    runs, cur, cur_ar = [], "", None
    for c in text:
        a = _is_ar(c) if not c.isspace() else cur_ar
        if cur and a != cur_ar:
            runs.append((cur, cur_ar)); cur = ""
        cur += c; cur_ar = a
    if cur:
        runs.append((cur, cur_ar))
    out = [(r[::-1] if a else r) for r, a in reversed(runs)]
    return " ".join(" ".join(out).split())


_AR_LETTERS = re.compile(r"[\u0621-\u064A]+")
# Small built-in Arabic sample (signs, places, everyday sentences): letter-pair statistics for arabic_order_score().
_AR_SAMPLE = ("مرحبا بكم في المدرسة الابتدائية الجديدة في وسط المدينة الرجاء عدم التدخين في هذا المكان حفاظا على صحة الجميع مخرج الطوارئ في نهاية الممر على اليمين بجانب الدرج المدخل الرئيسي للمستشفى من الباب الأمامي والمخرج من الخلف الصيدلية مفتوحة على مدار الساعة طوال أيام الأسبوع ممنوع الوقوف أمام البوابة في جميع الأوقات قف انتبه الطريق مغلق بسبب أعمال الصيانة شارع الجامعة يؤدي إلى السوق الكبير والحديقة العامة مطعم ومقهى ومخبز ومحل حلويات ومكتبة وسوبرماركت الطابق الأول الطابق الثاني الطابق الثالث المصعد الدرج المتحرك دورة مياه الرجال دورة مياه النساء غرفة الانتظار قاعة الاجتماعات اسحب ادفع مغلق مفتوح استقبال معلومات خروج دخول يرجى الانتظار حتى يتم النداء على رقمك من قبل الموظف شكرا لزيارتكم نتمنى لكم يوما سعيدا ونراكم قريبا وزارة الصحة وزارة التربية مديرية المرور بلدية بغداد محافظة صلاح الدين مركز الشرطة مركز الدفاع المدني محطة الوقود موقف السيارات ساعات الدوام من الساعة الثامنة صباحا حتى الساعة الثانية ظهرا العيادة الخارجية قسم الطوارئ المختبر الأشعة الصيدلية الداخلية كان الطالب يقرأ الكتاب في المكتبة بينما كانت المعلمة تشرح الدرس ذهبت إلى السوق واشتريت الخبز والحليب والفواكه والخضروات هذه السيارة سريعة جدا وتلك الحافلة كبيرة والشاحنة ثقيلة الطفل يلعب في الحديقة مع أصدقائه بعد انتهاء الدوام المدرسي نحن نعمل معا من أجل مستقبل أفضل لأبنائنا وبناتنا يجب على كل مواطن احترام القانون والمحافظة على النظافة العامة تم افتتاح الفرع الجديد للبنك في شارع فلسطين يوم الخميس احذر أرضية مبللة احذر كهرباء خطر ممنوع الاقتراب اطفئ المحرك قبل التزود بالوقود واستخدم حزام الأمان دائما خصم خمسين بالمئة على جميع المنتجات لفترة محدودة فقط الأسعار تشمل الضريبة ولا يمكن استرجاع البضاعة بعد البيع مكتب المدير الإدارة الحسابات شؤون الموظفين التسجيل القبول جامعة تكريت كلية الهندسة قسم الحاسوب مختبر الذكاء الاصطناعي نور تساعد المكفوفين على معرفة ما حولهم بالصوت والصورة هل يمكنك مساعدتي في العثور على الباب أو الكرسي أو الطاولة الغرفة واسعة وفيها نافذة كبيرة وسرير وخزانة ومكتب صغير الحمد لله رب العالمين والصلاة والسلام على سيدنا محمد أهلا وسهلا تفضلوا بالدخول الرجاء خلع الأحذية عند الباب لا تلمس لا تقترب لا يوجد ممر للمشاة في هذا الاتجاه عبور المشاة إشارة المرور منطقة مدارس خفف السرعة مستشفى ابن سينا مستوصف عيادة الأسنان طبيب العيون مطار بغداد الدولي محطة القطار موقف الحافلات سيارات الأجرة")
# Frequent words on signs and in the app's answers: a whole-word match is strong evidence of the reading order.
_AR_LEXICON = set("""مرحبا بكم أهلا وسهلا مخرج مدخل خروج دخول قف خطر احذر انتبه ممنوع مغلق مفتوح اسحب ادفع طوارئ
حمام مرحاض مطبخ غرفة باب نافذة درج مصعد سلم ممر رصيف نفق جسر شارع طريق تقاطع إشارة موقف محطة مطار سوق مسجد كنيسة
مدرسة جامعة كلية مستشفى عيادة صيدلية مختبر مكتب بنك فندق مطعم مقهى مخبز حلاق خياط محل مركز شرطة بلدية وزارة
للبيع للإيجار خصم سعر دينار فقط شكرا يرجى الرجاء عدم التدخين الانتظار الدخول الخروج الطوارئ الحمام المصعد
لا في من على إلى عن مع هذا هذه هنا هناك يوجد أمامك يمينك يسارك تلمس ملابس سلام عليكم حلويات حلاقة الأمل""".split())


def _build_pairs():
    import collections
    pairs, firsts = collections.Counter(), collections.Counter()
    for w in _AR_LETTERS.findall(_AR_SAMPLE):
        s = "^" + w + "$"
        for a, b in zip(s, s[1:]):
            pairs[a + b] += 1
            firsts[a] += 1
    return pairs, firsts


_AR_PAIRS, _AR_FIRSTS = _build_pairs()


def _pair_logp(w: str) -> float:
    s = "^" + w + "$"
    return sum(math.log((_AR_PAIRS[a + b] + 0.5) / (_AR_FIRSTS[a] + 20.0)) for a, b in zip(s, s[1:]))


def _edge_rules(w: str) -> int:
    """Letters that only stand at one end of a word: "ال" starts words, "ة"/"ى" end them; no word starts with ة/ى/ئ."""
    sc = 0
    if len(w) >= 3 and w.startswith("ال"):
        sc += 1
    if len(w) >= 4 and w.endswith("لا"):
        sc -= 1
    if w[-1] in "ةى":
        sc += 1
    if w[0] in "ةىئ":
        sc -= 1
    return sc


def arabic_order_score(text: str) -> float:
    """How much `text` looks like Arabic in normal (logical) order compared with the same words reversed:
    > 0 = logical order, < 0 = reversed (e.g. "ئراوطال جرخم" instead of "مخرج الطوارئ"), 0 = cannot tell.
    Combines known sign words, word-edge letters and letter-pair statistics."""
    score = 0.0
    for w in _AR_LETTERS.findall(text):
        if len(w) < 2:
            continue
        r = w[::-1]
        if w == r:
            continue
        score += 4.0 * ((w in _AR_LEXICON) - (r in _AR_LEXICON))
        score += 3.0 * (_edge_rules(w) - _edge_rules(r))
        score += _pair_logp(w) - _pair_logp(r)
    return score


def fix_arabic_order(texts: List[str], mode) -> List[str]:
    """mode True = always reverse Arabic runs, False = never, "auto" = reverse only when the reversed reading looks
    more like Arabic. One decision for all lines of one OCR pass, so the lines of a sign stay consistent.
    "auto" exists because EasyOCR's output order changed between installs (reversed on one PC, correct on another)."""
    if mode is True:
        return [visual_to_logical(t) for t in texts]
    if mode != "auto":
        return list(texts)
    # Some readers keep the lam-alef ligature as one glyph, so the article "ال" can come back as "لا" inside
    # reversed text ("ئراوطال" -> "لاطوارئ" for "الطوارئ"). Only that word-initial article case is undone.
    def best_word(w: str) -> str:
        if len(w) >= 4 and w.startswith("لا"):
            alt = "ال" + w[2:]
            if arabic_order_score(alt) > arabic_order_score(w):
                return alt
        return w
    rev = [re.sub(r"[\u0621-\u064A]+", lambda m: best_word(m.group(0)), visual_to_logical(t)) for t in texts]
    return rev if sum(arabic_order_score(t) for t in rev) > sum(arabic_order_score(t) for t in texts) else list(texts)


def join_ar(parts: List[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return "، ".join(parts[:-1]) + " و" + parts[-1]


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
@dataclass
class VisionConfig:
    yoloe_weights: str = "yoloe-26n-seg.pt"         # zero-shot YOLOE-26n: open vocabulary + masks
    # our fine-tuned YOLOE-26n (v7 notebook: COCO + Open Images + obstacles-dataset). None = zero-shot only
    trained_weights: Optional[str] = None
    trained_classes_json: Optional[str] = None        # noor_classes.json from the v7 notebook (per-class thresholds)
    auto_trained: bool = True                         # no trained_weights given -> use noor_yoloe26n.pt if it is in the folder
    imgsz: int = 640
    conf: float = 0.25                    # global floor; per-class overrides below
    class_conf: Dict[str, float] = field(default_factory=lambda: {"stairs": 0.20, "door": 0.30, "hole": 0.40,
                                                                  "threshold": 0.40})
    nms_iou: float = 0.5
    max_extra_prompts: int = 40           # new object names from the NLU are added to the vocabulary (LRU)
    report_classes: List[str] = field(default_factory=lambda: list(REPORT_DEFAULT))
    vehicle_veto: Tuple[str, ...] = ("bus", "truck", "car")
    inside_vehicle: float = 0.6           # door/stairs mostly inside a vehicle box = the vehicle's door
    min_side_frac: float = 0.03
    # optional specialist (our fine-tuned YOLOv8 v5) for stairs/door; None = YOLOE only (spec default)
    specialist_weights: Optional[str] = None
    specialist_classes: Tuple[str, ...] = ("stairs", "door")
    specialist_conf: Dict[str, float] = field(default_factory=lambda: {"stairs": 0.20, "door": 0.35})
    # depth: "metric_indoor" | "metric_outdoor" | "relative" | "midas" | "none"
    depth_mode: str = "metric_indoor"
    depth_models: Dict[str, str] = field(default_factory=lambda: {
        "metric_indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "metric_outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "relative": "depth-anything/Depth-Anything-V2-Small-hf"})
    depth_size: int = 518                 # Depth Anything native input size
    near_m: Tuple[float, float] = (1.0, 2.5)          # metric: very_close < 1.0 m <= close < 2.5 m <= far
    near_rel: Tuple[float, float] = (0.75, 0.50)      # relative closeness: very_close >= .75 > close >= .50
    meters_step: float = 0.5              # spoken metres are rounded (the estimate is not cm-accurate)
    # path / obstacles
    path_x: Tuple[float, float] = (0.30, 0.70)        # walking corridor (fraction of width)
    path_min_bottom: float = 0.45         # object must reach below this fraction of the height
    obstacle_near_m: float = 2.0
    obstacle_near_rel: float = 0.55
    # BLIP / OCR
    use_blip: bool = True
    blip_model: str = "Salesforce/blip-image-captioning-base"
    ocr_engine: str = "easyocr"           # "easyocr" | "paddle" (PaddleOCR 3.x, PP-OCRv5 Arabic) - pick with compare_ocr.py
    ocr_langs: Tuple[str, ...] = ("ar", "en")
    ocr_min_conf: float = 0.50            # lines below this are treated as unclear and dropped
    ocr_good_enough: float = 0.85         # mean confidence above this on a good image -> no second pass
    # Arabic letter order per engine: "auto" (detect per image), True (always reverse), False (never)
    ocr_fix_rtl: Dict[str, object] = field(default_factory=lambda: {"easyocr": "auto", "paddle": "auto"})
    ocr_max_side: int = 1600              # first pass: downscale huge photos (speed)
    ocr_min_side: int = 800               # enhanced pass: upscale small text up to this shorter side
    ocr_max_upscale: float = 3.0
    ocr_textline_orientation: bool = True # PaddleOCR: fix upside-down lines (doc unwarping stays OFF: it distorts signs)
    # misc
    max_objects_spoken: int = 5
    device: Optional[str] = None          # None = cuda if available
    lazy_blip: bool = True
    lazy_ocr: bool = True


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def _device(pref: Optional[str]) -> str:
    if pref:
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def to_bgr(image) -> np.ndarray:
    """Accepts a BGR numpy array, a path, raw bytes (JPEG/PNG) or a PIL image."""
    if image is None:
        raise ValueError("no image")
    if isinstance(image, np.ndarray):
        img = image
    elif isinstance(image, (bytes, bytearray, memoryview)):
        img = cv2.imdecode(np.frombuffer(bytes(image), np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(image, (str, os.PathLike)):
        if not os.path.isfile(str(image)):
            raise ValueError(f"file not found: {image}")
        # np.fromfile + imdecode also works for Windows paths with Arabic / non-ASCII characters (cv2.imread does not)
        img = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
    else:                                                      # PIL
        img = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    if img is None or img.ndim not in (2, 3) or img.size == 0:
        raise ValueError("invalid image")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def inside_frac(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def box_iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def box_mask(bbox, h: int, w: int, shrink: float = 0.18) -> np.ndarray:
    """Inner part of a box (no segmentation mask available): less background in the colour estimate."""
    x1, y1, x2, y2 = bbox
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    m = np.zeros((h, w), bool)
    m[max(0, int(y1 + dy)):max(0, int(y2 - dy)), max(0, int(x1 + dx)):max(0, int(x2 - dx))] = True
    return m


def position_of(cx: float, w: int) -> str:
    return "left" if cx < w / 3 else ("center" if cx < 2 * w / 3 else "right")


def direction_of(cx: float, w: int) -> str:
    """5 zones used by hybrid_responder.py: left | slight_left | center | slight_right | right."""
    f = cx / max(w, 1)
    return ("left" if f < 0.2 else "slight_left" if f < 0.4 else "center" if f < 0.6
            else "slight_right" if f < 0.8 else "right")


# ----------------------------------------------------------------------------------------------
# Colour naming (OpenCV)
# ----------------------------------------------------------------------------------------------
def name_hsv(h: float, s: float, v: float) -> str:
    """OpenCV HSV (H 0-179, S/V 0-255) -> basic colour name."""
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 200 else "gray"
    if s < 90 and v > 170 and 8 <= h < 30:
        return "beige"
    if 5 <= h < 25 and v < 150:
        return "brown"
    if h < 8 or h >= 170:
        return "pink" if (s < 120 and v > 170) else "red"
    if h < 20:
        return "orange"
    if h < 33:
        return "yellow"
    if h < 85:
        return "green"
    if h < 100:
        return "turquoise"
    if h < 130:
        return "blue"
    if h < 150:
        return "purple"
    return "pink"


def dominant_colors(bgr: np.ndarray, mask: Optional[np.ndarray] = None, k: int = 3, max_px: int = 6000,
                    seed: int = 0) -> List[Tuple[str, float]]:
    """[(colour_name, fraction)] from k-means in Lab over the masked pixels, merged by name."""
    if mask is not None:
        m = mask.astype(np.uint8)
        if m.sum() > 400:                                    # erode: drop background bleeding at the edges
            m = cv2.erode(m, np.ones((5, 5), np.uint8), iterations=1) if m.sum() > 2000 else m
        px = bgr[m.astype(bool)]
    else:
        px = bgr.reshape(-1, 3)
    if len(px) < 30:
        return []
    if len(px) > max_px:
        px = px[np.random.default_rng(seed).choice(len(px), max_px, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    k = int(min(k, max(1, len(px) // 50)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k).astype(float)
    out: Dict[str, float] = {}
    for c, n in zip(centers, counts):
        bgr_c = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_LAB2BGR)[0, 0]
        h, s, v = cv2.cvtColor(np.uint8([[bgr_c]]), cv2.COLOR_BGR2HSV)[0, 0]
        name = name_hsv(float(h), float(s), float(v))
        out[name] = out.get(name, 0.0) + n / counts.sum()
    return sorted(((n, round(f, 3)) for n, f in out.items()), key=lambda t: -t[1])


# ----------------------------------------------------------------------------------------------
# Depth backends
# ----------------------------------------------------------------------------------------------
class DepthEstimator:
    """Wraps Depth Anything V2 (metric or relative), MiDaS, or nothing.

    predict(bgr) -> (map HxW float32, kind) where kind is "metric" (metres, larger = farther)
    or "relative" (0..1 closeness, larger = closer) or None.
    """

    def __init__(self, cfg: VisionConfig, device: str):
        self.cfg, self.device = cfg, device
        self.mode, self.kind, self.model_name, self.error = "none", None, None, None
        self._pipe = self._midas = None
        order = [cfg.depth_mode] + [m for m in ("relative", "midas") if m != cfg.depth_mode]
        for mode in order:
            if mode == "none":
                break
            try:
                self._load(mode)
                self.mode = mode
                break
            except Exception as e:                            # keep going down the fallback chain
                self.error = f"{mode}: {type(e).__name__}: {e}"

    def _load(self, mode: str):
        if mode == "midas":
            import torch
            self._midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).to(self.device).eval()
            self._midas_tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).small_transform
            self.kind, self.model_name = "relative", "MiDaS_small"
            return
        from transformers import pipeline
        name = self.cfg.depth_models[mode]
        self._pipe = pipeline("depth-estimation", model=name, device=0 if self.device == "cuda" else -1)
        self.kind, self.model_name = ("metric" if mode.startswith("metric") else "relative"), name

    @property
    def available(self) -> bool:
        return self.kind is not None

    def predict(self, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if not self.available:
            return None, None
        h, w = bgr.shape[:2]
        if self._midas is not None:
            import torch
            with torch.no_grad():
                x = self._midas_tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(self.device)
                d = self._midas(x).squeeze().float().cpu().numpy()
        else:
            from PIL import Image
            out = self._pipe(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            d = out["predicted_depth"]
            d = d.squeeze().float().cpu().numpy() if hasattr(d, "cpu") else np.asarray(d, np.float32).squeeze()
        d = cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if self.kind == "relative":                           # disparity -> 0..1 closeness per frame
            lo, hi = np.percentile(d, 2), np.percentile(d, 98)
            d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        return d, self.kind


# ----------------------------------------------------------------------------------------------
# OCR (read_text): EasyOCR or PaddleOCR + image-quality check + enhance-and-retry
# ----------------------------------------------------------------------------------------------
def _script_counts(text: str) -> Tuple[int, int]:
    return sum(_is_ar(c) for c in text), sum(c.isascii() and c.isalpha() for c in text)


def analyze_quality(img: np.ndarray, cfg: "VisionConfig") -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    q = {"blur_score": round(blur, 1), "brightness": round(float(gray.mean()), 1), "contrast": round(float(gray.std()), 1)}
    q.update(is_blurry=blur < 100.0, is_dark=q["brightness"] < 60, is_low_contrast=q["contrast"] < 40,
             is_small=min(gray.shape) < cfg.ocr_min_side)
    return q


def enhance_for_ocr(img: np.ndarray, cfg: "VisionConfig") -> Tuple[np.ndarray, float]:
    """Upscale small text, denoise, local contrast (CLAHE), sharpen. Returns (image, scale)."""
    scale = 1.0
    h, w = img.shape[:2]
    if min(h, w) < cfg.ocr_min_side:
        scale = min(cfg.ocr_max_upscale, cfg.ocr_min_side / min(h, w), (2.0e6 / (h * w)) ** 0.5)  # <= ~2 MP
        scale = max(scale, 1.0)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.bilateralFilter(img, 7, 50, 50)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    img = cv2.addWeighted(img, 1.6, cv2.GaussianBlur(img, (0, 0), 3), -0.6, 0)
    return img, scale


def order_lines(lines: List[dict]) -> List[dict]:
    """Rows top-to-bottom; inside a row right-to-left for Arabic, left-to-right for Latin."""
    if not lines:
        return lines
    hts = sorted(l["bbox"][3] - l["bbox"][1] for l in lines)
    tol = 0.6 * max(hts[len(hts) // 2], 1.0)
    rows: List[List[dict]] = []
    for l in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
        cy = (l["bbox"][1] + l["bbox"][3]) / 2
        if rows and abs(cy - np.mean([(r["bbox"][1] + r["bbox"][3]) / 2 for r in rows[-1]])) <= tol:
            rows[-1].append(l)
        else:
            rows.append([l])
    out = []
    for row in rows:
        rtl = sum(l["script"] == "arabic" for l in row) > len(row) / 2
        out += sorted(row, key=lambda l: -l["bbox"][2] if rtl else l["bbox"][0])
    return out


class TextReader:
    """One OCR pass = Arabic + English readers merged by script (not by raw confidence: the English model is often
    confidently wrong on Arabic). A second pass on an enhanced image runs only when the photo is poor or the
    first result is weak; the better pass wins."""

    def __init__(self, cfg: "VisionConfig", device: str):
        self.cfg, self.engine = cfg, cfg.ocr_engine
        gpu = device == "cuda"
        if self.engine == "paddle":
            from paddleocr import PaddleOCR
            kw = dict(use_doc_orientation_classify=False, use_doc_unwarping=False,
                      use_textline_orientation=cfg.ocr_textline_orientation)
            self.readers = {lang: PaddleOCR(lang=lang, **kw) for lang in cfg.ocr_langs}
        else:
            import easyocr
            self.readers = {"mixed": easyocr.Reader(list(cfg.ocr_langs), gpu=gpu, verbose=False)}
            if "en" in cfg.ocr_langs and len(cfg.ocr_langs) > 1:
                self.readers["en"] = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        mode = cfg.ocr_fix_rtl.get(self.engine, "auto")
        self.fix_rtl = mode if mode == "auto" else bool(mode)

    # -- one engine call -> [{"text", "confidence", "bbox"[x1,y1,x2,y2], "reader"}]
    def _raw(self, img: np.ndarray) -> List[dict]:
        items = []
        if self.engine == "paddle":
            for lang, reader in self.readers.items():
                for res in reader.predict(img):
                    for text, conf, poly in zip(res.get("rec_texts", []), res.get("rec_scores", []), res.get("rec_polys", [])):
                        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
                        items.append({"text": str(text).strip(), "confidence": float(conf), "reader": lang,
                                      "bbox": [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]})
        else:
            for box, text, conf in self.readers["mixed"].readtext(img):
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                items.append({"text": str(text).strip(), "confidence": float(conf), "reader": "mixed",
                              "bbox": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]})
        return [i for i in items if i["text"]]

    def _merge(self, items: List[dict], img: np.ndarray) -> List[dict]:
        """Same region read by several readers -> decide the region's script first, then keep that reader.
        If the Arabic reader sees mostly Arabic letters there, the region is Arabic (whatever the English reader's
        confidence); otherwise it is Latin and the English reader wins."""
        groups: List[List[dict]] = []
        for it in sorted(items, key=lambda it: -it["confidence"]):
            for g in groups:
                if any(box_iou(it["bbox"], k["bbox"]) >= 0.5 for k in g):
                    g.append(it); break
            else:
                groups.append([it])
        kept: List[dict] = []
        for g in groups:
            def is_ar(it):
                a, l = _script_counts(it["text"]); return a > l
            arabic = [it for it in g if it["reader"] in ("ar", "mixed") and is_ar(it)]
            latin = [it for it in g if it["reader"] in ("en", "mixed") and not is_ar(it)]
            pool = arabic or latin or g
            kept.append(max(pool, key=lambda it: it["confidence"]))
        if self.engine == "easyocr" and "en" in self.readers:  # Latin line read by the mixed model -> re-read in English
            for it in kept:
                ar, la = _script_counts(it["text"])
                if la >= max(1, ar):
                    x1, y1, x2, y2 = map(int, it["bbox"])
                    crop = img[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2]
                    alt = self.readers["en"].readtext(crop) if crop.size else []
                    if alt:
                        t2 = " ".join(str(a[1]) for a in alt).strip(); c2 = float(np.mean([a[2] for a in alt]))
                        if t2 and c2 >= it["confidence"] * 0.9:
                            it["text"], it["confidence"] = t2, c2
        return kept

    def _pass(self, img: np.ndarray, scale: float) -> List[dict]:
        lines = []
        for it in self._merge(self._raw(img), img):
            if it["confidence"] < self.cfg.ocr_min_conf:
                continue
            ar, la = _script_counts(it["text"])
            lines.append({"text": it["text"], "confidence": round(it["confidence"], 3),
                          "bbox": [round(v / scale, 1) for v in it["bbox"]],
                          "script": "arabic" if ar > la else "latin"})
        arabic = [l for l in lines if l["script"] == "arabic"]
        for l, t in zip(arabic, fix_arabic_order([l["text"] for l in arabic], self.fix_rtl)):
            l["text"] = t
        return order_lines(lines)

    def read(self, bgr: np.ndarray) -> dict:
        img, scale = bgr, 1.0
        if max(img.shape[:2]) > self.cfg.ocr_max_side:
            scale = self.cfg.ocr_max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        quality = analyze_quality(img, self.cfg)
        lines = self._pass(img, scale)
        mean = float(np.mean([l["confidence"] for l in lines])) if lines else 0.0
        enhanced = False
        empty = quality["contrast"] < 8                       # flat image: nothing that could be text
        bad_light = quality["is_blurry"] or quality["is_dark"] or quality["is_low_contrast"]
        retry = (not lines) or (bad_light and mean < self.cfg.ocr_good_enough) or (quality["is_small"] and mean < 0.6)
        if not empty and retry:                              # second pass only when it is likely to help (CPU time)
            img2, s2 = enhance_for_ocr(img, self.cfg)
            lines2 = self._pass(img2, scale * s2)
            if sum(l["confidence"] for l in lines2) > sum(l["confidence"] for l in lines):
                lines, enhanced = lines2, True
        return {"lines": lines, "text": " ".join(l["text"] for l in lines), "enhanced": enhanced,
                "image_quality": quality, "engine": self.engine}


# ----------------------------------------------------------------------------------------------
# The processor
# ----------------------------------------------------------------------------------------------
class VisionProcessor:
    def __init__(self, cfg: Optional[VisionConfig] = None, load_depth: bool = True):
        from ultralytics import YOLOE, YOLO
        self.cfg = cfg or VisionConfig()
        self.device = _device(self.cfg.device)
        self.det = YOLOE(self.cfg.yoloe_weights)
        self._emb: Dict[str, object] = {}                     # prompt -> text embedding (cached)
        self._prompt_to_label = {v[0]: k for k, v in VOCAB.items()}
        self._extra: List[str] = []                           # prompts added at runtime (LRU)
        self._set_vocab(list(VOCAB))
        self.specialist = YOLO(self.cfg.specialist_weights) if self.cfg.specialist_weights else None
        self.trained, self.trained_names, self.trained_conf = None, set(), {}
        if not self.cfg.trained_weights and self.cfg.auto_trained:      # our trained model sitting next to the code / cwd
            here = os.path.dirname(os.path.abspath(__file__))
            found = next((os.path.join(d, f) for d in (os.getcwd(), here) for f in ("noor_yoloe26n.pt", "noor_yoloe26s.pt")
                          if os.path.exists(os.path.join(d, f))), None)
            if found:
                self.cfg.trained_weights = found
                print(f"[noor_vision] using trained detector {found}")
        if not self.cfg.trained_weights:
            print("[noor_vision] WARNING: no trained detector (noor_yoloe26n.pt) -> ZERO-SHOT YOLOE-26n only. "
                  "Doors / stairs are found far less often. Pass --weights noor_yoloe26n.pt")
        if self.cfg.trained_weights:
            self.trained = YOLO(self.cfg.trained_weights)
            self.trained_names = set(self.trained.names.values())
            js = self.cfg.trained_classes_json
            if js is None:
                cand = os.path.join(os.path.dirname(os.path.abspath(self.cfg.trained_weights)), "noor_classes.json")
                js = cand if os.path.exists(cand) else None
            if js and os.path.exists(js):
                import json as _json
                self.trained_conf = {k: float(v) for k, v in _json.load(open(js, encoding="utf-8")).get("class_conf", {}).items()}
        self.depth = DepthEstimator(self.cfg, self.device) if load_depth else DepthEstimator(
            VisionConfig(depth_mode="none"), self.device)
        self._blip = self._ocr = self._ocr_en = None
        if not self.cfg.lazy_blip and self.cfg.use_blip:
            self._load_blip()
        if not self.cfg.lazy_ocr:
            self._load_ocr()
        self.warmup()

    # ---------------- models ----------------
    def _embed(self, prompts: List[str]):
        import torch
        new = [p for p in prompts if p not in self._emb]
        if new:
            pe = self.det.get_text_pe(new)                    # (1, N, D)
            for i, p in enumerate(new):
                self._emb[p] = pe[:, i:i + 1]
        return torch.cat([self._emb[p] for p in prompts], dim=1)

    def _set_vocab(self, labels: List[str]):
        prompts = [VOCAB[l][0] if l in VOCAB else l for l in labels] + self._extra
        prompts = list(dict.fromkeys(prompts))
        self.det.set_classes(prompts, self._embed(prompts))
        self._prompts = prompts

    def ensure_label(self, label: str) -> str:
        """Make sure YOLOE can detect `label` (adds an unseen object name as a new text prompt)."""
        if label in VOCAB or label in STUFF or label in getattr(self, "trained_names", ()):
            return label
        prompt = label.replace("_", " ").strip().lower()
        if prompt in self._prompts:
            return prompt
        self._extra.append(prompt)
        if len(self._extra) > self.cfg.max_extra_prompts:
            self._extra.pop(0)
        self._prompt_to_label[prompt] = prompt
        self._set_vocab(list(VOCAB))
        return prompt

    def _load_blip(self):
        from transformers import BlipForConditionalGeneration, BlipProcessor
        self._blip_proc = BlipProcessor.from_pretrained(self.cfg.blip_model)
        self._blip = BlipForConditionalGeneration.from_pretrained(self.cfg.blip_model).to(self.device).eval()

    def _load_ocr(self):
        self._ocr = TextReader(self.cfg, self.device)

    def warmup(self):
        dummy = np.zeros((480, 640, 3), np.uint8)
        self.detect(dummy)
        if self.depth.available:
            self.depth.predict(dummy)

    def model_info(self) -> dict:
        return {"detector": self.cfg.trained_weights or self.cfg.yoloe_weights,
                "open_vocab": self.cfg.yoloe_weights, "specialist": self.cfg.specialist_weights,
                "depth": self.depth.model_name, "depth_kind": self.depth.kind, "depth_error": self.depth.error,
                "blip": self.cfg.blip_model if self.cfg.use_blip else None, "ocr": f"{self.cfg.ocr_engine}:" + "+".join(self.cfg.ocr_langs),
                "device": self.device}

    # ---------------- detection ----------------
    def detect(self, bgr: np.ndarray, target: Optional[str] = None, need_masks: bool = False) -> List[dict]:
        """Trained detector for its classes; zero-shot YOLOE for other targets and for colour masks."""
        if self.trained is None:
            return self._detect_zero_shot(bgr)
        h, w = bgr.shape[:2]
        r = self.trained.predict(bgr, conf=min([self.cfg.conf] + list(self.trained_conf.values())), iou=self.cfg.nms_iou,
                                 imgsz=self.cfg.imgsz, device=self.device, verbose=False)[0]
        dets = []
        for b in r.boxes:
            label, conf = r.names[int(b.cls[0])], float(b.conf[0])
            if conf >= self.trained_conf.get(label, self.cfg.class_conf.get(label, self.cfg.conf)):
                dets.append({"label": label, "confidence": conf, "bbox": [float(v) for v in b.xyxy[0]], "mask": None,
                             "source": "trained"})
        zs = None
        if (target and target not in self.trained_names and target not in STUFF) or need_masks:
            zs = self._detect_zero_shot(bgr, raw=True)
        if zs is not None and target and target not in self.trained_names:
            dets += [d for d in zs if d["label"] == target]             # open vocabulary for untrained objects
        if zs is not None and need_masks:                               # masks (for colour) from the seg model
            for d in dets:
                if d["mask"] is None:
                    best = max(((box_iou(d["bbox"], z["bbox"]), z) for z in zs if z["mask"] is not None),
                               key=lambda t: t[0], default=(0, None))
                    if best[0] >= 0.5:
                        d["mask"] = best[1]["mask"]
        return self._filter(self._specialist(bgr, dets), w, h)

    def _detect_zero_shot(self, bgr: np.ndarray, raw: bool = False) -> List[dict]:
        h, w = bgr.shape[:2]
        r = self.det.predict(bgr, conf=min([self.cfg.conf] + list(self.cfg.class_conf.values())), iou=self.cfg.nms_iou,
                             imgsz=self.cfg.imgsz, device=self.device, retina_masks=True, verbose=False)[0]
        masks = r.masks.data.cpu().numpy() if r.masks is not None else None
        dets = []
        for i, b in enumerate(r.boxes):
            prompt = r.names[int(b.cls[0])]
            label = self._prompt_to_label.get(prompt, prompt)
            conf = float(b.conf[0])
            if conf < self.cfg.class_conf.get(label, self.cfg.conf):
                continue
            m = None
            if masks is not None and i < len(masks):
                m = masks[i] > 0.5
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            dets.append({"label": label, "confidence": conf, "bbox": [float(v) for v in b.xyxy[0]], "mask": m,
                         "source": "yoloe"})
        if raw:
            return dets
        return self._filter(self._specialist(bgr, dets), w, h)

    def _specialist(self, bgr, dets):
        if self.specialist is not None:
            dets = [d for d in dets if d["label"] not in self.cfg.specialist_classes]
            rs = self.specialist.predict(bgr, conf=min(self.cfg.specialist_conf.values()), imgsz=self.cfg.imgsz,
                                         device=self.device, verbose=False)[0]
            for b in rs.boxes:
                label = rs.names[int(b.cls[0])]
                if label in self.cfg.specialist_classes and float(b.conf[0]) >= self.cfg.specialist_conf.get(label, 0.3):
                    dets.append({"label": label, "confidence": float(b.conf[0]),
                                 "bbox": [float(v) for v in b.xyxy[0]], "mask": None, "source": "specialist"})
        return dets

    def _filter(self, dets: List[dict], w: int, h: int) -> List[dict]:
        vehicles = [d["bbox"] for d in dets if d["label"] in self.cfg.vehicle_veto]
        out = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            if d["label"] in ("stairs", "door"):
                if (x2 - x1) / w < self.cfg.min_side_frac or (y2 - y1) / h < self.cfg.min_side_frac:
                    continue
                if any(inside_frac(d["bbox"], v) >= self.cfg.inside_vehicle for v in vehicles if v is not d["bbox"]):
                    continue                                  # a "door" on a bus/car is the vehicle's door
            out.append(d)
        return out

    # ---------------- per-object geometry + depth ----------------
    def _enrich(self, d: dict, w: int, h: int, depth: Optional[np.ndarray], kind: Optional[str]) -> dict:
        x1, y1, x2, y2 = d["bbox"]
        o = {"label": d["label"], "label_ar": ar_name(d["label"]), "confidence": round(d["confidence"], 3),
             "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
             "position": position_of((x1 + x2) / 2, w), "area_ratio": round((x2 - x1) * (y2 - y1) / (w * h), 4),
             "closeness": None, "proximity": None, "distance_m": None, "source": d.get("source", "yoloe")}
        o["direction_ar"] = DIRECTION_AR[o["position"]]
        o["direction"] = direction_of((x1 + x2) / 2, w)       # 5 zones (hybrid_responder)
        o["conf"] = o["confidence"]                          # alias used by hybrid_responder
        o["in_path"] = self._in_path(o["bbox"], w, h)
        region = d.get("mask")
        if region is None or region.sum() < 20:
            region = np.zeros((h, w), bool)
            cx1, cy1 = int(x1 + 0.25 * (x2 - x1)), int(y1 + 0.25 * (y2 - y1))
            cx2, cy2 = int(x2 - 0.25 * (x2 - x1)), int(y2 - 0.25 * (y2 - y1))
            region[max(cy1, 0):max(cy2, cy1 + 1), max(cx1, 0):max(cx2, cx1 + 1)] = True
        if depth is not None and region.any():
            vals = depth[region]
            if kind == "metric":
                m = float(np.percentile(vals, 25))           # nearer part of the object
                o["distance_m"] = round(m, 2)
                o["proximity"] = "very_close" if m < self.cfg.near_m[0] else ("close" if m < self.cfg.near_m[1] else "far")
                o["closeness"] = round(float(np.clip(1 - m / 10.0, 0, 1)), 3)
            else:
                c = float(np.percentile(vals, 75))
                o["closeness"] = round(c, 3)
                o["proximity"] = "very_close" if c >= self.cfg.near_rel[0] else ("close" if c >= self.cfg.near_rel[1] else "far")
        else:                                                  # no depth: box size + bottom edge heuristic
            c = float(np.clip(0.55 * min(1.0, o["area_ratio"] * 4) + 0.45 * min(1.0, y2 / h), 0, 1))
            o["closeness"] = round(c, 3)
            o["proximity"] = "very_close" if c >= 0.75 else ("close" if c >= 0.5 else "far")
        o["proximity_ar"] = PROXIMITY_AR[o["proximity"]]
        o["_mask"] = d.get("mask")
        return o

    def _in_path(self, bbox, w, h) -> bool:
        """Box overlaps the walking corridor and reaches the lower part of the frame (where the user walks)."""
        x1, y1, x2, y2 = bbox
        px1, px2 = self.cfg.path_x[0] * w, self.cfg.path_x[1] * w
        overlap = max(0.0, min(x2, px2) - max(x1, px1)) / max(min(x2 - x1, px2 - px1), 1e-6)
        return overlap >= 0.3 and y2 / h >= self.cfg.path_min_bottom

    def _clear_ahead(self, depth, kind, w, h) -> Optional[float]:
        """Metres to the nearest surface straight ahead (metric depth only)."""
        if depth is None or kind != "metric":
            return None
        reg = depth[int(0.35 * h):int(0.75 * h), int(0.4 * w):int(0.6 * w)]
        return round(float(np.percentile(reg, 10)), 2) if reg.size else None

    def _spoken_meters(self, m: Optional[float]) -> Optional[str]:
        if m is None:
            return None
        step = self.cfg.meters_step
        v = max(step, round(m / step) * step)
        return f"{v:.1f}".rstrip("0").rstrip(".")

    def _distance_phrase(self, o: dict) -> str:
        if o.get("distance_m") is not None:
            return f"على بعد {self._spoken_meters(o['distance_m'])} متر"
        return o.get("proximity_ar") or ""

    # ---------------- main entry ----------------
    def process(self, image, nlu: Optional[dict] = None, frame_id=None, **overrides) -> dict:
        """image + NLU payload (IntentResult.to_dict() or {"intent", "entities"}) -> unified JSON."""
        t0 = time.perf_counter()
        nlu = dict(nlu or {})
        nlu.update(overrides)
        intent = nlu.get("command_id") or nlu.get("intent") or UNKNOWN
        entities = dict(nlu.get("entities") or {})
        res = self._base(intent, entities, frame_id)
        try:
            bgr = to_bgr(image)
        except Exception as e:
            res.update(status="error", error=f"invalid_image: {e}", answer_ar="لم أتمكن من قراءة صورة الكاميرا.")
            return self._finish(res, t0)
        h, w = bgr.shape[:2]
        res["image_size"] = [w, h]
        # hybrid_responder may answer these too, so the scene is still perceived (objects / distances / colours)
        if nlu.get("is_emergency") or intent == EMERGENCY:
            self._scene(bgr, res)                             # who/what is in the path -> "قف! سيارة أمامك..."
            res.update(status="emergency", answer_ar=None)
            return self._finish(res, t0)
        if nlu.get("needs_confirmation") and intent == UNKNOWN:
            raw = nlu.get("raw_intent")
            res.update(status="needs_confirmation", answer_ar=None, suggested_intent=raw,
                       suggested_canonical=nlu.get("suggested_canonical"))
            if raw in VISION_INTENTS:                         # responder may execute it implicitly ("فهمت: ...")
                self._run(raw, bgr, entities, res)
                res.update(status="needs_confirmation", answer_ar=None, found=None)
            return self._finish(res, t0)
        if intent not in VISION_INTENTS:
            res.update(status="unsupported_intent", answer_ar=None)
            return self._finish(res, t0)
        self._run(intent, bgr, entities, res)
        return self._finish(res, t0)

    def _run(self, intent, bgr, entities, res):
        try:
            getattr(self, intent)(bgr, entities, res)
        except Exception as e:                                # never crash the caller
            res.update(status="error", error=f"{type(e).__name__}: {e}", answer_ar="حدث خطأ أثناء تحليل الصورة.")

    def perceive(self, image, with_colors: bool = False, frame_id=None) -> dict:
        """Scene only (no intent): for hybrid_responder.monitor() hazard alerts, run every ~0.5-1 s."""
        res = self._base("monitor", {}, frame_id)
        try:
            bgr = to_bgr(image)
        except Exception as e:
            res.update(status="error", error=f"invalid_image: {e}")
            return self._finish(res, time.perf_counter())
        t0 = time.perf_counter()
        res["image_size"] = list(bgr.shape[1::-1])
        self._scene(bgr, res)
        if with_colors:
            res["_colors"] = True
        return self._finish(res, t0)

    def _base(self, intent, entities, frame_id) -> dict:
        target = entities.get("object")
        return {"schema_version": SCHEMA_VERSION, "frame_id": frame_id, "timestamp": time.time(), "intent": intent,
                "mode": entities.get("mode"), "target": target, "target_ar": ar_def(target) if target else None,
                "status": "ok", "found": None, "objects": [], "result": {},
                "slots": {"objects": None, "color": None, "text": None, "obj": ar_def(target) if target else None,
                          "meters": None, "direction": None, "obstacle": None},
                "answer_ar": None, "image_size": None, "timing_ms": {}, "models": self.model_info(), "error": None,
                # fields read by hybrid_responder.py
                "path_clear": None, "clear_ahead_m": None, "text": None}

    def _finish(self, res: dict, t0: float) -> dict:
        scene = res.pop("_scene", None)
        want_colors = res.pop("_colors", False) or res.get("intent") == "check_color" or \
            res.get("suggested_intent") == "check_color"
        if scene is not None:
            objs, depth, kind, bgr = scene
            h, w = bgr.shape[:2]
            if want_colors:                                   # colour of every object (responder picks one)
                for o in objs[:8]:
                    if "color_ar" not in o:
                        m = o.get("_mask")
                        if m is None:
                            m = box_mask(o["bbox"], h, w)
                        cols = dominant_colors(bgr, m)
                        o["color"] = cols[0][0] if cols else None
                        o["color_ar"] = COLOR_AR.get(o["color"]) if cols else None
            res["result"]["matches"] = res.get("objects") or []
            res["objects"] = self._public(objs)               # full scene, nearest first
            ca = self._clear_ahead(depth, kind, w, h)
            res["clear_ahead_m"] = ca
            near = [o for o in objs if o["in_path"] and (
                (o["distance_m"] is not None and o["distance_m"] <= self.cfg.obstacle_near_m) or
                (o["distance_m"] is None and (o["closeness"] or 0) >= self.cfg.obstacle_near_rel))]
            res["path_clear"] = not near and (ca is None or ca > self.cfg.obstacle_near_m * 0.6)
            tgt = res.get("target")
            if want_colors and not tgt and not res["objects"]:  # "ما لون هذا" + unknown thing (a shirt in the hand):
                cols = dominant_colors(bgr, box_mask([0.3 * w, 0.3 * h, 0.7 * w, 0.7 * h], h, w, shrink=0.0))
                if cols:                                      # colour of the centre of the frame as "الشيء"
                    res["objects"].append({"label": "object", "label_ar": "شيء", "confidence": 1.0, "conf": 1.0,
                                           "bbox": [0.3 * w, 0.3 * h, 0.7 * w, 0.7 * h], "position": "center",
                                           "direction": "center", "direction_ar": DIRECTION_AR["center"], "in_path": False,
                                           "distance_m": None, "proximity": None, "closeness": None,
                                           "color": cols[0][0], "color_ar": COLOR_AR[cols[0][0]], "source": "center_crop"})
            if tgt in STUFF and ca is not None:               # "الحيط": a pseudo-object the responder can talk about
                res["objects"].insert(0, {"label": tgt, "label_ar": STUFF[tgt][0], "confidence": 1.0, "conf": 1.0,
                                          "bbox": None, "position": "center", "direction": "center",
                                          "direction_ar": DIRECTION_AR["center"], "in_path": True,
                                          "distance_m": ca, "proximity": None, "closeness": None, "source": "depth"})
        for o in res.get("objects", []):
            o.pop("_mask", None)
        for o in res["result"].get("matches", []):
            o.pop("_mask", None)
        if res["result"].get("text"):
            res["text"] = res["result"]["text"]
        res["timing_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return res

    def _scene(self, bgr, res, need_depth=True):
        h, w = bgr.shape[:2]
        t = time.perf_counter()
        colour = res.get("intent") == "check_color" or res.get("suggested_intent") == "check_color"
        dets = self.detect(bgr, target=res.get("target"), need_masks=colour)
        res["timing_ms"]["detect"] = round((time.perf_counter() - t) * 1000, 1)
        depth = kind = None
        if need_depth and self.depth.available:
            t = time.perf_counter()
            depth, kind = self.depth.predict(bgr)
            res["timing_ms"]["depth"] = round((time.perf_counter() - t) * 1000, 1)
        res["result"]["depth_kind"] = kind
        res["result"]["distance_source"] = ("metric_depth_unvalidated" if kind == "metric" else
                                            ("relative_depth" if kind == "relative" else "box_heuristic"))
        objs = [self._enrich(d, w, h, depth, kind) for d in dets]
        objs.sort(key=lambda o: (o["distance_m"] is None, o["distance_m"] if o["distance_m"] is not None
                                 else -(o["closeness"] or 0)))        # nearest first (responder relies on it)
        res["_scene"] = (objs, depth, kind, bgr)
        return objs, depth, kind

    @staticmethod
    def _public(objs: List[dict]) -> List[dict]:
        return [{k: v for k, v in o.items() if k != "_mask"} for o in objs]

    def _target_objects(self, objs, target):
        return [o for o in objs if o["label"] == target]

    # ================= the 6 intents =================
    def describe_scene(self, bgr, ent, res):
        target = ent.get("object")
        if target and target not in STUFF:
            target = self.ensure_label(target)
        objs, depth, kind = self._scene(bgr, res)
        shown = [o for o in objs if o["label"] in self.cfg.report_classes or o["label"] == target
                 or o["label"] in VOCAB]
        res["objects"] = self._public(shown)
        mode = ent.get("mode")
        h, w = bgr.shape[:2]
        if mode == "nearest":
            if not shown:
                res.update(found=False, answer_ar="لا أرى أشياء واضحة أمامك.")
                return
            o = shown[0]
            res["result"]["nearest"] = self._public([o])[0]
            res["slots"].update(objects=o["label_ar"], obj=ar_def(o["label"]), direction=o["direction_ar"],
                                meters=self._spoken_meters(o["distance_m"]))
            res.update(found=True, answer_ar=f"أقرب شيء {o['label_ar']} {o['direction_ar']}، {self._distance_phrase(o)}.".replace("، .", "."))
            return
        if mode == "count":
            pool = [o for o in shown if o["label"] == target] if target else shown
            counts = {}
            for o in pool:
                counts[o["label"]] = counts.get(o["label"], 0) + 1
            res["result"]["counts"] = counts
            if target:
                n = counts.get(target, 0)
                res["found"] = n > 0
                res["answer_ar"] = f"أرى {ar_count(target, n)}." if n else f"لا يوجد {ar_name(target)} أمامك."
            else:
                total = sum(counts.values())
                res["found"] = total > 0
                parts = [ar_count(l, n) for l, n in sorted(counts.items(), key=lambda t: -t[1])]
                res["answer_ar"] = (f"أرى {total} أشياء: {join_ar(parts[:self.cfg.max_objects_spoken])}." if total > 2 else
                                    (f"أرى {join_ar(parts)}." if total else "لا أرى أشياء واضحة أمامك."))
            res["slots"]["objects"] = join_ar([ar_count(l, n) for l, n in counts.items()]) or None
            return
        if mode == "identify":
            cx, cy = w / 2, h / 2
            def score(o):
                x1, y1, x2, y2 = o["bbox"]
                contains = x1 <= cx <= x2 and y1 <= cy <= y2
                d = np.hypot((x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy) / np.hypot(w, h)
                return (contains, o["area_ratio"] - d)
            cand = sorted(shown, key=score, reverse=True)
            if cand:
                o = cand[0]
                res["result"]["identified"] = self._public([o])[0]
                res["slots"].update(objects=o["label_ar"], obj=ar_def(o["label"]))
                this = "هذه" if o["label_ar"].split()[0].endswith("ة") else "هذا"
                res.update(found=True, answer_ar=f"{this} {o['label_ar']}.")
            else:
                cap = self._caption(bgr, res)
                res.update(found=bool(cap), answer_ar="لا أستطيع تحديد الشيء بوضوح." if not cap else "لم أتعرف على الشيء بدقة.")
            return
        # default: full description
        groups: Dict[Tuple[str, str], int] = {}
        for o in shown:
            groups[(o["label"], o["position"])] = groups.get((o["label"], o["position"]), 0) + 1
        ordered = sorted(groups.items(), key=lambda kv: (-HAZARD_PRIORITY.get(kv[0][0], 1.0), -kv[1]))
        phrases = [f"{ar_count(l, n)} {DIRECTION_AR[p]}" for (l, p), n in ordered[:self.cfg.max_objects_spoken]]
        res["result"]["groups"] = [{"label": l, "position": p, "count": n} for (l, p), n in ordered]
        cap = self._caption(bgr, res) if (self.cfg.use_blip and (not shown or ent.get("caption", True))) else None
        res["slots"]["objects"] = join_ar(phrases) or None
        res["found"] = bool(shown)
        if shown:
            res["answer_ar"] = f"أرى {join_ar(phrases)}."
        else:
            res["answer_ar"] = "لا أرى أشياء واضحة أمامك."

    def _caption(self, bgr, res) -> Optional[str]:
        if not self.cfg.use_blip or getattr(self, "_blip_error", None):
            if getattr(self, "_blip_error", None):
                res["result"]["caption_error"] = self._blip_error
            return None
        try:
            t = time.perf_counter()
            if self._blip is None:
                try:
                    self._load_blip()
                except Exception as e:                        # do not retry a failed download on every frame
                    self._blip_error = f"{type(e).__name__}: {e}"
                    raise
            import torch
            from PIL import Image
            inputs = self._blip_proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self._blip.generate(**inputs, max_new_tokens=30)
            cap = self._blip_proc.decode(out[0], skip_special_tokens=True).strip()
            res["result"]["caption_en"] = cap
            res["timing_ms"]["blip"] = round((time.perf_counter() - t) * 1000, 1)
            return cap
        except Exception as e:
            res["result"]["caption_error"] = f"{type(e).__name__}: {e}"
            return None

    def check_color(self, bgr, ent, res):
        target = ent.get("object")
        h, w = bgr.shape[:2]
        if target and target not in STUFF:
            target = self.ensure_label(target)
        objs, _, _ = self._scene(bgr, res, need_depth=False)
        if target in STUFF:
            cand = []
        elif target:
            cand = self._target_objects(objs, target)
        else:                                                  # "ما لون هذا": the object at the centre
            cx, cy = w / 2, h / 2
            cand = sorted([o for o in objs if o["bbox"][0] <= cx <= o["bbox"][2] and o["bbox"][1] <= cy <= o["bbox"][3]],
                          key=lambda o: o["area_ratio"])       # smallest box containing the centre = the held object
        if target and not cand and target not in STUFF:
            res.update(found=False, status="not_found", answer_ar=f"لا أرى {ar_def(target)} لتحديد لونه.")
            return
        if cand:
            o = cand[0]
            mask = o.get("_mask")
            if mask is None:
                mask = box_mask(o["bbox"], h, w)
            region = "object_mask" if o.get("_mask") is not None else "object_box"
            res["objects"] = self._public([o])
        else:                                                  # nothing detected: central 40% crop
            mask = np.zeros((h, w), bool)
            mask[int(0.3 * h):int(0.7 * h), int(0.3 * w):int(0.7 * w)] = True
            region, o = "center_crop", None
        cols = dominant_colors(bgr, mask)
        if not cols:
            res.update(found=False, status="not_found", answer_ar="لم أتمكن من تحديد اللون.")
            return
        main = cols[0][0]
        second = cols[1][0] if len(cols) > 1 and cols[1][1] >= 0.25 else None
        color_ar = COLOR_AR[main] + (f" مع {COLOR_AR[second]}" if second else "")
        res["result"].update(color=main, color_ar=COLOR_AR[main], secondary=second,
                             secondary_ar=COLOR_AR.get(second) if second else None, palette=cols, region=region)
        res["slots"].update(color=color_ar, obj=ar_def(o["label"]) if o else res["slots"]["obj"])
        res["found"] = True
        res["answer_ar"] = f"اللون {color_ar}."

    def read_text(self, bgr, ent, res):
        t = time.perf_counter()
        if self._ocr is None:
            self._load_ocr()
        out = self._ocr.read(bgr)
        res["timing_ms"]["ocr"] = round((time.perf_counter() - t) * 1000, 1)
        res["result"].update(lines=out["lines"], enhanced=out["enhanced"], image_quality=out["image_quality"],
                             ocr_engine=out["engine"])
        if not out["lines"]:
            q = out["image_quality"]
            hint = " الصورة مظلمة." if q["is_dark"] else (" الصورة غير واضحة." if q["is_blurry"] else "")
            res.update(found=False, status="no_text", answer_ar="لم أجد نصاً واضحاً." + hint)
            return
        res["result"]["text"] = out["text"]
        res["slots"]["text"] = out["text"]
        res.update(found=True, answer_ar=f"مكتوب: {out['text']}.")

    def _stuff_distance(self, depth, kind, w, h):
        """Distance to a wall / surface straight ahead (no detector): centre-region depth."""
        reg = depth[int(0.35 * h):int(0.65 * h), int(0.4 * w):int(0.6 * w)]
        if kind == "metric":
            m = float(np.percentile(reg, 25))
            prox = "very_close" if m < self.cfg.near_m[0] else ("close" if m < self.cfg.near_m[1] else "far")
            return {"distance_m": round(m, 2), "proximity": prox}
        c = float(np.percentile(reg, 75))
        prox = "very_close" if c >= self.cfg.near_rel[0] else ("close" if c >= self.cfg.near_rel[1] else "far")
        return {"distance_m": None, "proximity": prox, "closeness": round(c, 3)}

    def check_distance(self, bgr, ent, res):
        target = ent.get("object")
        h, w = bgr.shape[:2]
        if target and target not in STUFF:
            target = self.ensure_label(target)
        objs, depth, kind = self._scene(bgr, res)
        if target in STUFF:
            if depth is None:
                res.update(found=False, status="no_depth", answer_ar="لا أستطيع تقدير المسافة الآن.")
                return
            info = self._stuff_distance(depth, kind, w, h)
            res["result"].update(info)
            name = ar_def(target)
            dist = f"على بعد {self._spoken_meters(info['distance_m'])} متر" if info["distance_m"] is not None else PROXIMITY_AR[info["proximity"]]
            res["slots"].update(obj=name, meters=self._spoken_meters(info["distance_m"]), direction=DIRECTION_AR["center"])
            res.update(found=True, answer_ar=f"{name} {dist}.")
            return
        pool = self._target_objects(objs, target) if target else [o for o in objs if o["position"] == "center"] or objs
        if not pool:
            name = ar_def(target) if target else "أي شيء"
            res.update(found=False, status="not_found", answer_ar=f"لا أرى {name} حالياً.")
            return
        o = pool[0]                                           # nearest match (objs sorted by closeness)
        res["objects"] = self._public([o])
        res["result"].update(distance_m=o["distance_m"], proximity=o["proximity"], closeness=o["closeness"])
        res["slots"].update(obj=ar_def(o["label"]), meters=self._spoken_meters(o["distance_m"]), direction=o["direction_ar"])
        res["found"] = True
        res["answer_ar"] = f"{ar_def(o['label'])} {o['direction_ar']}، {self._distance_phrase(o)}."

    def find_object(self, bgr, ent, res):
        target = ent.get("object")
        if not target:
            res.update(found=False, status="missing_target", answer_ar="ما الشيء الذي تبحث عنه؟")
            return
        if target in STUFF:
            return self.check_distance(bgr, ent, res)
        target = self.ensure_label(target)
        objs, _, _ = self._scene(bgr, res)
        pool = self._target_objects(objs, target)
        name = ar_def(target)
        if not pool:
            res.update(found=False, status="not_found", answer_ar=f"لا أرى {name} حالياً.")
            return
        o = pool[0]
        res["objects"] = self._public(pool)
        res["result"].update(count=len(pool), best=self._public([o])[0])
        res["slots"].update(obj=ar_def(o["label"]), direction=o["direction_ar"], meters=self._spoken_meters(o["distance_m"]))
        res["found"] = True
        more = f"، وأرى {ar_count(target, len(pool))} في المجمل" if len(pool) > 1 else ""
        res["answer_ar"] = f"{ar_def(o['label'])} {o['direction_ar']}، {self._distance_phrase(o)}{more}."

    def check_obstacles(self, bgr, ent, res):
        target = ent.get("object")
        h, w = bgr.shape[:2]
        if target and target not in STUFF:
            target = self.ensure_label(target)
        objs, depth, kind = self._scene(bgr, res)
        px1, px2 = self.cfg.path_x[0] * w, self.cfg.path_x[1] * w

        def in_path(o):
            x1, y1, x2, y2 = o["bbox"]
            overlap = max(0.0, min(x2, px2) - max(x1, px1)) / max(min(x2 - x1, px2 - px1), 1e-6)
            return overlap >= 0.3 and y2 / h >= self.cfg.path_min_bottom

        def is_near(o):
            if o["distance_m"] is not None:
                return o["distance_m"] <= self.cfg.obstacle_near_m
            return (o["closeness"] or 0) >= self.cfg.obstacle_near_rel

        if target:                                            # "هل في درج قدامي؟" -> that object only
            pool = self._target_objects(objs, target)
            res["objects"] = self._public(pool)
            name = ar_name(target)
            if not pool:
                res.update(found=False, answer_ar=f"لا يوجد {name} أمامك.")
                res["result"]["safe"] = True
                return
            o = pool[0]
            res["result"].update(safe=not (in_path(o) and is_near(o)), best=self._public([o])[0])
            res["slots"].update(obstacle=o["label_ar"], obj=ar_def(o["label"]), direction=o["direction_ar"],
                                meters=self._spoken_meters(o["distance_m"]))
            res["found"] = True
            res["answer_ar"] = f"نعم، يوجد {o['label_ar']} {o['direction_ar']}، {self._distance_phrase(o)}."
            return
        obstacles = []
        for o in objs:
            if o["label"] not in OBSTACLE_CLASSES and o["label"] in VOCAB:
                continue
            if in_path(o) and (is_near(o) or o["label"] in ("stairs", "hole")):
                urgency = HAZARD_PRIORITY.get(o["label"], 1.0) * (o["closeness"] or 0.5)
                obstacles.append((urgency, o))
        obstacles.sort(key=lambda t: -t[0])
        unknown_close = None
        if not obstacles and depth is not None:               # wall / unknown object right in front
            info = self._stuff_distance(depth, kind, w, h)
            near = (info["distance_m"] is not None and info["distance_m"] <= self.cfg.obstacle_near_m * 0.6) or \
                   (info["distance_m"] is None and info.get("closeness", 0) >= 0.9)
            if near:
                unknown_close = info
        res["objects"] = self._public([o for _, o in obstacles])
        if obstacles:
            o = obstacles[0][1]
            res["result"].update(safe=False, obstacles=len(obstacles), main=self._public([o])[0])
            res["slots"].update(obstacle=o["label_ar"], obj=ar_def(o["label"]), direction=o["direction_ar"],
                                meters=self._spoken_meters(o["distance_m"]))
            res["found"] = True
            res["answer_ar"] = f"انتبه، يوجد {o['label_ar']} {o['direction_ar']}، {self._distance_phrase(o)}."
        elif unknown_close:
            res["result"].update(safe=False, obstacles=1, main={"label": "unknown_obstacle", **unknown_close})
            res["slots"].update(obstacle="عائق", direction=DIRECTION_AR["center"],
                                meters=self._spoken_meters(unknown_close["distance_m"]))
            res["found"] = True
            res["answer_ar"] = "انتبه، يوجد عائق قريب أمامك."
        else:
            res["result"].update(safe=True, obstacles=0)
            res["found"] = False
            res["answer_ar"] = "الطريق آمن."


def draw(bgr: np.ndarray, out: dict) -> np.ndarray:
    """Debug overlay: boxes + the Arabic answer is not drawable with cv2, so the English label is used."""
    img = bgr.copy()
    for o in out.get("objects", []):
        x1, y1, x2, y2 = map(int, o["bbox"])
        col = (0, 0, 255) if o["label"] in ("stairs", "door", "hole") else (0, 170, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        dist = f"{o['distance_m']}m" if o.get("distance_m") is not None else (o.get("proximity") or "")
        cv2.putText(img, f"{o['label']} {o['confidence']:.2f} {o['position']} {dist}", (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return img
