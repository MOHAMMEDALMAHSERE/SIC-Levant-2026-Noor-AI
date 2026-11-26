# -*- coding: utf-8 -*-
"""
==========================================================================
 Hybrid Responder — الطبقة الأخيرة: قواعد (Rule-based) + LLM صغير
==========================================================================

المدخلات (قواميس JSON بسيطة، لتسهيل نقل المنطق لاحقاً إلى Kotlin/Swift):
    stt    = IntentResult.to_dict()   من blind_assistant_pipeline.py
    vision = VisionResult.to_dict()   من vision_model.py   (أو None)

المخرج: Reply(text, source, priority, interrupt, action, latency_ms)

--------------------------------------------------------------------------
 فلسفة التصميم (خفيفة وآمنة للجوال)
--------------------------------------------------------------------------
    المرحلة A — قواعد حتمية (< 1ms، بدون نموذج، بدون هلوسة):
        1) الطوارئ  (قف / خطر)                           -> رد فوري يقاطع الكلام
        2) حارس الأمان (عبور الشارع، طلب نجدة)           -> رد ثابت بدون LLM
        3) تأكيد نعم/لا                                   -> "هل تقصد ...؟"
        4) الأوامر المعروفة (وصف/لون/مسافة/بحث/عوائق)    -> جمل مبنية من حقائق الرؤية
        5) المجاملات (مرحبا/شكراً/كيف حالك)              -> ردود جاهزة
        6) مراقب الأخطار المستمر monitor(vision)         -> تنبيهات تلقائية مع منع التكرار
    المرحلة B — LLM صغير (فقط لما لا تنفع القواعد، وهذا نادر):
        - محادثة بسيطة، رد من جملة أو جملتين، مقيّد بحقائق «المشهد» فقط
        - ميزانية زمن صارمة + بث جملة بجملة للـ TTS + تحقق من لغة الرد
        - إن فشل/تأخر => رد احتياطي ثابت (لا صمت ولا هلوسة)

 لماذا هذا مناسب للجوال؟
    * أغلب التفاعلات لا تلمس الـ LLM أبداً => زمن أقل وبطارية أقل.
    * الوصف الحي للمشهد مبني بالقوالب من أرقام الرؤية، فلا يمكن أن «يخترع» غرضاً.
    * الـ LLM لا يُحمَّل إلا عند أول حاجة، ويُفرَّغ من الذاكرة بعد خمول.

--------------------------------------------------------------------------
 اختيار الـ LLM (GGUF Q4_K_M) — اختبر الاثنين على جمل شامية من عندك:
--------------------------------------------------------------------------
    * Qwen3-1.7B  (~1.1GB، مدعوم رسمياً للعربية، يناسب جوالات 6GB+)   <- الافتراضي
        اضبط llm_no_think=True لإلغاء وضع التفكير
    * Falcon-H1-Arabic 3B (الأقوى بالعربية واللهجات، لكن ~2GB+ ويحتاج 8GB RAM)
    * Gemma 3n/4 E2B عبر LiteRT-LM (أسرع على أندرويد بـ GPU/NPU، يتطلب Backend خاص)

 بيئة التشغيل على الجوال:
    * llama.cpp (نفس ملف GGUF يعمل على الحاسوب والأندرويد والآيفون)    <- LlamaCppBackend
    * LiteRT-LM (Google): Android/iOS مع GPU/NPU، يدعم Gemma وQwen3
    اكتب Backend بنفس الواجهة (stream) لأي منهما.

--------------------------------------------------------------------------
 الاستخدام
--------------------------------------------------------------------------
    python hybrid_responder.py --demo                       # سيناريوهات بدون نموذج
    python hybrid_responder.py --chat --model qwen3-1.7b-q4_k_m.gguf --no-think
        # محادثة لاختبار جودة العربية وزمن الرد للنموذج (يطبع كل رد وزمنه)

    from hybrid_responder import HybridResponder, LlamaCppBackend, needs_vision
    hybrid = HybridResponder(llm=LlamaCppBackend("qwen3-1.7b-q4_k_m.gguf"))

    def on_result(r):                                   # callback من blind_assistant_pipeline
        s = r.to_dict()
        v = vm.snapshot().to_dict() if needs_vision(s) else None
        reply = hybrid.respond(s, v, on_sentence=tts.speak)
        if reply.interrupt: tts.stop()                  # الطوارئ تقاطع الكلام الحالي

    # كل ~0.5 ثانية بالفريم الأخير (تنبيه تلقائي بدون أمر صوتي):
    alert = hybrid.monitor(vm.snapshot().to_dict())
    if alert: tts.speak(alert.text, interrupt=True)
"""

from __future__ import annotations

import argparse
import gc
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Iterator, List, Optional, Protocol, Tuple

logger = logging.getLogger("hybrid")

EMERGENCY = "emergency_stop"
UNKNOWN = "unknown"
VISION_COMMANDS = {"describe_scene", "check_color", "check_distance", "find_object",
                   "check_obstacles", "read_text"}


# ==========================================================================
# 1) الإعدادات
# ==========================================================================
@dataclass
class HybridConfig:
    # --- القواعد ---
    describe_max_objects: int = 4        # أقصى عدد أشياء في وصف المشهد (الأقرب أولاً)
    near_alert_m: float = 1.0            # شيء في الممر أقرب من هذا => تنبيه فوري
    vehicle_alert_m: float = 6.0         # مركبة في الممر أقرب من هذا => تنبيه فوري
    clear_ahead_alert_m: float = 0.7     # سطح أمامك أقرب من هذا => "توقف"
    clear_ahead_ok_m: float = 1.5        # أبعد من هذا (مع path_clear) => "لا أرى عوائق"
    alert_cooldown_s: float = 4.0        # لا نكرر نفس التنبيه قبل هذه المدة
    alert_closer_by_m: float = 0.5       # إلا إذا اقترب الشيء بهذا القدر
    sos_enabled: bool = False            # True فقط إذا طبّق تطبيقك action == "sos" فعلاً

    # --- LLM ---
    use_llm: bool = True
    llm_max_tokens: int = 48             # ردود قصيرة => أسرع وأخف
    llm_temperature: float = 0.3
    llm_first_token_s: float = 20.0      # مهلة أول رمز (تشمل تحميل النموذج لأول مرة)
    llm_budget_s: float = 6.0            # مهلة باقي التوليد بعد أول رمز            # أقصى انتظار للرد؛ بعده نقطع أو نستخدم الاحتياطي
    llm_max_sentences: int = 2
    llm_max_chars: int = 180
    llm_history_turns: int = 2           # عدد أدوار الحوار المحفوظة (صغير لتوفير الذاكرة)
    llm_history_idle_s: float = 90.0     # بعد هذا الخمول تُمسح ذاكرة الحوار
    llm_no_think: bool = False           # يُفعَّل تلقائياً لنماذج Qwen3           # True لـ Qwen3 فقط (يلحق /no_think برسالة المستخدم)
    implicit_min_conf: float = 0.45      # فوق هذا (مع STT جيد) ننفّذ أوامر المعلومات مباشرة مع ذكر ما فهمناه
    implicit_min_stt: float = 0.50
    target_memory_s: float = 90.0        # كم نتذكر "الشيء الأخير" لحلّ هو/هي/لونه/اسمه
    confirm_ttl_s: float = 30.0          # مهلة انتظار نعم/لا بعد "هل تقصد؟" (على مستوى الرد)
    llm_idle_unload_s: float = 300.0     # تفريغ النموذج من الذاكرة بعد هذا الخمول
    min_stt_conf_for_llm: float = 0.5    # نص STT ضعيف الثقة لا يُرسل للـ LLM (يُطلب تكراره)
    min_arabic_ratio: float = 0.6        # رد الـ LLM يجب أن يكون عربياً بنسبة كافية


# ==========================================================================
# 2) أدوات لغوية: تطبيع، أرقام، اتجاهات، أسماء
# ==========================================================================
_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")


def _norm(text: str) -> str:
    """تطبيع خفيف مطابق لمطبّع طبقة الـ STT (همزات/ياء/تاء مربوطة/ترقيم)."""
    t = _TASHKEEL.sub("", text or "")
    t = re.sub("[إأآٱ]", "ا", t).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def _phrase_re(phrases: List[str]) -> "re.Pattern[str]":
    return re.compile(r"(?<!\S)(?:" + "|".join(re.escape(_norm(p)) for p in phrases) + r")(?!\S)")


_YES = {_norm(w) for w in ["نعم", "ايوه", "ايوا", "اي", "اجل", "صح", "تمام", "اكيد", "طبعا", "اه", "يب", "ايه", "اجا", "صحيح"]}
_NO = {_norm(w) for w in ["لا", "لأ", "لاء", "كلا", "ابدا", "غلط", "مش", "ما"]}
_YN_FILLER = {_norm(w) for w in ["يا", "ي", "هو", "هاي", "هذا", "فعلا", "جدا", "الله", "بالضبط"]}


def parse_yes_no(text_norm: str) -> Optional[bool]:
    """قاموس مغلق: True=نعم، False=لا، None=ليس ردّ تأكيد."""
    toks = text_norm.split()
    if not toks or len(toks) > 3:
        return None
    yes = no = False
    for t in toks:
        if t in _YES:
            yes = True
        elif t in _NO:
            no = True
        elif t not in _YN_FILLER:
            return None
    return None if yes == no else yes


_NUM_AR = {3: "ثلاثة", 4: "أربعة", 5: "خمسة", 6: "ستة", 7: "سبعة", 8: "ثمانية", 9: "تسعة", 10: "عشرة"}


def distance_phrase(d: Optional[float]) -> Optional[str]:
    """مسافة منطوقة بالعربية، مقرّبة لأقرب نصف متر (دقة أعلى مضلِّلة للمستخدم)."""
    if d is None:
        return None
    if d < 0.4:
        return "أقل من نصف متر"
    h = round(d * 2) / 2
    if h > 10:
        return "أكثر من عشرة أمتار"
    whole, half = int(h), (h - int(h)) >= 0.5
    if whole == 0:
        return "نصف متر"
    if whole == 1:
        return "متر ونصف" if half else "متر واحد"
    base = "مترين" if whole == 2 else f"{_NUM_AR[whole]} أمتار"
    return base + (" ونصف" if half else "")


# عبارات الاتجاه (من كود direction في vision_model) بصياغة تقبل "على بعد" بعدها
DIRECTION_AR = {"left": "إلى يسارك", "slight_left": "أمامك قليلاً إلى اليسار", "center": "أمامك",
                "slight_right": "أمامك قليلاً إلى اليمين", "right": "إلى يمينك"}

# صيغة المعرّف للأسماء المركّبة (الباقي: "ال" + الاسم، أو "ال" لكل كلمة)
_DEFINITE_OVERRIDES = {
    "دراجة هوائية": "الدراجة الهوائية", "دراجة نارية": "الدراجة النارية", "إشارة مرور": "إشارة المرور",
    "صنبور إطفاء": "صنبور الإطفاء", "إشارة قف": "إشارة القف", "عداد مواقف": "عداد المواقف",
    "حقيبة ظهر": "حقيبة الظهر", "حقيبة يد": "حقيبة اليد", "حقيبة سفر": "حقيبة السفر",
    "جهاز تحكم": "جهاز التحكم", "لوحة مفاتيح": "لوحة المفاتيح", "فرشاة أسنان": "فرشاة الأسنان",
    "مجفف شعر": "مجفف الشعر", "مضرب تنس": "مضرب التنس", "قرص طائر": "القرص الطائر",
    "لوح تزلج": "لوح التزلج", "لوح أمواج": "لوح الأمواج", "حاسوب محمول": "الحاسوب المحمول",
    "حمار وحشي": "الحمار الوحشي", "كأس نبيذ": "كأس النبيذ",
}


def definite(label_ar: str) -> str:
    if label_ar in _DEFINITE_OVERRIDES:
        return _DEFINITE_OVERRIDES[label_ar]
    return " ".join(w if w.startswith("ال") else "ال" + w for w in label_ar.split())


# كيانات الـ STT -> أصناف YOLO (COCO). ما ليس هنا غير مدعوم في الرؤية الحالية.
ENTITY_TO_LABELS: Dict[str, List[str]] = {
    "chair": ["chair"], "table": ["dining table"], "car": ["car", "truck", "bus"],
    "person": ["person"], "phone": ["cell phone"], "bag": ["backpack", "handbag", "suitcase"],
    "bed": ["bed"], "sofa": ["couch"], "cup": ["cup", "wine glass"], "fridge": ["refrigerator"],
    "screen": ["tv", "laptop"], "computer": ["laptop"], "bottle": ["bottle"],
    "bicycle": ["bicycle", "motorcycle"], "dog": ["dog"], "cat": ["cat"], "bus": ["bus"],
    "book": ["book"], "plant": ["potted plant"], "desk": ["dining table"],
}
ENTITY_AR: Dict[str, str] = {
    "chair": "الكرسي", "table": "الطاولة", "door": "الباب", "stairs": "الدرج", "car": "السيارة",
    "person": "الشخص", "wall": "الجدار", "window": "النافذة", "key": "المفتاح", "phone": "الهاتف",
    "bag": "الحقيبة", "bed": "السرير", "sofa": "الكنبة", "elevator": "المصعد", "cup": "الكوب",
    "fridge": "الثلاجة", "screen": "الشاشة", "computer": "الحاسوب", "bottle": "الزجاجة",
    "threshold": "العتبة", "hole": "الحفرة",
    "bicycle": "الدراجة", "dog": "الكلب", "cat": "القطة", "bus": "الحافلة", "book": "الكتاب",
    "plant": "النبتة", "desk": "المكتب", "tree": "الشجرة", "wardrobe": "الخزانة",
}
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def needs_vision(stt: dict) -> bool:
    """هل يلزم تشغيل نموذج الرؤية لهذه النتيجة؟ (يوفّر طاقة الجوال عند المحادثة)."""
    return bool(stt.get("is_emergency")) or stt.get("command_id") in VISION_COMMANDS


def smooth_vision(history: List[dict], latest: dict) -> dict:
    """
    تنعيم المسافات: وسيط آخر N لقطات لنفس (الصنف، الاتجاه) كي لا تقفز المسافة 1.5 <-> 2 م بين سؤال وآخر.
    history: قائمة لقطات سابقة (من الأقدم)؛ لا تُعدَّل. التنبيهات الخطرة تبقى على القيمة الأحدث.
    """
    out = dict(latest)
    objs = []
    for o in latest.get("objects") or []:
        o2 = dict(o)
        if o.get("distance_m") is not None:
            vals = [o["distance_m"]]
            for h in history:
                for p in h.get("objects") or []:
                    if (p.get("label") == o.get("label") and p.get("direction") == o.get("direction")
                            and p.get("distance_m") is not None):
                        vals.append(p["distance_m"])
                        break
            if len(vals) >= 3:
                vals.sort()
                o2["distance_m"] = round(vals[len(vals) // 2], 2)
        objs.append(o2)
    out["objects"] = objs
    return out


# ==========================================================================
# 3) الرد
# ==========================================================================
@dataclass
class Reply:
    text: str
    source: str                        # rule | guard | smalltalk | llm | fallback | alert
    priority: str = "normal"           # emergency | normal
    interrupt: bool = False            # True: أوقف الكلام الحالي وانطق هذا فوراً
    action: Optional[str] = None       # None | "stop" | "sos"
    rule: Optional[str] = None         # اسم القاعدة (للتتبع)
    latency_ms: float = 0.0
    used_llm: bool = False


# ==========================================================================
# 4) المرحلة A: محرّك القواعد
# ==========================================================================
class RuleEngine:
    _SOS = _phrase_re(["نجده", "ساعدوني", "اسعاف", "انقذوني", "اطلب الاسعاف", "اتصل بالاسعاف",
                       "اتصل بالطوارئ", "احتاج مساعده عاجله", "انا في خطر"])
    _CROSS_VERB = _phrase_re(["اعبر", "اعدي", "نعبر", "اقطع", "عبور", "اعبرها", "اقطعها"])
    _CROSS_NOUN = _phrase_re(["الشارع", "شارع", "الطريق السريع", "الاشاره", "الاشارة", "الطريق"])
    _SMALLTALK: List[Tuple["re.Pattern[str]", str, str]] = [
        (_phrase_re(["مرحبا", "اهلا", "هلا", "السلام عليكم", "صباح الخير", "مساء الخير", "هاي"]),
         "أهلاً بك، كيف أساعدك؟", "greeting"),
        (_phrase_re(["شكرا", "شكرا لك", "يعطيك العافيه", "تسلم", "مشكور"]), "عفواً.", "thanks"),
        (_phrase_re(["مع السلامه", "الى اللقاء", "باي"]), "في أمان الله.", "bye"),
        (re.compile(r"حالك|حالكم|(?<!\S)(كيفك|شلونك|اخبارك|شو اخبارك|كيف الحال)(?!\S)"),
         "بخير، شكراً لك. كيف أساعدك؟", "how_are_you"),
        (_phrase_re(["ما اسمك", "شو اسمك", "من انت", "مين انت"]),
         "أنا مساعدك الصوتي. أصف لك ما حولك وأخبرك بالألوان والمسافات.", "identity"),
        (_phrase_re(["ماذا تستطيع", "شو بتقدر", "كيف تساعدني", "شو بتعمل", "ماذا تفعل"]),
         "أستطيع وصف ما أمامك، وقول الألوان والمسافات، والبحث عن الأشياء، والتنبيه من العوائق.",
         "capabilities"),
    ]

    def __init__(self, cfg: HybridConfig):
        self.cfg = cfg
        # مفتاح التنبيه -> (وقت آخر تنبيه، آخر مسافة) لمنع التكرار المزعج
        self._alerts: Dict[Tuple[str, str], Tuple[float, Optional[float]]] = {}
        # سؤال تأكيد قائم: (نتيجة STT الأصلية، وقت الانتهاء)
        self._pending: Optional[Tuple[dict, float]] = None
        # ذاكرة الحوار: آخر شيء تكلّمنا عنه (لحلّ "هل هو بعيد" / "شو اسمه" / "لونه")
        self._last: Optional[dict] = None
        self._last_t = 0.0
        # تصاعد التعامل مع غير المفهوم
        self._unk_n = 0
        self._unk_t = 0.0

    _PRON = re.compile(r"(?<!\S)(هو|هي|لونه|لونها|اسمه|اسمها|مسافته|مسافتها|قدامه|قدامها|بعده|بعدها|بعيد عني)(?!\S)")

    _DEMO = {_norm(w) for w in ["هذا", "هاد", "هاي", "هذه", "ده", "دي", "هادا", "هادي", "هذي", "هيدا", "هيدي"]}

    def _remember(self, o: dict) -> None:
        self._last = {"label": o["label"], "label_ar": o["label_ar"]}
        self._last_t = time.monotonic()

    def _has_pron(self, stt: dict) -> bool:
        t = stt.get("normalized") or _norm(stt.get("text", ""))
        if self._PRON.search(t):
            return True
        # سؤال متابعة مختصر بلا اسم ولا "هذا" ("كم يبعد؟") => يقصد آخر شيء تكلّمنا عنه
        toks = t.split()
        return len(toks) <= 3 and not any(x in self._DEMO for x in toks)

    def _last_fresh(self) -> bool:
        return self._last is not None and time.monotonic() - self._last_t <= self.cfg.target_memory_s

    def _select(self, stt: dict, v: dict, rule: str) -> Tuple[Optional[dict], Optional[Reply]]:
        """يحدّد الشيء المقصود: الاسم المذكور، وإلا الضمير (آخر شيء)، وإلا الأقرب أمامك."""
        entity = self._entity(stt)
        if entity:
            targets, supported = self._targets(entity, v)
            name = ENTITY_AR.get(entity, entity)
            if not supported:
                return None, Reply(f"لا أستطيع التعرف على {name} حالياً.", "rule", rule=f"{rule}:unsupported")
            o = self._pick_central(targets)
            if o is None:
                return None, Reply(f"لا أرى {name} أمامك الآن.", "rule", rule=f"{rule}:none")
            return o, None
        objs = v.get("objects") or []
        if self._has_pron(stt) and self._last_fresh():
            same = [o for o in objs if o["label"] == self._last["label"]]
            o = self._pick_central(same)
            if o is None:
                return None, Reply(f"لا أرى {self._last['label_ar']} أمامك الآن.", "rule", rule=f"{rule}:none")
            return o, None
        o = self._pick_central(objs)
        if o is None:
            return None, Reply("لا أرى شيئاً واضحاً أمامك.", "rule", rule=f"{rule}:none")
        return o, None

    # ----- أدوات الصياغة -----
    @staticmethod
    def _obj_phrase(o: dict, with_dist: bool = True) -> str:
        s = f"{o['label_ar']} {DIRECTION_AR.get(o.get('direction', 'center'), 'أمامك')}"
        dp = distance_phrase(o.get("distance_m")) if with_dist else None
        return f"{s} على بعد {dp}" if dp else s

    @staticmethod
    def _entity(stt: dict) -> Optional[str]:
        return (stt.get("entities") or {}).get("object")

    @staticmethod
    def _targets(entity: Optional[str], vision: dict) -> Tuple[List[dict], bool]:
        """(الأشياء المطابقة الأقرب أولاً، هل الصنف مدعوم في الرؤية الحالية)"""
        objs = vision.get("objects") or []
        if not entity:
            return objs, True
        labels = ENTITY_TO_LABELS.get(entity)
        if labels is None:
            return [], False
        return [o for o in objs if o["label"] in labels], True

    @staticmethod
    def _pick_central(objs: List[dict]) -> Optional[dict]:
        """الشيء المقصود بـ«هذا/ما لونه»: الأقرب ضمن الاتجاه الأمامي، وإلا الأقرب."""
        if not objs:
            return None
        front = [o for o in objs if o.get("direction") in ("center", "slight_left", "slight_right")]
        return (front or objs)[0]

    # ----- نقطة الدخول للقواعد -----
    def reply_for(self, stt: dict, vision: Optional[dict]) -> Optional[Reply]:
        """رد القواعد، أو None إذا كان الأمر للـ LLM."""
        text_norm = stt.get("normalized") or _norm(stt.get("text", ""))

        # 1) طوارئ من طبقة الـ STT
        if stt.get("is_emergency") or stt.get("intent") == EMERGENCY:
            return self._emergency(vision)

        # 2) حارس الأمان (قبل الأوامر: "هل أقدر أعبر الشارع" قد تُصنَّف عوائق!)
        g = self._guard(text_norm)
        if g:
            return g

        # 3) تأكيد نعم/لا — نتعامل معه هنا أيضاً (لا نعتمد على مهلة طبقة الـ STT القصيرة)
        now = time.monotonic()
        if stt.get("confirmation") in ("confirmed", "rejected"):    # طبقة الـ STT عالجته بالفعل
            self._pending = None
            if stt["confirmation"] == "rejected":
                return Reply("حسناً، أعد الأمر من فضلك.", "rule", rule="confirm_rejected")
        elif self._pending is not None:
            pend, expires = self._pending
            self._pending = None                          # يُستهلك بأول جملة تالية
            if now <= expires:
                yn = parse_yes_no(text_norm)
                if yn is False:
                    return Reply("حسناً، أعد الأمر من فضلك.", "rule", rule="confirm_rejected")
                if yn is True:
                    if pend.get("_implicit"):                # نفّذنا بالفعل، "نعم" تأكيد فقط
                        return Reply("تمام. تفضّل بسؤالك التالي.", "rule", rule="confirm_ack")
                    if pend.get("raw_intent"):
                        confirmed = dict(pend, needs_confirmation=False, suggested_canonical=None,
                                         command_id=pend["raw_intent"], confirmation="confirmed")
                        return self.reply_for(confirmed, vision)
        elif parse_yes_no(text_norm) is not None:
            return Reply("حسناً، كيف أساعدك؟", "rule", rule="yn_no_context")

        if stt.get("needs_confirmation") and stt.get("suggested_canonical"):
            raw = stt.get("raw_intent")
            conf = float(stt.get("confidence") or 0.0)
            sc = float(stt.get("stt_confidence") if stt.get("stt_confidence") is not None else 1.0)
            repeated = (self._unk_n > 0 and now - self._unk_t < 30)
            # أوامر المعلومات غير مؤذية: ننفّذ أفضل تخمين مع قول ما فهمناه (أسرع من سؤال التأكيد)
            if raw in VISION_COMMANDS and ((conf >= self.cfg.implicit_min_conf and sc >= self.cfg.implicit_min_stt)
                                           or repeated):
                implicit = dict(stt, needs_confirmation=False, command_id=raw, confirmation="implicit")
                r = self.reply_for(implicit, vision)
                if r is not None:
                    r.text = f"فهمت: {stt['suggested_canonical']}. " + r.text
                    r.rule = "implicit:" + r.rule
                    self._pending = (dict(stt, _implicit=True), now + self.cfg.confirm_ttl_s)
                    self._unk_n = 0
                    return r
            self._pending = (dict(stt), now + self.cfg.confirm_ttl_s)
            self._unk_n, self._unk_t = self._unk_n + 1, now
            return Reply(f"هل تقصد: {stt['suggested_canonical']}؟", "rule", rule="ask_confirm")

        # 4) مجاملات قبل الأوامر إن كان التصنيف من الـ SVM (الإشارات الصريحة تتقدّم عليها)
        cmd = stt.get("command_id")
        if cmd is None or stt.get("source") != "cue":
            for pat, answer, name in self._SMALLTALK:
                if pat.search(text_norm):
                    return Reply(answer, "smalltalk", rule=name)

        # 5) الأوامر المعروفة
        handler = {
            "describe_scene": self._describe, "check_color": self._color,
            "check_distance": self._distance, "find_object": self._find,
            "check_obstacles": self._obstacles, "read_text": self._read_text,
        }.get(cmd)
        if handler:
            if vision is None:
                return Reply("لا أستطيع الرؤية الآن، الكاميرا غير جاهزة.", "rule", rule=f"{cmd}:no_vision")
            self._unk_n = 0
            return handler(stt, vision)
        return None

    def unknown_reply(self, stt: dict) -> Reply:
        """غير مفهوم: أولاً نعرض خياراً واحداً يكفي فيه "نعم"، ثم نذكر أمثلة قصيرة."""
        now = time.monotonic()
        if now - self._unk_t > 40:
            self._unk_n = 0
        self._unk_n += 1
        self._unk_t = now
        if self._unk_n == 1:
            self._pending = ({"text": stt.get("text", ""), "normalized": stt.get("normalized", ""),
                              "raw_intent": "describe_scene", "entities": {}, "stt_confidence": 1.0,
                              "source": "cue"}, now + self.cfg.confirm_ttl_s)
            return Reply("لم أفهم. هل تريد أن أصف لك ما أمامك؟", "fallback", rule="unknown:offer")
        return Reply(FALLBACK_UNKNOWN, "fallback", rule="unknown:examples")

    # ----- القواعد -----
    def _emergency(self, vision: Optional[dict]) -> Reply:
        txt = "قف!"
        if vision:
            objs = vision.get("objects") or []
            threat = next((o for o in objs if o.get("in_path") and o.get("distance_m") is not None), None) \
                or next((o for o in objs if o.get("distance_m") is not None), None)
            if threat and threat["distance_m"] <= self.cfg.vehicle_alert_m:
                txt += f" {self._obj_phrase(threat)}."
        return Reply(txt, "rule", "emergency", interrupt=True, action="stop", rule="emergency")

    def _guard(self, t: str) -> Optional[Reply]:
        if self._SOS.search(t):
            if self.cfg.sos_enabled:
                return Reply("حاول البقاء في مكانك والهدوء. سأنبّه جهة الطوارئ المسجّلة.", "guard",
                             "emergency", interrupt=True, action="sos", rule="sos")
            return Reply("إن كنت في خطر فاطلب المساعدة من أي شخص قريب أو اتصل بالطوارئ.", "guard",
                         "emergency", interrupt=True, rule="sos_advice")
        if self._CROSS_VERB.search(t) and self._CROSS_NOUN.search(t):
            return Reply("لا أستطيع تأكيد أن العبور آمن. انتظر أو اطلب مساعدة من شخص بجانبك.",
                         "guard", rule="crossing")
        return None

    @staticmethod
    def _count_phrase(n: int) -> str:
        if n == 1:
            return "أرى شيئاً واحداً أمامك"
        if n == 2:
            return "أرى شيئين أمامك"
        return f"أرى {_NUM_AR.get(n, n)} أشياء أمامك"

    def _describe(self, stt: dict, v: dict) -> Reply:
        objs = v.get("objects") or []
        if not objs:
            return Reply("لا أرى أشياء واضحة أمامك.", "rule", rule="describe:empty")
        t = stt.get("normalized") or _norm(stt.get("text", ""))
        mode = (stt.get("entities") or {}).get("mode")
        if mode is None:                                     # احتياط لو جاء الأمر من SVM بدون طبقة الإشارات
            if re.search(r"(?<!\S)(اقرب|الاقرب)(?!\S)", t):
                mode = "nearest"
            elif re.search(r"(?<!\S)(عدد|كم)(?!\S)", t) and re.search(r"(?<!\S)(اشياء|اشيا|شي)(?!\S)", t):
                mode = "count"
        if mode == "nearest":
            o = objs[0]
            self._remember(o)
            return Reply(f"أقرب شيء: {self._obj_phrase(o)}.", "rule", rule="describe:nearest")
        if mode == "count":
            self._remember(objs[0])
            return Reply(self._count_phrase(len(objs)) + ".", "rule", rule="describe:count")
        if mode == "identify":
            o, err = self._select(stt, v, "identify")
            if err:
                return err
            self._remember(o)
            return Reply(f"هذا {self._obj_phrase(o)}.", "rule", rule="describe:identify")
        n = self.cfg.describe_max_objects
        parts = [self._obj_phrase(o) for o in objs[:n]]
        text = "يوجد " + "، و".join(parts)
        if len(objs) > n:
            text += "، وأشياء أخرى"
        first = objs[0]
        self._remember(first)
        if first.get("in_path") and (first.get("distance_m") or 99) <= self.cfg.near_alert_m:
            text = "انتبه، " + text
        return Reply(text + ".", "rule", rule="describe")

    def _color(self, stt: dict, v: dict) -> Reply:
        o, err = self._select(stt, v, "color")
        if err:
            return err
        self._remember(o)
        if o.get("color_ar"):
            return Reply(f"لون {definite(o['label_ar'])} {o['color_ar']}.", "rule", rule="color")
        return Reply(f"لا أستطيع تحديد لون {definite(o['label_ar'])} بدقة.", "rule", rule="color:unknown")

    def _distance(self, stt: dict, v: dict) -> Reply:
        o, err = self._select(stt, v, "dist")
        if err:
            return err
        self._remember(o)
        dp = distance_phrase(o.get("distance_m"))
        direction = DIRECTION_AR.get(o.get("direction", "center"), "أمامك")
        if dp is None:
            return Reply(f"{definite(o['label_ar'])} {direction}، لكن لا أستطيع تقدير المسافة.", "rule", rule="dist:nodepth")
        return Reply(f"{definite(o['label_ar'])} {direction} على بعد {dp}.", "rule", rule="distance")

    def _find(self, stt: dict, v: dict) -> Reply:
        entity = self._entity(stt)
        if not entity and not (self._has_pron(stt) and self._last_fresh()):
            return Reply("ماذا تريد أن أبحث عنه؟", "rule", rule="find:noentity")
        o, err = self._select(stt, v, "find")
        if err:
            if err.rule.endswith(":none"):
                err.text = err.text.rstrip(".") + ". حرّك الهاتف ببطء وجرّب مرة أخرى."
            return err
        self._remember(o)
        return Reply(f"{definite(o['label_ar'])} {self._obj_phrase(o)[len(o['label_ar']):].strip()}.", "rule", rule="find")

    def _obstacles(self, stt: dict, v: dict) -> Reply:
        cfg = self.cfg
        blocking = [o for o in (v.get("objects") or []) if o.get("in_path")]
        if blocking:
            o = blocking[0]
            return Reply(f"انتبه، {self._obj_phrase(o)}.", "rule", rule="obstacles:object")
        ca = v.get("clear_ahead_m")
        if ca is not None and ca <= cfg.clear_ahead_alert_m * 2:     # شيء غير مصنّف قريب
            return Reply(f"يوجد شيء قريب أمامك على بعد {distance_phrase(ca)}.", "rule", rule="obstacles:unknown")
        # صياغة لا تضمن السلامة: نصف ما نراه فقط
        return Reply("لا أرى عوائق أمامك الآن.", "rule", rule="obstacles:clear")

    def _read_text(self, stt: dict, v: dict) -> Reply:
        txt = (v.get("text") or "").strip()      # نص OCR اختياري إن وفّره نموذج رؤية آخر
        if txt:
            return Reply(f"مكتوب: {txt}", "rule", rule="read")
        return Reply("قراءة النص غير متوفرة حالياً.", "rule", rule="read:unavailable")

    # ----- مراقب الأخطار المستمر (بدون أمر صوتي) -----
    def monitor(self, vision: dict, now: Optional[float] = None) -> Optional[Reply]:
        cfg, now = self.cfg, (time.monotonic() if now is None else now)
        candidates: List[Tuple[str, str, Optional[float], str]] = []
        for o in vision.get("objects") or []:
            d = o.get("distance_m")
            if not o.get("in_path") or d is None:
                continue
            if o["label"] in VEHICLES and d <= cfg.vehicle_alert_m:
                candidates.append((o["label"], o.get("direction", "center"), d,
                                   f"انتبه، {self._obj_phrase(o)}."))
            elif d <= cfg.near_alert_m:
                candidates.append((o["label"], o.get("direction", "center"), d,
                                   f"انتبه، {o['label_ar']} قريب أمامك على بعد {distance_phrase(d)}."))
        ca = vision.get("clear_ahead_m")
        if ca is not None and ca <= cfg.clear_ahead_alert_m:
            candidates.append(("__ahead__", "center", ca, "توقف، يوجد شيء قريب جداً أمامك."))
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[2] is None, c[2]))     # الأقرب أولاً
        for label, direction, d, text in candidates:
            key = (label, direction)
            last = self._alerts.get(key)
            if last is not None:
                t_last, d_last = last
                closer = d_last is not None and d is not None and (d_last - d) >= cfg.alert_closer_by_m
                if now - t_last < cfg.alert_cooldown_s and not closer:
                    continue
            self._alerts[key] = (now, d)
            return Reply(text, "alert", "emergency", interrupt=True, action="stop", rule="monitor")
        return None


# ==========================================================================
# 5) المرحلة B: LLM صغير (Backend قابل للتبديل)
# ==========================================================================
class LLMBackend(Protocol):
    def stream(self, messages: List[dict], max_tokens: int, temperature: float,
               stop: List[str]) -> Iterator[str]:
        """يبثّ أجزاء النص أولاً بأول."""
        ...


class LlamaCppBackend:
    """
    llama.cpp عبر llama-cpp-python (pip install llama-cpp-python). نفس ملف GGUF يعمل على
    الأندرويد/الآيفون بمكتبة llama.cpp الأصلية؛ هذا الصنف للتطوير والاختبار على الحاسوب.
    """

    def __init__(self, model_path: str, n_ctx: int = 768, n_threads: Optional[int] = None,
                 n_gpu_layers: int = 0, n_batch: int = 128):
        self.model_path, self.n_ctx, self.n_threads = model_path, n_ctx, n_threads
        self.n_gpu_layers, self.n_batch = n_gpu_layers, n_batch
        self._llm = None
        self.error: Optional[str] = None
        self.wants_no_think = "qwen3" in str(model_path).lower()

    @property
    def loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        if self._llm is not None:
            return
        from llama_cpp import Llama
        logger.info("Loading GGUF: %s", self.model_path)
        self._llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, n_threads=self.n_threads,
                          n_gpu_layers=self.n_gpu_layers, n_batch=self.n_batch,
                          use_mmap=True, verbose=False)

    def unload(self) -> None:
        self._llm = None
        gc.collect()

    def stream(self, messages, max_tokens, temperature, stop):
        self.load()
        for chunk in self._llm.create_chat_completion(
                messages=messages, max_tokens=max_tokens, temperature=temperature,
                top_p=0.9, top_k=40, repeat_penalty=1.1, stop=stop, stream=True):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta


class OllamaBackend:
    """
    Ollama (الأسهل على ويندوز: بدون مترجم ولا wheel). ثبّت من ollama.com ثم:  ollama pull qwen3:1.7b
    يتصل بالخدمة المحلية على 11434 ويبثّ الرد أولاً بأول.
    """

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", num_ctx: int = 1024,
                 keep_alive: str = "30m", timeout_s: float = 120.0):
        self.model, self.host = model, host.rstrip("/")
        self.num_ctx, self.keep_alive, self.timeout_s = num_ctx, keep_alive, timeout_s
        self._ready = False
        self.error: Optional[str] = None
        self.wants_no_think = "qwen3" in model.lower()

    @property
    def loaded(self) -> bool:
        return self._ready

    def _post(self, path: str, payload: dict, stream: bool = False, timeout: Optional[float] = None):
        import json as _json
        import urllib.request
        req = urllib.request.Request(self.host + path, data=_json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return urllib.request.urlopen(req, timeout=timeout or self.timeout_s)

    @staticmethod
    def installed(host: str = "http://127.0.0.1:11434") -> Optional[List[str]]:
        """أسماء النماذج المثبّتة، أو None إن كانت الخدمة لا تعمل."""
        import json as _json
        import urllib.request
        try:
            with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=1.5) as r:
                return [m["name"] for m in _json.load(r).get("models", [])]
        except Exception:
            return None

    def load(self) -> None:
        """تسخين: يحمّل النموذج في ذاكرة Ollama كي لا يتأخر أول رد."""
        if self._ready:
            return
        try:
            self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": self.keep_alive,
                                         "stream": False}, timeout=self.timeout_s).read()
            self._ready, self.error = True, None
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def unload(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "prompt": "", "keep_alive": 0,
                                         "stream": False}, timeout=5).read()
        except Exception:
            pass
        self._ready = False

    def stream(self, messages, max_tokens, temperature, stop):
        import json as _json
        payload = {"model": self.model, "messages": messages, "stream": True, "keep_alive": self.keep_alive,
                   "options": {"num_predict": max_tokens, "temperature": temperature, "top_p": 0.9,
                               "top_k": 40, "repeat_penalty": 1.1, "num_ctx": self.num_ctx, "stop": stop}}
        if self.wants_no_think:
            payload["think"] = False                    # Qwen3: بدون تفكير (أسرع بكثير)
        try:
            resp = self._post("/api/chat", payload, stream=True)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        try:
            for line in resp:
                if not line.strip():
                    continue
                d = _json.loads(line)
                if d.get("error"):
                    self.error = str(d["error"])
                    raise RuntimeError(self.error)
                piece = (d.get("message") or {}).get("content")
                if piece:
                    self._ready = True
                    yield piece
                if d.get("done"):
                    break
        finally:
            resp.close()


class TransformersBackend:
    """
    Hugging Face transformers (بدون Ollama ولا llama.cpp): مثبّت عندك أصلاً. أبطأ على CPU،
    مناسب للتجربة. مثال:  --llm hf:Qwen/Qwen3-0.6B   أو   hf:Qwen/Qwen3-1.7B
    """

    def __init__(self, model_id: str, device: str = "auto"):
        self.model_id, self.device = model_id, device
        self._tok = self._model = None
        self.error: Optional[str] = None
        self.wants_no_think = "qwen3" in model_id.lower()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = self.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading HF LLM %s on %s", self.model_id, dev)
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if dev == "cuda" else torch.bfloat16
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(dev).eval()
        self._dev = dev

    def unload(self) -> None:
        self._model = self._tok = None
        gc.collect()

    def stream(self, messages, max_tokens, temperature, stop):
        import threading
        import torch
        from transformers import TextIteratorStreamer
        self.load()
        kw = {"enable_thinking": False} if self.wants_no_think else {}
        try:
            prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        except TypeError:
            prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(prompt, return_tensors="pt").to(self._dev)
        streamer = TextIteratorStreamer(self._tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_tokens, do_sample=temperature > 0,
                          temperature=max(temperature, 1e-3), top_p=0.9, top_k=40, repetition_penalty=1.1)

        def run():
            with torch.inference_mode():
                try:
                    self._model.generate(**gen_kwargs)
                except Exception as exc:                 # لا نترك المُنتِج معلّقاً
                    self.error = str(exc)
                    streamer.end()

        threading.Thread(target=run, daemon=True).start()
        for piece in streamer:
            if piece:
                yield piece


# نماذج مفضّلة للبحث عنها تلقائياً في Ollama (الأصغر والأفضل بالعربية أولاً)
_PREFERRED_OLLAMA = ["qwen3:1.7b", "qwen3:4b", "qwen3:0.6b", "qwen2.5:1.5b", "qwen2.5:3b",
                     "gemma3:1b", "gemma3:4b", "gemma3n:e2b", "llama3.2:1b", "llama3.2:3b"]


def make_backend(spec: Optional[str], gpu_layers: int = 0):
    """
    spec: None/"none" | "auto" | "ollama:qwen3:1.7b" | "hf:Qwen/Qwen3-0.6B" | "path/to/model.gguf"
    يرجع (backend أو None، وصف نصي للعرض).
    """
    if not spec or spec.lower() in ("none", "off", "no"):
        return None, "غير مفعّل"
    sl = spec.lower()
    if sl == "auto":
        names = OllamaBackend.installed()
        if names is None:
            return None, "غير مفعّل (Ollama لا يعمل. ثبّته من ollama.com ثم: ollama pull qwen3:1.7b)"
        for pref in _PREFERRED_OLLAMA:
            hit = next((n for n in names if n == pref or n.startswith(pref + "-") or n.split(":")[0] + ":" + n.split(":")[-1] == pref), None)
            if hit:
                return OllamaBackend(hit), f"Ollama {hit}"
        if names:
            return OllamaBackend(names[0]), f"Ollama {names[0]}"
        return None, "غير مفعّل (Ollama يعمل لكن لا نماذج. نفّذ: ollama pull qwen3:1.7b)"
    if sl.startswith("ollama:"):
        name = spec.split(":", 1)[1]
        have = OllamaBackend.installed()
        if have is None:
            raise RuntimeError("Ollama لا يعمل. شغّله (ollama serve) أو ثبّته من ollama.com")
        if name not in have and not any(h.startswith(name) for h in have):
            raise RuntimeError(f"النموذج {name} غير مثبّت. نفّذ:  ollama pull {name}")
        return OllamaBackend(name), f"Ollama {name}"
    if sl.startswith("hf:"):
        return TransformersBackend(spec[3:]), f"Transformers {spec[3:]}"
    if sl.endswith(".gguf"):
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            raise RuntimeError("llama-cpp-python غير مثبّت. الأسهل: استعمل  --llm ollama:qwen3:1.7b")
        if not Path(spec).exists():
            raise RuntimeError(f"ملف GGUF غير موجود: {spec}")
        return LlamaCppBackend(spec, n_gpu_layers=gpu_layers), f"llama.cpp {Path(spec).name}"
    raise RuntimeError(f"قيمة --llm غير مفهومة: {spec}")


class StubBackend:
    """للاختبار فقط: يبثّ ردوداً مبرمجة مسبقاً (بدون نموذج)."""

    def __init__(self, replies: Optional[List[str]] = None, delay_s: float = 0.0):
        self.replies = list(replies or ["أنا بخير، شكراً لسؤالك."])
        self.delay_s = delay_s
        self.calls: List[List[dict]] = []

    def stream(self, messages, max_tokens, temperature, stop):
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else ""
        for i in range(0, len(text), 3):
            if self.delay_s:
                time.sleep(self.delay_s)
            yield text[i:i + 3]


_THINK = re.compile(r"<think>.*?</think>", re.S)
_SENT_END = re.compile(r"[.!?؟\n]+")
_MD = re.compile(r"[*#`_>~|]+")
_SYSTEM_PROMPT = (
    "أنت مساعد صوتي لشخص كفيف. التزم بما يلي:\n"
    "- أجب بالعربية البسيطة في جملة أو جملتين قصيرتين فقط، بدون قوائم أو رموز.\n"
    "- لا تخترع معلومات. استعمل «المشهد» فقط عندما يسأل المستخدم عمّا حوله.\n"
    "- لا تعطِ نصائح عن السلامة أو عبور الشارع أو الأدوية؛ اطلب منه مساعدة شخص قريب.\n"
    "- إن لم تعرف أو لم تفهم فقل ذلك بإيجاز واطلب إعادة السؤال."
)
FALLBACK_REPEAT = "لم أسمعك بوضوح، أعد من فضلك."
FALLBACK_UNKNOWN = "لم أفهم. يمكنك أن تقول: ماذا أمامي، أو ما لون الشخص، أو كم المسافة، أو أين الكرسي، أو هل الطريق آمن."
FALLBACK_SLOW = "عذراً، لم أتمكن من الرد الآن. أعد السؤال من فضلك."


def _arabic_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters)


# ==========================================================================
# 6) الطبقة الهجينة
# ==========================================================================
class HybridResponder:
    def __init__(self, cfg: Optional[HybridConfig] = None, llm: Optional[LLMBackend] = None):
        self.cfg = cfg or HybridConfig()
        self.rules = RuleEngine(self.cfg)
        self.llm = llm
        self._history: Deque[dict] = deque(maxlen=self.cfg.llm_history_turns * 2)
        self._last_llm_use = 0.0
        self.llm_error: Optional[str] = None

    # ----- واجهات عامة -----
    def monitor(self, vision: dict) -> Optional[Reply]:
        """تنبيه تلقائي من الرؤية (استدعِها دورياً). قواعد فقط، بدون LLM."""
        return self.rules.monitor(vision)

    def maybe_unload(self) -> None:
        """استدعِها دورياً (مثلاً كل دقيقة): تفرّغ الـ LLM من الذاكرة بعد الخمول."""
        if (self.llm is not None and hasattr(self.llm, "unload") and getattr(self.llm, "loaded", False)
                and time.monotonic() - self._last_llm_use > self.cfg.llm_idle_unload_s):
            self.llm.unload()
            logger.info("LLM unloaded (idle)")

    def respond(self, stt: dict, vision: Optional[dict] = None,
                on_sentence: Optional[Callable[[str], None]] = None) -> Reply:
        """
        stt: IntentResult.to_dict() | vision: VisionResult.to_dict() أو None
        on_sentence: يُستدعى بكل جملة جاهزة (ابدأ نطق الـ TTS مبكراً دون انتظار نهاية الرد).
        """
        t0 = time.perf_counter()
        reply = self._respond(stt, vision, on_sentence)
        reply.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if on_sentence and reply.source != "llm":     # ردود الـ LLM بُثّت جملةً جملة أصلاً
            on_sentence(reply.text)
        return reply

    # ----- المنطق -----
    def _respond(self, stt: dict, vision: Optional[dict], on_sentence) -> Reply:
        r = self.rules.reply_for(stt, vision)
        if r is not None:
            return r

        # لا قاعدة => محادثة. نص STT ضعيف الثقة يُعاد طلبه بدل أن يُرسل لـ LLM فيخترع
        text = (stt.get("text") or "").strip()
        if not text:
            return Reply(FALLBACK_REPEAT, "fallback", rule="empty")
        if float(stt.get("stt_confidence", 1.0) or 0.0) < self.cfg.min_stt_conf_for_llm:
            return Reply(FALLBACK_REPEAT, "fallback", rule="low_stt_conf")
        if not self.cfg.use_llm or self.llm is None:
            return self.rules.unknown_reply(stt)
        return self._llm_reply(text, vision, on_sentence)

    def warmup(self, background: bool = True) -> None:
        """يحمّل الـ LLM مسبقاً (وإلا يتأخر أول رد عدة ثوانٍ وقد يتجاوز المهلة)."""
        load = getattr(self.llm, "load", None)
        if load is None:
            return

        def run():
            try:
                t = time.monotonic()
                load()
                self._last_llm_use = time.monotonic()
                logger.info("LLM جاهز بعد %.1f ثانية", time.monotonic() - t)
            except Exception as exc:
                self.llm_error = f"{type(exc).__name__}: {exc}"
                logger.error("تعذّر تحميل الـ LLM: %s", self.llm_error)

        if background:
            threading.Thread(target=run, daemon=True, name="llm-warmup").start()
        else:
            run()

    def llm_status(self) -> dict:
        return {"configured": self.llm is not None, "loaded": bool(getattr(self.llm, "loaded", False)),
                "backend": type(self.llm).__name__ if self.llm is not None else None,
                "error": self.llm_error or getattr(self.llm, "error", None)}

    @staticmethod
    def _scene_line(vision: Optional[dict]) -> str:
        objs = (vision or {}).get("objects") or []
        if not objs:
            return "لا شيء واضح"
        parts = []
        for o in objs[:5]:
            d = distance_phrase(o.get("distance_m"))
            parts.append(f"{o['label_ar']} {DIRECTION_AR.get(o.get('direction', 'center'), 'أمامك')}"
                         + (f" ({d})" if d else ""))
        return "، ".join(parts)

    def _messages(self, text: str, vision: Optional[dict]) -> List[dict]:
        if time.monotonic() - self._last_llm_use > self.cfg.llm_history_idle_s:
            self._history.clear()
        user = f"المشهد: {self._scene_line(vision)}\nالسؤال: {text}"
        if self.cfg.llm_no_think or getattr(self.llm, "wants_no_think", False):
            user += " /no_think"
        return [{"role": "system", "content": _SYSTEM_PROMPT}, *self._history,
                {"role": "user", "content": user}]

    @staticmethod
    def _clean(raw: str) -> str:
        c = _THINK.sub("", raw)
        i = c.find("<think>")                 # وسم مفتوح لم يُغلق بعد => نخفي ما بعده
        if i != -1:
            c = c[:i]
        return _MD.sub("", c).lstrip()

    def _sentence_ok(self, s: str) -> bool:
        return (bool(s.strip(" .!?؟،,")) and len(s) <= self.cfg.llm_max_chars
                and _arabic_ratio(s) >= self.cfg.min_arabic_ratio)

    def _llm_reply(self, text: str, vision: Optional[dict], on_sentence) -> Reply:
        cfg = self.cfg
        t0 = time.monotonic()
        msgs = self._messages(text, vision)
        sentences: List[str] = []
        emitted, exhausted, clean = 0, False, ""
        gen = self.llm.stream(msgs, max_tokens=cfg.llm_max_tokens, temperature=cfg.llm_temperature,
                              stop=["\n\n", "<|im_end|>", "<end_of_turn>", "</s>"])
        raw = ""
        t_first: Optional[float] = None
        try:
            for piece in gen:
                if t_first is None:
                    t_first = time.monotonic()           # الميزانية تبدأ من أول رمز (التحميل لا يُحسب)
                raw += piece
                clean = self._clean(raw)
                bad = False
                while True:
                    m = _SENT_END.search(clean, emitted)
                    if not m:
                        break
                    s = clean[emitted:m.end()].strip()
                    emitted = m.end()
                    if not s.strip(" .!?؟\n"):
                        continue
                    if not self._sentence_ok(s):
                        bad = True
                        break
                    sentences.append(s)
                    if on_sentence:
                        on_sentence(s)
                if bad or len(sentences) >= cfg.llm_max_sentences or time.monotonic() - t_first > cfg.llm_budget_s:
                    break
            else:
                exhausted = True
        except Exception as exc:
            self.llm_error = f"{type(exc).__name__}: {exc}"
            logger.error("LLM failed: %s", self.llm_error)
        finally:
            close = getattr(gen, "close", None)
            if close:
                close()

        # ذيل بلا علامة ترقيم: نقبله فقط إذا انتهى التوليد طبيعياً (وليس بقطع الميزانية)
        tail = clean[emitted:].strip()
        if exhausted and tail and len(sentences) < cfg.llm_max_sentences and self._sentence_ok(tail):
            sentences.append(tail)
            if on_sentence:
                on_sentence(tail)

        self._last_llm_use = time.monotonic()
        if not sentences:
            logger.warning("LLM لم يُنتج رداً صالحاً. الخام: %r | الخطأ: %s", raw[:120], self.llm_error)
            return Reply(FALLBACK_SLOW, "fallback", rule="llm_failed", used_llm=True)
        answer = " ".join(sentences)
        self._history.append({"role": "user", "content": text})
        self._history.append({"role": "assistant", "content": answer})
        return Reply(answer, "llm", rule="llm", used_llm=True)


# ==========================================================================
# 7) CLI: عرض تجريبي واختبار نموذج حقيقي
# ==========================================================================
_DEMO_VISION = {
    "objects": [
        {"label": "chair", "label_ar": "كرسي", "distance_m": 1.4, "direction": "center",
         "in_path": True, "conf": 0.88, "color_ar": "أسود"},
        {"label": "person", "label_ar": "شخص", "distance_m": 3.1, "direction": "right",
         "in_path": False, "conf": 0.9, "color_ar": "أزرق"},
        {"label": "bottle", "label_ar": "زجاجة", "distance_m": 0.9, "direction": "slight_left",
         "in_path": False, "conf": 0.6, "color_ar": "أخضر"},
    ],
    "path_clear": False, "clear_ahead_m": 1.3,
}


def _demo(responder: HybridResponder) -> None:
    cases = [
        ("describe_scene", {"command_id": "describe_scene", "text": "شو قدامي"}),
        ("color + chair", {"command_id": "check_color", "text": "شو لون الكرسي",
                           "entities": {"object": "chair"}}),
        ("distance (no entity)", {"command_id": "check_distance", "text": "قديش المسافة"}),
        ("find door (unsupported)", {"command_id": "find_object", "text": "وين الباب",
                                     "entities": {"object": "door"}}),
        ("obstacles", {"command_id": "check_obstacles", "text": "هل الطريق سالك"}),
        ("emergency", {"is_emergency": True, "intent": EMERGENCY, "text": "قف"}),
        ("needs confirmation", {"needs_confirmation": True, "suggested_canonical": "اقرأ لي النص",
                                "text": "تقرأ للتاريخ"}),
        ("crossing (guard)", {"command_id": "check_obstacles", "text": "هل أقدر أعبر الشارع"}),
        ("smalltalk", {"text": "كيف حالك"}),
        ("low STT confidence", {"text": "وبصير قولي", "stt_confidence": 0.3}),
        ("chat -> LLM", {"text": "احكيلي شي حلو", "stt_confidence": 0.9}),
    ]
    for name, stt in cases:
        r = responder.respond(stt, _DEMO_VISION)
        print(f"[{name:24}] ({r.source}/{r.rule}) {r.latency_ms:6.1f}ms | {r.text}"
              + ("  ⚡interrupt" if r.interrupt else ""))
    print("\nمراقب الأخطار:", responder.monitor(_DEMO_VISION))


def main() -> None:
    ap = argparse.ArgumentParser(description="Hybrid responder: rules + small LLM")
    ap.add_argument("--demo", action="store_true", help="سيناريوهات تجريبية")
    ap.add_argument("--chat", action="store_true", help="محادثة نصية لاختبار الـ LLM وزمنه")
    ap.add_argument("--llm", type=str, default=None,
                    help="auto | ollama:qwen3:1.7b | hf:Qwen/Qwen3-0.6B | path/model.gguf")
    ap.add_argument("--model", type=str, default=None, help="(قديم) مسار GGUF؛ استعمل --llm")
    ap.add_argument("--no-think", action="store_true", help="Qwen3: إلغاء وضع التفكير")
    ap.add_argument("--gpu-layers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = HybridConfig(llm_no_think=args.no_think)
    llm: Optional[LLMBackend] = None
    spec = args.llm or args.model
    if spec:
        llm, desc = make_backend(spec, args.gpu_layers)
        print("🧠 LLM:", desc)
    elif args.demo:
        llm = StubBackend(["يسعدني ذلك. هل تريد أن أصف لك ما حولك؟"])
    responder = HybridResponder(cfg, llm)
    if spec and llm is not None:
        responder.warmup(background=False)
        print("   الحالة:", responder.llm_status())

    if args.demo:
        _demo(responder)
    elif args.chat:
        print("اكتب سؤالك (Ctrl+C للخروج). المشهد التجريبي: كرسي، شخص، زجاجة.")
        while True:
            try:
                q = input("> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                continue
            t0 = time.perf_counter()
            first = []
            r = responder.respond({"text": q, "stt_confidence": 0.9}, _DEMO_VISION,
                                  on_sentence=lambda s: first.append((time.perf_counter() - t0) * 1000))
            print(f"  ({r.source}/{r.rule}) كامل {r.latency_ms:.0f}ms"
                  + (f" | أول جملة {first[0]:.0f}ms" if first else "") + f"\n  {r.text}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()