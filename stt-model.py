# -*- coding: utf-8 -*-
"""
==========================================================================
 Blind Assistant — الموديل الأول: كلام المستخدم -> الجملة الموحّدة (Canonical)
==========================================================================
المسار:
    Mic -> Silero VAD -> Faster-Whisper -> تطبيع عربي -> Emergency Fast-Path
        -> Frozen E5 Encoder -> SVM -> بوابات الرفض -> الجملة الموحّدة

المخرج النهائي (ما يهمّك):
    result.canonical   : الجملة الثابتة من قائمتنا   (مثال: "ما هذا الذي أمامي")
    result.command_id  : نوع الأمر                    (مثال: "identify_object")
    result.needs_confirmation / result.suggested_canonical : "هل تقصد ...؟"

    "شو هذا" / "ايش هذا" / "إيه ده" / "احا شو هذا الي قدامي"  =>  "ما هذا الذي أمامي"

--------------------------------------------------------------------
 التثبيت
--------------------------------------------------------------------
    pip install numpy scipy sounddevice faster-whisper silero-vad torch \
                sentence-transformers scikit-learn joblib
    * Linux: sudo apt install libportaudio2
    * أول تشغيل يحتاج إنترنت لتحميل النماذج مرة واحدة.

--------------------------------------------------------------------
 الاستخدام
--------------------------------------------------------------------
    python blind_assistant_pipeline.py                       # مايك مباشر: يطبع الجملة الموحّدة
    python blind_assistant_pipeline.py --text "احا شو هذا الي قدامي"
    python blind_assistant_pipeline.py --train               # تدريب + تقرير CV + حفظ
    python blind_assistant_pipeline.py --eval                # تقرير فقط
    python blind_assistant_pipeline.py --add "جملة" --label identify_object
    python blind_assistant_pipeline.py --list-devices
    python blind_assistant_pipeline.py --device 1 --offline

 كمكتبة:
    from blind_assistant_pipeline import BlindAssistantPipeline, PipelineConfig
    def on_result(r):
        if r.canonical: send_to_next_stage(r.canonical, r.command_id)
    with BlindAssistantPipeline(PipelineConfig(), on_result) as p:
        for _ in p.results(): pass
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import queue
import random
import re
import threading
import time
import unicodedata
import warnings
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

# يمنع تحذيرات/تضارب الخيوط من tokenizers (قبل تحميل المكتبة)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import joblib
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        f"مكتبة ناقصة: {exc.name}\n"
        "pip install numpy scipy sounddevice faster-whisper silero-vad torch "
        "sentence-transformers scikit-learn joblib"
    ) from exc

logger = logging.getLogger("blind_assistant")
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)

TARGET_SR = 16_000      # Silero VAD و Whisper: 16kHz Mono
VAD_FRAME = 512         # إطار Silero = 512 عينة (32ms)
UNKNOWN = "unknown"
EMERGENCY = "emergency_stop"
MODEL_VERSION = 3       # يرتفع عند تغيّر صيغة الملف المحفوظ


def _add_nvidia_dll_dirs() -> None:
    """ويندوز: يضيف مسارات cuBLAS/cuDNN المثبتة عبر pip كي يجدها CTranslate2."""
    if os.name != "nt":
        return
    try:
        import site
        import sys
        roots = {*site.getsitepackages(), site.getusersitepackages(),
                 str(Path(sys.prefix) / "Lib" / "site-packages")}
        for root in roots:
            for d in Path(root, "nvidia").glob("*/bin"):
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        logger.debug("nvidia dll dirs setup failed", exc_info=True)


_add_nvidia_dll_dirs()


def _is_cuda_lib_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", ".dll", "libcu"))


def _lazy_import(module: str, pip_name: Optional[str] = None):
    """استيراد كسول للمكتبات الثقيلة."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(f"مكتبة ناقصة: {module}. pip install {pip_name or module}") from exc


# ==========================================================================
# 1) الإعدادات
# ==========================================================================
@dataclass
class PipelineConfig:
    # --- الصوت و VAD ---
    input_device: Optional[int] = None
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 350
    vad_speech_pad_ms: int = 100
    preroll_ms: int = 300
    min_utterance_ms: int = 250
    max_utterance_s: float = 12.0
    min_rms: float = 0.004
    mic_max_retries: int = 5

    # --- Whisper ---
    whisper_size: str = "auto"              # GPU: large-v3-turbo | CPU: small
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    whisper_cpu_threads: int = max(4, min(8, (os.cpu_count() or 8) // 2))
    whisper_beam_size: Optional[int] = None
    whisper_retry_beam_size: Optional[int] = None
    whisper_retry_below: float = 0.40
    whisper_language: str = "ar"
    initial_prompt: str = ""
    hotwords: str = ""
    max_tokens_per_sec: float = 8.0
    repetition_penalty: float = 1.05
    no_repeat_ngram_size: int = 4

    # --- NLU (Encoder مجمّد + SVM) ---
    embed_model: str = "intfloat/multilingual-e5-base"
    embed_prefix: Optional[str] = None
    embed_max_seq_len: int = 64

    confidence_threshold: Optional[float] = None
    default_threshold: float = 0.75
    min_margin: float = 0.10
    confirm_floor: float = 0.45
    target_precision: float = 0.97
    sim_percentile: float = 2.0

    # --- التدريب ---
    augment_copies: int = 4
    cv_splits: int = 5
    random_seed: int = 42
    model_dir: Path = Path("models")
    intent_model_file: str = "intent_svm.joblib"
    extra_data_file: str = "extra_samples.json"
    feedback_file: str = "feedback.jsonl"
    log_uncertain: bool = True              # يخزّن الجمل غير المؤكدة محلياً فقط
    torch_threads: int = 2

    # --- الطوابير ---
    raw_queue_size: int = 256
    utterance_queue_size: int = 8
    max_utterance_age_s: float = 15.0
    results_queue_size: int = 100

    @property
    def intent_model_path(self) -> Path:
        return Path(self.model_dir) / self.intent_model_file

    @property
    def extra_data_path(self) -> Path:
        return Path(self.model_dir) / self.extra_data_file

    @property
    def feedback_path(self) -> Path:
        return Path(self.model_dir) / self.feedback_file


@dataclass
class IntentResult:
    text: str                       # نص Whisper الخام
    normalized: str
    intent: str                     # النية النهائية (قد تكون "unknown")
    confidence: float
    source: str                     # "fast_path" | "svm"
    is_emergency: bool = False
    matched_keyword: Optional[str] = None
    raw_intent: Optional[str] = None
    needs_confirmation: bool = False
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    margin: float = 0.0
    max_similarity: float = 0.0
    stt_confidence: float = 0.0
    retried: bool = False
    # --- المخرج النهائي ---
    command_id: Optional[str] = None            # نوع الأمر = اسم النية
    canonical: Optional[str] = None             # الجملة الموحّدة من قائمتنا
    suggested_canonical: Optional[str] = None   # عند needs_confirmation: "هل تقصد ...؟"
    answers: List[str] = field(default_factory=list)
    total_ms: float = 0.0
    entities: Dict[str, str] = field(default_factory=dict)
    audio_s: float = 0.0
    queue_wait_ms: float = 0.0
    stt_ms: float = 0.0
    nlu_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


# ==========================================================================
# 2) تطبيع النص العربي (نفسه في التدريب والاستدلال)
# ==========================================================================
class ArabicTextNormalizer:
    _TASHKEEL = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
    _BIDI = re.compile("[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
    _PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
    _DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

    def __call__(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text)
        text = self._BIDI.sub("", text)
        text = self._TASHKEEL.sub("", text).replace("\u0640", "")   # تشكيل + تطويل
        text = re.sub("[إأآٱ]", "ا", text)
        text = (text.replace("ى", "ي").replace("ة", "ه")
                .replace("ؤ", "و").replace("ئ", "ي")
                .replace("ک", "ك").replace("ی", "ي"))
        text = text.translate(self._DIGITS)
        text = self._PUNCT.sub(" ", text)
        text = re.sub(r"(.)\1{2,}", r"\1", text)    # "قففف" -> "قف"
        return re.sub(r"\s+", " ", text).strip().lower()


# ==========================================================================
# 3) مسار الطوارئ الفوري (Regex محكوم بطول الجملة)
# ==========================================================================
class EmergencyFastPath:
    _HAZARD = r"(?:ال)?(?:سيار\w*|دراج\w*|موتور\w*|حفر\w*|درج|سلم|عربي\w*)"

    DEFAULT_PATTERNS: List[Tuple[str, int]] = [
        (r"(?<!\S)(قف|قفي|قفوا|توقف|توقفي|وقف|وقفي|اوقف|ستوب)(?!\S)", 4),
        (r"(?<!\S)(احذر|حاذر|انتبه)\s+فورا(?!\S)", 4),
        (r"(?<!\S)لا\s+تتحرك(?!\S)", 4),
        (r"(?<!\S)خطر(?!\S)", 2),
        (r"(?<!\S)(انتبه|احذر|حاذر|حاسب)(?!\S)", 2),
        (r"(?<!\S)(انتبه|احذر|حاذر|حاسب|دير\s+بالك)\s+(?:في\s+|فيه\s+)?" + _HAZARD + r"(?!\S)", 6),
        (r"(?<!\S)(?:ال)?(?:سيار\w*|دراج\w*|موتور\w*)\s+(?:جاي\w*|قادم\w*|جا)(?!\S)", 5),
    ]

    def __init__(self, patterns: Optional[List[Tuple[str, int]]] = None):
        self._compiled = [(re.compile(p), n) for p, n in (patterns or self.DEFAULT_PATTERNS)]

    def match(self, normalized_text: str) -> Optional[str]:
        n_tokens = len(normalized_text.split())
        for pattern, max_tokens in self._compiled:
            if n_tokens > max_tokens:
                continue
            m = pattern.search(normalized_text)
            if m:
                return m.group(0)
        return None


# ==========================================================================
# 4) استخراج الكيانات (أسماء الأشياء)
# ==========================================================================
class EntityExtractor:
    _RAW = {
        "كرسي": "chair", "كراسي": "chair", "مقعد": "chair", "طاولة": "table",
        "ترابيزة": "table", "مائدة": "table", "باب": "door", "سلم": "stairs",
        "درج": "stairs", "سلالم": "stairs", "سيارة": "car", "شخص": "person",
        "انسان": "person", "حائط": "wall", "جدار": "wall", "حيطة": "wall",
        "نافذة": "window", "شباك": "window", "مفتاح": "key", "مفاتيح": "key",
        "هاتف": "phone", "جوال": "phone", "موبايل": "phone", "شنطة": "bag",
        "حقيبة": "bag", "سرير": "bed", "كنبة": "sofa", "اريكة": "sofa",
        "مصعد": "elevator", "اسانسير": "elevator", "كوب": "cup", "كاس": "cup",
        "ثلاجة": "fridge", "شاشة": "screen", "حاسوب": "computer", "لابتوب": "computer",
        "زجاجة": "bottle", "قنينة": "bottle", "عتبة": "threshold", "حفرة": "hole",
    }
    _PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف")

    @classmethod
    def arabic_name(cls, obj: str) -> str:
        """chair -> الكرسي (لبناء الجملة الموحّدة)."""
        for ar, en in cls._RAW.items():
            if en == obj:
                return ar if ar.startswith("ال") else "ال" + ar
        return obj

    def __init__(self, normalizer: ArabicTextNormalizer):
        self._lex = {normalizer(k): v for k, v in self._RAW.items()}
        self._keys = list(self._lex)

    def _candidates(self, token: str) -> List[str]:
        cands = [token]
        for p in self._PREFIXES:
            if token.startswith(p) and len(token) - len(p) >= 2:
                cands.append(token[len(p):])
        return cands

    def extract(self, normalized_text: str) -> Dict[str, str]:
        tokens = normalized_text.split()
        for token in tokens:                              # مطابقة تامة
            for cand in self._candidates(token):
                if cand in self._lex:
                    return {"object": self._lex[cand], "surface": token}
        for token in tokens:                              # مطابقة تقريبية
            for cand in self._candidates(token):
                if len(cand) < 4:
                    continue
                close = difflib.get_close_matches(cand, self._keys, n=1, cutoff=0.85)
                if close:
                    return {"object": self._lex[close[0]], "surface": token}
        return {}


# ==========================================================================
# 5) بيانات التدريب: مجموعة الأوامر المحددة (فصحى + شامي + مصري + خليجي + مغاربي/عراقي)
#    وسّعها بجمل حقيقية عبر --add؛ كلما زادت اللهجات زادت الدقة.
# ==========================================================================
INTENT_TRAINING_DATA: Dict[str, List[str]] = {
    # ما هذا؟ — التعرّف على الشيء الذي أمام الكاميرا/في اليد
    "identify_object": [
        "ما هذا", "ما هذا الشيء", "ما هذا الذي أمامي", "ما هو هذا", "ماذا يكون هذا",
        "ما اسم هذا الشيء", "عرفني على هذا", "أخبرني ما هذا", "ما هذا الذي بيدي",
        "ما هذا الشيء الذي أحمله", "ما هذا الجسم",
        "شو هذا", "شو هاد", "شو هاي", "شو هاد الشي", "شو هاد الشي اللي قدامي",
        "شو هاد اللي بإيدي", "شو اللي بإيدي", "شو هاي القطعة", "شو هذا الشي",
        "ايش هذا", "ايش هذي", "ايش هذا الشي", "ايش هذا اللي قدامي", "ايش اللي بيدي",
        "إيه ده", "إيه دي", "ده إيه", "دي إيه", "إيه الحاجة دي", "إيه اللي في إيدي",
        "وش هذا", "وش هذي", "وش هذا الشي", "وش هذا اللي قدامي", "وش اللي في يدي",
        "شنو هذا", "شنو هاي", "شنو هذا الشي", "شنو هاد", "واش هذا", "اشنو هذا",
        "هاد شو", "هاي شو", "هذا شو", "هذا ايش", "هذا وش", "ده ايه",
        "قلي شو هاد", "قولي إيه ده", "عرفني شو هاد", "حدد لي هذا الشي",
        "عرّفني على اللي قدامي", "اللي بإيدي شو", "شو الشي اللي ماسكو",
        # كلمات حشو/تعجب قبل السؤال
        "احا شو هذا", "احا شو هذا الي قدامي", "احا شو هاد اللي قدامي", "يا زلمة شو هاد",
        "يا اخي ايش هذا", "يا رجل ما هذا", "يعني شو هاد", "طيب شو هذا", "هلا شو هاد الشي",
        "والله شو هاد", "يا عمي إيه ده", "يا اخي وش هذا الشي", "شو هذا الي قدامي",
        "شو هاد الي قدامي", "ايش هذا الي قدامي", "شو هاد الي بإيدي", "ما هذا الي قدامي",
        "هاي شو الي قدامي", "شو هاد الشي الي قدامي بالضبط",
        # أخطاء Whisper المحتملة
        "شوهاد", "ايشهذا", "شو هذ", "ماهذا",
    ],
    "describe_scene": [
        "ماذا يوجد أمامي", "ماذا أمامي", "صف لي المكان", "صف لي ما حولي",
        "ماذا ترى", "أخبرني عما يوجد حولي", "صف لي المشهد", "ماذا يوجد في هذا المكان",
        "شو قدامي", "شو في قدامي", "شو الموجود قدامي", "شو في حواليي",
        "وصفلي اللي حواليي", "قللي شو في حولي", "شو بتشوف",
        "إيه اللي قدامي", "إيه اللي حواليا", "في إيه قدامي", "قولي إيه اللي حواليا",
        "إيه اللي بتشوفه", "وش قدامي", "وش اللي حولي", "وش فيه قدامي", "وش تشوف",
        "واش كاين قدامي", "شنو كاين قدامي", "شنو اللي حواليي", "وصف لي اللي قدامي",
        "شو حولي", "وصفلي المكان", "ايش قدامي", "ايش حولي", "إيه اللي موجود قدامي",
        "قولي اللي قدامي", "صف لي ما تراه", "اوصف لي المحيط", "وش الموجود حولي",
        "شنو اكو قدامي", "شو في هون",
        "شو عم يصير هون", "شو الي عم بصير حواليي", "شو صاير حولي", "شو في بهالمكان",
        "وبصير حولي", "وبصير حولي في هذا المكان",
    ],
    "check_color": [
        "ما لون هذا", "ما لون هذا الشيء", "ما هو لون القميص", "أخبرني بلون هذا",
        "هل هذا أحمر", "ما لون السيارة", "ما لون الكرسي",
        "شو لون هاد", "شو لون هاي القطعة", "شو لون هاي الشنطة", "قلي شو لونه",
        "لون هاد شو", "شو لون القميص هاد",
        "إيه لون ده", "إيه لون القميص ده", "قولي لونه إيه", "لونه إيه ده",
        "ايش لون هذا", "وش لون هذا", "وش لون السيارة", "اي لون هذا", "لونه ايش",
        "شنو لون هذا", "أش لون هاد", "شنو لونه",
        "ما هو لون هذا", "ما لون الباب", "ما لون هذه الشنطة", "شو لون الباب",
        "لونه شو", "إيه لون الكرسي ده", "ايش لون القميص", "اللون ايش",
        "شو لون الكنبة", "ما لون الكنبة",
        "شو لون هاي البلوزة", "شو لون البنطلون", "شو لونها", "شو لون الجاكيت اللي معي",
        "شولون", "شولون هاد", "لبلوس المسيكة شولون",
    ],
    "read_text": [
        "اقرأ", "اقرأ لي هذا", "اقرأ لي النص", "اقرأ ما هو مكتوب", "اقرأ اللافتة",
        "اقرأ لي الورقة", "اقرأ لي العنوان", "اقرأ لي القائمة", "هل يوجد نص مكتوب",
        "شو مكتوب هون", "شو مكتوب هنا", "اقرألي هاد", "شو مكتوب عاللافتة",
        "اقرالي اللي مكتوب", "اقرأ الكتاب",
        "إيه المكتوب ده", "اقرا لي الورقة دي", "إقرا اللوحة دي", "اقرالي العنوان",
        "وش مكتوب هنا", "وش المكتوب هنا", "ايش مكتوب", "شنو مكتوب", "واش مكتوب هنا",
        "ماذا يوجد مكتوب", "اقرأ لي ما مكتوب على الباب", "شو مكتوب عالورقة",
        "اقرالي اللوحة", "اقرأ لي رقم الغرفة", "ايش مكتوب على اللافتة",
        "إيه المكتوب على الباب ده", "اقرأ لي الملصق", "اقرا اللي على العلبة",
        "اقرأ لي تاريخ الانتهاء", "شو مكتوب على العلبة", "اقرا لي الكتابة اللي عالورقة",
        "اقرأ للتاريخ",
    ],
    "check_distance": [
        "كم يبعد هذا الشيء", "كم المسافة بيني وبين الباب", "كم تبعد الطاولة",
        "كم المسافة", "هل هو بعيد", "هل الكرسي قريب مني", "كم يبعد عني",
        "كم المسافة بيني وبين أقرب شيء", "كم خطوة للباب", "كم خطوة أحتاج",
        "قديش بعد الباب عني", "قديش المسافة", "قد إيش بعيد", "شو بعده عني",
        "بعد قديش عني", "قديش بعيد الكرسي",
        "كام متر بيني وبين الحيطة", "المسافة كام", "كام خطوة", "هو بعيد قد إيه",
        "وش المسافة", "كم بعده", "شكد المسافة", "شكد بعد الباب", "قد ايش قريب",
        "كم تبعد السيارة", "كم متر بيني وبين الباب", "كم باقي للباب",
        "قديش باقي على الباب", "كام خطوة للباب", "الباب بعيد", "شو المسافة للحيط",
        "كم المسافة للدرج", "هل الباب قريب", "شكد باقي للباب",
        "قديش بيفصلني عن الباب", "كم بيفصلني عن الباب", "شو بيفصلني عن الحيط",
        "قديش بعد الحيط عني", "كم يبعد الحيط اللي قدامي",
        "كيف يفصلني عن الحيطة", "كيف يفصلني عن الحياطة اللي بوجهة",
    ],
    "find_object": [
        "أين الكرسي", "أين الطاولة", "أين الباب", "دلني على الكرسي", "دلني على الباب",
        "ابحث لي عن الطاولة", "هل يوجد كرسي قريب", "وجهني إلى الباب",
        "وين الكرسي", "وين الباب", "وين الطاولة", "وين أقرب كرسي", "وين في كرسي",
        "دوّر لي على المفاتيح", "وديني على الباب", "لاقيلي كرسي", "وين مكان الطاولة",
        "فين الكرسي", "فين الباب", "فين الترابيزة", "فيه كرسي هنا", "هل في باب قريب",
        "وش مكان الباب", "أين أجلس", "وين اجلس",
        "وين الحيطة", "وين العتبة", "وين الدرج", "وين العصاية",
        "وين المفتاح", "وين الهاتف", "وين الجوال", "دلني على الطاولة", "ابحث عن الباب",
        "فين المفاتيح", "فين الموبايل", "وين السلم", "وين المصعد", "وين الاسانسير",
        "وين الكنبة", "لاقيلي الباب", "دورلي على الجوال", "وش مكان الكرسي", "أين المصعد",
    ],
    "check_obstacles": [
        "هل الطريق آمن", "هل يوجد عائق أمامي", "هل الطريق سالك", "هل أستطيع المشي",
        "هل المكان آمن", "نبهني إذا وجد عائق", "راقب الطريق لي", "احذر من العوائق",
        "هل الممر خالي", "هل يوجد درج أمامي", "هل في حفرة قدامي",
        "هل في عوائق قدامي", "هل أقدر أمشي", "في خطر قدامي", "نبهني لو في عائق",
        "الطريق مفتوح", "هل ممكن أمشي بأمان", "شو العوائق اللي قدامي",
        "فيه حاجة تعترض طريقي", "الطريق فاضي", "الطريق خالي", "نبهني إذا في شي بالطريق",
        "هل أمشي بأمان", "في عوائق في الطريق",
        "في حد قدامي", "هل الطريق مسدود", "الطريق بيتحمل امشي فيه",
        "هل في شي قدامي", "هل يوجد شيء يعيق طريقي", "الطريق سالك", "في عقبة قدامي",
        "هل في سلالم قدامي", "هل في درج", "فيه حاجة قدامي", "هل الطريق نظيف",
        "تأكد من الطريق", "هل اقدر اتحرك للامام",
        "هل الطريق خالي من العوائق", "في شي بيعيق طريقي", "هل في شي ممكن اتعثر فيه",
        "هل أقدر امشي لقدام",
    ],
    # قراءة العملات الورقية
    "read_money": [
        "كم قيمة هذه الورقة", "ما فئة هذه الورقة النقدية", "كم هذه العملة",
        "ما قيمة هذا المال", "أخبرني بفئة الورقة", "كم قيمة النقود التي بيدي",
        "قديش هاي الورقة", "شو فئة هاي العملة", "كم هاي الورقة", "قديش قيمة هاد المصاري",
        "هاي كم دينار", "هاي كم ورقة", "هاي الورقة بكم", "شو فئة هاد الدينار",
        "كام الورقة دي", "الورقة دي بكام", "فئة الفلوس دي كام", "دي كام جنيه",
        "كم هذي الورقة", "وش فئة هذي الورقة", "هذي كم ريال", "شكد هذي الورقة",
        "كم الورقة النقدية", "شو الورقة اللي بإيدي كم", "قديش الفلوس اللي بإيدي",
    ],
    # إشارة المرور
    "traffic_light": [
        "ما لون إشارة المرور", "هل الإشارة خضراء", "هل أستطيع العبور", "هل الإشارة حمراء",
        "هل يمكنني عبور الشارع", "ما حالة إشارة المرور", "هل الضوء أخضر",
        "شو لون الإشارة", "الإشارة خضرا", "الإشارة حمرا", "بقدر اعبر الشارع", "بقدر اقطع",
        "هل أقدر أعبر", "شو لون الاشارة اللي قدامي", "شو لون الضو", "الضو اخضر",
        "الإشارة لونها إيه", "أقدر أعدي الشارع", "هل أعدي دلوقتي", "الاشارة خضرا ولا حمرا",
        "وش لون الاشارة", "اقدر اعبر الشارع", "الاشارة مفتوحة", "اشارة المرور شو لونها",
        "هل الاشارة مفتوحة", "اقدر اقطع الشارع", "هل الشارع سالك للعبور",
    ],
    # عدّ الأشخاص
    "count_people": [
        "كم شخص أمامي", "كم عدد الأشخاص حولي", "هل يوجد أحد أمامي", "هل أنا وحدي",
        "كم شخصا هنا", "كم إنسان قريب مني", "هل هناك أشخاص قريبون",
        "كم شخص قدامي", "كم واحد حولي", "في حدا قدامي", "في ناس حواليي", "قديش في ناس هون",
        "كام شخص قدامي", "فيه حد قدامي", "في كام واحد هنا", "هل في حد جنبي",
        "فيه ناس حولي", "كم واحد قدامي", "وش عدد الناس هنا",
        "في أحد قدامي", "هل في حدا جنبي", "حدا موجود هون", "كم عدد الناس هون",
    ],
    # إعادة آخر إجابة
    "repeat_last": [
        "أعد", "أعد ما قلت", "كرر", "كرر الإجابة", "ماذا قلت", "لم أسمع", "أعد الجواب",
        "عيد", "عيد اللي قلته", "شو قلت", "ما سمعت", "عيدها", "عيد الجواب", "شو قلتلي",
        "قول تاني", "كرر تاني", "قلت إيه", "مسمعتش", "عيد تاني", "قول كمان مرة",
        "وش قلت", "عد الجواب", "ما سمعت وش قلت", "عيدها مرة ثانية", "كرر لي",
    ],
    EMERGENCY: [
        "قف", "توقف", "وقف", "قف مكانك", "توقف فورا", "احذر فورا", "ستوب",
        "قف قف", "وقفني", "لا تتحرك", "خطر", "يلا وقف", "وقفوا",
        "اثبت", "حاسب", "دير بالك", "ابعد", "اوقف بسرعة",
        "قف الان", "توقف الان", "اوقف", "وقف وقف",
        "انتبه", "احذر", "انتبه سيارة", "حاسب سيارة", "دير بالك سيارة جاية",
        "في سيارة جاية", "سيارة جاي", "انتبه في سيارة",
        "انتبه في سيار جائع",
    ],
    UNKNOWN: [
        "كيف حالك", "ما اسمك", "ما هو الطقس اليوم", "احكي لي نكتة", "شغل الموسيقى",
        "اتصل بأمي", "ما هي عاصمة فرنسا", "أنا جائع", "مرحبا", "شكرا لك",
        "كيفك شو الأخبار", "شو اخبارك", "إزيك عامل إيه", "كيف الحال",
        "بدي اروح عالبيت", "احكيلي قصة", "شو رأيك بالمباراة", "ما هو سعر الدولار",
        "أريد أن أنام", "سأذهب إلى العمل غدا", "الجو حلو اليوم", "كم الساعة الآن",
        "ممكن تساعدني في الواجب", "أنا تعبان اليوم", "صباح الخير", "مع السلامة",
        "شو الطقس بكرا", "شغللي اغنية", "كم عمرك", "من صنعك", "ما هي اخبار اليوم",
        "نسيت مفاتيح السيارة في البيت", "حلو الجو", "لا شي", "تمام", "اوكي شكرا",
        "اه", "نعم", "لا", "ايوه", "اه فهمت", "ممتاز", "لا اريد شيئا",
        # Hard negatives: كلمات قريبة من الأوامر لكنها ليست أوامر
        "الكرسي مريح جدا", "اشتريت طاولة جديدة", "الباب مفتوح", "لون السماء جميل",
        "قرأت كتابا امس", "كم المسافة بين عمان والعقبة", "اين تقع باريس",
        "كم سعر الكرسي", "الطاولة في المطبخ جديدة", "فتحت الباب وخرجت",
        "احب اللون الازرق", "وقفت عند الاشارة امس", "الدرج في بيتنا طويل",
        "نسيت المفتاح في المكتب", "هاتفي قديم", "السيارة ما زالت في المصلح",
        "المسافة بين البيت والمدرسة طويلة", "شو رأيك بلون السيارة الجديدة",
        "لون القميص كان كحلي", "اشتريت قميص جديد امبارح", "البلوزة حلوة كتير",
        "انا لابس بلوزة سودا", "التاريخ اليوم الجمعة", "العلبة فاضية",
        "السيارة اللي اشتريتها جديدة", "الحيط اللي بالبيت مدهون جديد",
        "شو بدنا ناكل اليوم", "بدي قهوة", "تعال لهون", "ما فهمت عليك", "شو بتقدر تعمل",
        "لون الجميس اللي اشتريتهم بارح كهلي",
        "شو هاد الكلام", "ما هذا الجمال", "ايش هالحكي", "إيه الجمال ده", "وش هذا الازعاج",
        "هذا شيء غريب", "ما هذا الكلام", "شو هالسؤال", "هاد الشي حلو", "الورقة على الطاولة",
        "الاشارة بعيدة عن البيت", "الناس كلها راحت", "كرر الكلمة بعد المعلم",
        "اعطني ورقة وقلم", "الشارع طويل", "في ناس كتير بالسوق امبارح", "قلت لك امس",
        "شو هالبرد", "ما هذه الحياة", "ايش هالطقس", "اشتريت ورقة جديدة",
    ],
}


# ==========================================================================
# 5.1) الأوامر الثابتة (Closed-set): النية -> الجملة الموحّدة (هي المخرج النهائي)
# ==========================================================================
COMMANDS: Dict[str, dict] = {
    "identify_object": {"canonical": "ما هذا الذي أمامي",
                        "answers": ["هذا {object}.", "لم أتعرّف على هذا الشيء بوضوح."]},
    "describe_scene": {"canonical": "ماذا أمامي",
                       "answers": ["أمامك {objects}.", "أرى {objects} حولك."]},
    "check_color": {"canonical": "ما لون هذا", "canonical_obj": "ما لون {obj}",
                    "answers": ["اللون {color}."]},
    "read_text": {"canonical": "اقرأ لي النص",
                  "answers": ["مكتوب: {text}.", "لم أجد نصاً واضحاً."]},
    "check_distance": {"canonical": "كم المسافة", "canonical_obj": "كم المسافة إلى {obj}",
                       "answers": ["{obj} على بعد {meters} متر."]},
    "find_object": {"canonical": "أين الشيء", "canonical_obj": "أين {obj}",
                    "answers": ["{obj} {direction} على بعد {meters} متر.", "لا أرى {obj} حالياً."]},
    "check_obstacles": {"canonical": "هل الطريق آمن",
                        "answers": ["الطريق آمن.", "انتبه، يوجد {obstacle} أمامك."]},
    "read_money": {"canonical": "كم قيمة هذه الورقة النقدية",
                   "answers": ["الفئة {amount}."]},
    "traffic_light": {"canonical": "ما لون إشارة المرور",
                      "answers": ["الإشارة {color}.", "لا أرى إشارة مرور."]},
    "count_people": {"canonical": "كم شخصاً أمامي",
                     "answers": ["يوجد {count} أشخاص أمامك.", "لا يوجد أحد أمامك."]},
    "repeat_last": {"canonical": "أعد آخر إجابة", "answers": []},
    EMERGENCY: {"canonical": "قف", "answers": ["قف! خطر."]},
}

# كيانات تُستخرج لهذه النوايا فقط (لبناء canonical_obj مثل "ما لون الكرسي")
ENTITY_INTENTS = ("find_object", "check_distance", "check_color", "check_obstacles")


def build_canonical(intent: str, entities: Dict[str, str]) -> Optional[str]:
    spec = COMMANDS.get(intent)
    if not spec:
        return None
    obj = entities.get("object")
    if obj and "canonical_obj" in spec:
        return spec["canonical_obj"].format(obj=EntityExtractor.arabic_name(obj))
    return spec["canonical"]


def load_extra_samples(path: Path) -> Dict[str, List[str]]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: list(v) for k, v in data.items() if isinstance(v, list)}
    except (OSError, ValueError):
        logger.exception("تعذّرت قراءة %s (سيتم تجاهلها)", path)
        return {}


def add_extra_sample(cfg: PipelineConfig, text: str, label: str) -> None:
    if label not in INTENT_TRAINING_DATA:
        raise ValueError(f"نية غير معروفة: {label}. المتاح: {list(INTENT_TRAINING_DATA)}")
    path = cfg.extra_data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_extra_samples(path)
    bucket = data.setdefault(label, [])
    if text not in bucket:
        bucket.append(text)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ==========================================================================
# 6) Data Augmentation (للتدريب فقط)
# ==========================================================================
class TextAugmenter:
    _PREFIXES = ["لو سمحت", "من فضلك", "يا مساعد", "ممكن", "طيب", "يعني", "هلا"]
    _SUFFIXES = ["لو سمحت", "من فضلك", "الان", "بسرعه"]
    _CONFUSIONS = {
        "ض": "ظ", "ظ": "ض", "ذ": "ز", "ز": "ذ", "ث": "س", "ص": "س", "س": "ص",
        "ق": "ك", "ك": "ق", "ط": "ت", "ت": "ط", "ح": "ه", "ه": "ح", "غ": "خ", "خ": "غ",
    }

    def __init__(self, normalizer: ArabicTextNormalizer, rng: random.Random):
        self.norm = normalizer
        self.rng = rng

    def _prefix(self, t: str) -> str:
        return f"{self.rng.choice(self._PREFIXES)} {t}"

    def _suffix(self, t: str) -> str:
        return f"{t} {self.rng.choice(self._SUFFIXES)}"

    def _noise(self, t: str) -> str:
        words = t.split()
        idxs = [i for i, w in enumerate(words) if len(w) >= 4]
        if not idxs:
            return t
        i = self.rng.choice(idxs)
        w = words[i]
        pos = [j for j, ch in enumerate(w) if ch in self._CONFUSIONS]
        if not pos:
            return t
        j = self.rng.choice(pos)
        words[i] = w[:j] + self._CONFUSIONS[w[j]] + w[j + 1:]
        return " ".join(words)

    def _drop(self, t: str) -> str:
        words = t.split()
        if len(words) < 5:
            return t
        del words[self.rng.randrange(1, len(words))]
        return " ".join(words)

    def variants(self, text: str, n: int) -> List[str]:
        ops = [self._prefix, self._suffix, self._noise, self._drop,
               lambda t: self._noise(self._prefix(t)),
               lambda t: self._suffix(self._noise(t))]
        out: List[str] = []
        for _ in range(n * 8):
            if len(out) >= n:
                break
            v = self.norm(self.rng.choice(ops)(text))
            if v and v != text and v not in out:
                out.append(v)
        return out


# ==========================================================================
# 7) مصنّف النوايا: Frozen Encoder + SVM
# ==========================================================================
@dataclass
class Prediction:
    intent: str
    confidence: float
    raw_intent: str
    margin: float
    max_similarity: float
    needs_confirmation: bool
    alternatives: List[Tuple[str, float]]


def _auto_prefix(model_name: str) -> str:
    return "query: " if "e5" in model_name.lower() else ""


class IntentClassifier:
    _GRID: List[dict] = (
        [{"kernel": "rbf", "C": c, "gamma": g}
         for c in (1.0, 10.0, 100.0) for g in ("scale", 4.0, 16.0)]
        + [{"kernel": "linear", "C": c} for c in (0.1, 1.0, 10.0)]
    )
    _DEFAULT_PARAMS = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}

    def __init__(self, cfg: PipelineConfig, normalizer: ArabicTextNormalizer):
        self.cfg = cfg
        self.normalizer = normalizer
        self.embedder = None
        self.prefix = cfg.embed_prefix if cfg.embed_prefix is not None else _auto_prefix(cfg.embed_model)
        self.clf: Optional[SVC] = None
        self.params: dict = dict(self._DEFAULT_PARAMS)
        self.tuned_threshold: Optional[float] = None
        self.sim_floor: float = 0.0
        self.ref_X: Optional[np.ndarray] = None
        self.metrics: Dict[str, object] = {}

    # ----- التضمين (Encoder مجمّد) -----
    def load_embedder(self) -> None:
        if self.embedder is not None:
            return
        logger.info("Loading FROZEN embedding model: %s", self.cfg.embed_model)
        st = _lazy_import("sentence_transformers", "sentence-transformers")
        self.embedder = st.SentenceTransformer(self.cfg.embed_model, device="cpu")
        self.embedder.max_seq_length = self.cfg.embed_max_seq_len
        self.embedder.eval()
        for p in self.embedder.parameters():
            p.requires_grad_(False)

    def _embed(self, texts: List[str]) -> np.ndarray:
        self.load_embedder()
        vecs = self.embedder.encode(
            [self.prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    # ----- تجهيز البيانات -----
    def _merged_data(self, data: Optional[Dict[str, List[str]]]) -> Dict[str, List[str]]:
        base = {k: list(v) for k, v in (data or INTENT_TRAINING_DATA).items()}
        if data is None:
            for label, samples in load_extra_samples(self.cfg.extra_data_path).items():
                if label in base:
                    base[label].extend(samples)
                else:
                    logger.warning("تجاهل نية غير معروفة في extra_samples: %s", label)
        return base

    def _dedupe(self, data: Dict[str, List[str]]) -> Tuple[List[str], List[str]]:
        seen: Dict[str, str] = {}
        conflicts = set()
        for label, samples in data.items():
            for s in samples:
                norm = self.normalizer(s)
                if not norm:
                    continue
                if norm in seen and seen[norm] != label:
                    conflicts.add(norm)
                seen.setdefault(norm, label)
        if conflicts:
            logger.warning("حذف %d جملة متعارضة التصنيف: %s", len(conflicts), sorted(conflicts)[:5])
        pairs = [(t, l) for t, l in seen.items() if t not in conflicts]
        return [t for t, _ in pairs], [l for _, l in pairs]

    def _new_svm(self, params: dict, probability: bool) -> SVC:
        return SVC(probability=probability, class_weight="balanced",
                   random_state=self.cfg.random_seed, **params)

    # ----- التدريب -----
    def train(self, data: Optional[Dict[str, List[str]]] = None,
              evaluate: bool = True) -> Dict[str, object]:
        cfg = self.cfg
        texts, labels = self._dedupe(self._merged_data(data))
        counts = Counter(labels)
        if len(counts) < 2:
            raise ValueError("يلزم صنفان على الأقل للتدريب.")
        if min(counts.values()) < 5:
            raise ValueError(f"كل صنف يحتاج 5 عينات على الأقل: {dict(counts)}")

        rng = random.Random(cfg.random_seed)
        aug = TextAugmenter(self.normalizer, rng)
        all_texts: List[str] = []
        all_labels: List[str] = []
        groups: List[int] = []
        orig_rows: List[int] = []
        taken = set(texts)
        for i, (t, l) in enumerate(zip(texts, labels)):
            orig_rows.append(len(all_texts))
            all_texts.append(t); all_labels.append(l); groups.append(i)
        if cfg.augment_copies > 0:
            for i, (t, l) in enumerate(zip(texts, labels)):
                if l == EMERGENCY:               # أوامر الطوارئ قصيرة: لا تُعدَّل
                    continue
                for v in aug.variants(t, cfg.augment_copies):
                    if v in taken:
                        continue
                    taken.add(v)
                    all_texts.append(v); all_labels.append(l); groups.append(i)

        logger.info("Training data: %d originals -> %d with augmentation, %d classes",
                    len(texts), len(all_texts), len(counts))
        X_all = self._embed(all_texts)
        y_all = np.array(all_labels)
        g_all = np.array(groups)
        orig_rows_a = np.array(orig_rows)
        y_orig = y_all[orig_rows_a]
        classes = np.array(sorted(set(labels)))
        class_idx = {c: i for i, c in enumerate(classes)}

        params = dict(self._DEFAULT_PARAMS)
        thr = float(cfg.default_threshold)
        sim_floor = 0.0
        metrics: Dict[str, object] = {"n_original": len(texts), "n_augmented": len(all_texts)}

        if evaluate:
            k = min(cfg.cv_splits, min(counts.values()))
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=cfg.random_seed)
            folds = list(skf.split(np.zeros(len(texts)), y_orig))

            def train_rows(tr_i):
                return np.where(np.isin(g_all, tr_i))[0]

            # 1) Grid-Search بمقياس Macro-F1
            best_f1, best_params = -1.0, params
            for p in self._GRID:
                pred = np.empty(len(texts), dtype=object)
                for tr_i, te_i in folds:
                    rows = train_rows(tr_i)
                    m = self._new_svm(p, probability=False).fit(X_all[rows], y_all[rows])
                    pred[te_i] = m.predict(X_all[orig_rows_a[te_i]])
                f1 = f1_score(y_orig, pred.astype(str), average="macro", zero_division=0)
                logger.info("grid %-45s macro-F1=%.4f", p, f1)
                if f1 > best_f1 + 1e-9:
                    best_f1, best_params = f1, p
            params = dict(best_params)
            logger.info("Best SVM params: %s (macro-F1=%.4f)", params, best_f1)

            # 2) احتمالات Out-of-Fold + تشابه
            oof = np.zeros((len(texts), len(classes)), dtype=np.float64)
            sims = np.zeros(len(texts), dtype=np.float64)
            for tr_i, te_i in folds:
                rows = train_rows(tr_i)
                m = self._new_svm(params, probability=True).fit(X_all[rows], y_all[rows])
                P = m.predict_proba(X_all[orig_rows_a[te_i]])
                cols = [class_idx[c] for c in m.classes_]
                oof[np.ix_(te_i, cols)] = P
                ref = X_all[orig_rows_a[tr_i]]
                sims[te_i] = (X_all[orig_rows_a[te_i]] @ ref.T).max(axis=1)

            order = np.argsort(oof, axis=1)
            p1 = oof[np.arange(len(texts)), order[:, -1]]
            p2 = oof[np.arange(len(texts)), order[:, -2]]
            raw_pred = classes[order[:, -1]]

            ok = (raw_pred == y_orig) & (y_orig != UNKNOWN)
            if ok.sum() >= 10:
                sim_floor = float(np.percentile(sims[ok], cfg.sim_percentile))

            thr = self._tune_threshold(raw_pred, y_orig, p1, p2, sims, sim_floor)
            accepted = self._accept_mask(raw_pred, p1, p2, sims, thr, cfg.min_margin, sim_floor)
            final_pred = np.where(accepted, raw_pred, UNKNOWN)

            cmd = y_orig != UNKNOWN
            prec = float((final_pred[accepted] == y_orig[accepted]).mean()) if accepted.any() else 0.0
            metrics.update({
                "cv_folds": k, "best_params": params,
                "accuracy_raw": float((raw_pred == y_orig).mean()),
                "macro_f1_raw": float(f1_score(y_orig, raw_pred, average="macro", zero_division=0)),
                "threshold": thr, "sim_floor": sim_floor, "margin": cfg.min_margin,
                "precision_accepted": prec,
                "coverage": float(((final_pred == y_orig) & cmd).sum() / max(1, cmd.sum())),
                "false_accept_unknown": float(accepted[y_orig == UNKNOWN].mean())
                if (y_orig == UNKNOWN).any() else 0.0,
                "report": classification_report(y_orig, final_pred, labels=list(classes),
                                                zero_division=0, digits=3),
                "confusion_labels": list(classes),
                "confusion": confusion_matrix(y_orig, final_pred, labels=list(classes)).tolist(),
            })
            wrong = np.where(final_pred != y_orig)[0]
            metrics["errors"] = [
                (texts[i], str(y_orig[i]), str(final_pred[i]), round(float(p1[i]), 2))
                for i in wrong[:40]
            ]

        # --- النموذج النهائي على كل البيانات ---
        self.params = params
        self.tuned_threshold = thr
        self.sim_floor = sim_floor
        self.clf = self._new_svm(params, probability=True).fit(X_all, y_all)
        self.ref_X = X_all[orig_rows_a]
        self.metrics = metrics
        logger.info("SVM trained. Classes: %s | threshold=%.2f sim_floor=%.3f",
                    list(self.clf.classes_), thr, sim_floor)
        return metrics

    @staticmethod
    def _strict_mask(pred, p1, p2, sims, thr, margin, sim_floor) -> np.ndarray:
        # القبول = ليس unknown + احتمال كافٍ + هامش كافٍ + تشابه كافٍ مع عينات التدريب
        return (pred != UNKNOWN) & (p1 >= thr) & ((p1 - p2) >= margin) & (sims >= sim_floor)

    def _accept_mask(self, pred, p1, p2, sims, thr, margin, sim_floor) -> np.ndarray:
        return self._strict_mask(pred, p1, p2, sims, thr, margin, sim_floor)

    def _tune_threshold(self, raw_pred, y_true, p1, p2, sims, sim_floor) -> float:
        cfg = self.cfg
        best_fallback = (-1.0, float(cfg.default_threshold))
        for t in np.arange(0.40, 0.96, 0.01):
            acc = self._strict_mask(raw_pred, p1, p2, sims, t, cfg.min_margin, sim_floor) \
                & (raw_pred != EMERGENCY)
            if not acc.any():
                continue
            precision = float((raw_pred[acc] == y_true[acc]).mean())
            if precision >= cfg.target_precision:
                return float(np.clip(t, 0.55, 0.90))
            if precision > best_fallback[0]:
                best_fallback = (precision, float(t))
        logger.warning("لم يتحقق هدف الدقة %.2f؛ أفضل دقة ممكنة %.3f — زِد البيانات.",
                       cfg.target_precision, best_fallback[0])
        return float(np.clip(best_fallback[1], 0.55, 0.90))

    # ----- الحفظ والتحميل -----
    def _data_signature(self) -> str:
        texts, labels = self._dedupe(self._merged_data(None))
        blob = json.dumps([sorted(zip(texts, labels)), self.cfg.augment_copies,
                           self.cfg.random_seed], ensure_ascii=False)
        return hashlib.md5(blob.encode("utf-8")).hexdigest()

    def save(self, path: Optional[Path] = None) -> Path:
        if self.clf is None:
            raise RuntimeError("لا يوجد نموذج مدرَّب للحفظ.")
        path = Path(path or self.cfg.intent_model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MODEL_VERSION, "clf": self.clf, "data_sig": self._data_signature(),
            "embed_model": self.cfg.embed_model, "embed_prefix": self.prefix,
            "params": self.params, "threshold": self.tuned_threshold,
            "sim_floor": self.sim_floor, "ref_X": self.ref_X,
            "metrics": {k: v for k, v in self.metrics.items() if k != "errors"},
        }
        joblib.dump(payload, path, compress=3)
        logger.info("Saved intent model -> %s", path)
        return path

    def load(self, path: Optional[Path] = None) -> None:
        """تحذير: joblib/pickle لا يُحمَّل إلا من ملفات تثق بها."""
        path = Path(path or self.cfg.intent_model_path)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = joblib.load(path)
        if payload.get("version") != MODEL_VERSION:
            raise ValueError("صيغة النموذج المحفوظ قديمة. أعد التدريب.")
        if payload.get("data_sig") != self._data_signature():
            raise ValueError("بيانات التدريب تغيّرت منذ آخر تدريب. سيُعاد التدريب.")
        if payload.get("embed_model") != self.cfg.embed_model or payload.get("embed_prefix") != self.prefix:
            raise ValueError("النموذج المحفوظ مدرَّب بتضمين مختلف. أعد التدريب.")
        self.clf = payload["clf"]
        self.params = payload.get("params", self.params)
        self.tuned_threshold = payload.get("threshold")
        self.sim_floor = float(payload.get("sim_floor", 0.0))
        self.ref_X = payload.get("ref_X")
        self.metrics = payload.get("metrics", {})
        logger.info("Loaded intent model <- %s (thr=%s)", path, self.tuned_threshold)

    # ----- الاستدلال -----
    @property
    def threshold(self) -> float:
        if self.cfg.confidence_threshold is not None:
            return float(self.cfg.confidence_threshold)
        return float(self.tuned_threshold if self.tuned_threshold is not None
                     else self.cfg.default_threshold)

    def predict(self, normalized_text: str) -> Prediction:
        if self.clf is None:
            raise RuntimeError("المصنّف غير جاهز (لم يُدرَّب أو يُحمَّل).")
        vec = self._embed([normalized_text])
        proba = self.clf.predict_proba(vec)[0]
        order = np.argsort(proba)[::-1]
        classes = self.clf.classes_
        p1 = float(proba[order[0]])
        p2 = float(proba[order[1]]) if len(order) > 1 else 0.0
        raw = str(classes[order[0]])
        sim = float((self.ref_X @ vec[0]).max()) if self.ref_X is not None else 1.0
        margin = p1 - p2

        accepted = bool(self._accept_mask(
            np.array([raw]), np.array([p1]), np.array([p2]), np.array([sim]),
            self.threshold, self.cfg.min_margin, self.sim_floor)[0])
        final = raw if accepted else UNKNOWN
        # مرشّح معقول لم يجتز البوابات => اسأل المستخدم بدل التجاهل الصامت
        needs_conf = (not accepted) and raw != UNKNOWN and p1 >= self.cfg.confirm_floor
        alts = [(str(classes[i]), round(float(proba[i]), 4)) for i in order[:3]]
        return Prediction(final, p1, raw, margin, sim, needs_conf, alts)


# ==========================================================================
# 8) Faster-Whisper
# ==========================================================================
@dataclass
class STTResult:
    text: str
    confidence: float
    degenerate: bool = False


_REPEAT_CHAR = re.compile(r"(.)\1{4,}")


def _is_degenerate(text: str) -> bool:
    """يكشف حلقات التكرار قبل أن تصل للمصنّف."""
    if _REPEAT_CHAR.search(text):
        return True
    toks = text.split()
    return len(toks) >= 5 and Counter(toks).most_common(1)[0][1] >= 5


class WhisperTranscriber:
    _HALLUCINATIONS = {
        "اشتركوا في القناة", "اشترك في القناة", "شكرا للمشاهدة", "شكرا على المشاهدة",
        "ترجمة نانسي قنقر", "نانسي قنقر", "لا تنسوا الاشتراك في القناة",
        "اشتركوا في القناة وفعلوا الجرس", "موسيقى", "تصفيق", "الى اللقاء",
    }

    def __init__(self, cfg: PipelineConfig, normalizer: ArabicTextNormalizer):
        self.cfg = cfg
        self.normalizer = normalizer
        self.model = None
        self.device = "cpu"
        self.beam = 1
        self.retry_beam = 0
        self._params: set = set()
        self._norm_prompt = normalizer(cfg.initial_prompt)
        self._norm_halluc = {normalizer(h) for h in self._HALLUCINATIONS}

    @staticmethod
    def _cuda_available() -> bool:
        try:
            return _lazy_import("ctranslate2").get_cuda_device_count() > 0
        except Exception:
            return False

    def _plan(self) -> List[Tuple[str, str, str]]:
        cfg = self.cfg
        device = cfg.whisper_device
        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"
        size = cfg.whisper_size
        if size == "auto":
            size = "large-v3-turbo" if device == "cuda" else "small"
        comp = cfg.whisper_compute_type
        if comp == "auto":
            comp = "float16" if device == "cuda" else "int8"
        plans = [(size, device, comp)]
        if size == "large-v3-turbo":
            plans.append(("deepdml/faster-whisper-large-v3-turbo-ct2", device, comp))
        if device == "cuda":
            plans.append(("small", "cpu", "int8"))
        return plans

    def _set_beams(self) -> None:
        cuda = self.device == "cuda"
        cfg = self.cfg
        self.beam = cfg.whisper_beam_size or (5 if cuda else 1)
        self.retry_beam = (cfg.whisper_retry_beam_size
                           if cfg.whisper_retry_beam_size is not None else (0 if cuda else 5))

    def load(self) -> None:
        fw = _lazy_import("faster_whisper", "faster-whisper")
        last_exc: Optional[Exception] = None
        cuda_broken = False
        for size, device, comp in self._plan():
            if cuda_broken and device == "cuda":
                continue
            try:
                logger.info("Loading Faster-Whisper '%s' (%s/%s)", size, device, comp)
                self.model = fw.WhisperModel(size, device=device, compute_type=comp,
                                             cpu_threads=self.cfg.whisper_cpu_threads)
                self.device = device
                self._params = set(inspect.signature(self.model.transcribe).parameters)
                self._set_beams()
                self.transcribe(np.zeros(TARGET_SR, dtype=np.float32))   # فحص تشغيل حقيقي
                logger.info("Whisper ready: %s on %s | beam=%d retry_beam=%d",
                            size, device, self.beam, self.retry_beam)
                return
            except Exception as exc:
                last_exc = exc
                self.model = None
                if device == "cuda" and _is_cuda_lib_error(exc):
                    cuda_broken = True
                    logger.warning(
                        "مكتبات CUDA ناقصة (%s). للتسريع: pip install nvidia-cublas-cu12 "
                        "nvidia-cudnn-cu12 — سيُستخدم المعالج مؤقتاً.", exc)
                else:
                    logger.warning("فشل Whisper '%s' على %s: %s — تجربة بديل", size, device, exc)
        raise RuntimeError(f"تعذّر تحميل Whisper: {last_exc}")

    def transcribe(self, audio: np.ndarray, beam_size: Optional[int] = None) -> STTResult:
        if self.model is None:
            raise RuntimeError("نموذج Whisper غير محمّل.")
        cfg = self.cfg
        dur = len(audio) / TARGET_SR
        kwargs = dict(
            language=cfg.whisper_language, task="transcribe",
            beam_size=beam_size or self.beam, temperature=0.0,
            initial_prompt=cfg.initial_prompt or None,
            condition_on_previous_text=False, vad_filter=False, without_timestamps=True,
            no_speech_threshold=0.6, log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
        )
        if "max_new_tokens" in self._params:
            kwargs["max_new_tokens"] = int(min(224, dur * cfg.max_tokens_per_sec + 12))
        if "repetition_penalty" in self._params:
            kwargs["repetition_penalty"] = cfg.repetition_penalty
        if "no_repeat_ngram_size" in self._params:
            kwargs["no_repeat_ngram_size"] = cfg.no_repeat_ngram_size
        if "hotwords" in self._params and cfg.hotwords:
            kwargs["hotwords"] = cfg.hotwords
        segments, _info = self.model.transcribe(audio, **kwargs)

        parts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
            logprobs.append(seg.avg_logprob)
        text = " ".join(p for p in parts if p).strip()

        if _is_degenerate(text):
            return STTResult("", 0.0, degenerate=True)
        norm = self.normalizer(text)
        if not norm or norm in self._norm_halluc or (self._norm_prompt and norm == self._norm_prompt):
            return STTResult("", 0.0)
        conf = float(math.exp(np.mean(logprobs))) if logprobs else 0.0
        return STTResult(text, max(0.0, min(1.0, conf)))


# ==========================================================================
# 9) تحويل معدل العيّنة (Streaming)
# ==========================================================================
class StreamResampler:
    def __init__(self, in_sr: int, out_sr: int = TARGET_SR):
        self.in_sr, self.out_sr = in_sr, out_sr
        self.step = in_sr / out_sr
        self._sos = None
        if in_sr > out_sr:
            signal = _lazy_import("scipy.signal", "scipy")
            self._sig = signal
            self._sos = signal.butter(8, 0.45 * out_sr, btype="low", fs=in_sr, output="sos")
        self.reset()

    def reset(self) -> None:
        self._pos = 0.0
        self._tail = np.zeros(0, dtype=np.float32)
        self._zi = (np.zeros((self._sos.shape[0], 2)) if self._sos is not None else None)

    def process(self, block: np.ndarray) -> np.ndarray:
        x = block.astype(np.float64, copy=False)
        if self._sos is not None:
            x, self._zi = self._sig.sosfilt(self._sos, x, zi=self._zi)
        buf = np.concatenate([self._tail, x])
        n = len(buf)
        idx = np.arange(self._pos, n - 1, self.step)
        if idx.size == 0:
            self._tail = buf
            return np.zeros(0, dtype=np.float32)
        out = np.interp(idx, np.arange(n), buf)
        next_pos = idx[-1] + self.step
        consumed = int(min(math.floor(next_pos), n))
        self._tail = buf[consumed:]
        self._pos = next_pos - consumed
        return out.astype(np.float32)


# ==========================================================================
# 10) تقطيع الكلام بـ Silero VAD
# ==========================================================================
def _load_silero():
    torch = _lazy_import("torch")
    try:
        from silero_vad import VADIterator, load_silero_vad
        return load_silero_vad(), VADIterator
    except ImportError:
        logger.warning("حزمة silero-vad غير مثبتة، المحاولة عبر torch.hub")
        model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        return model, utils[3]


class VADSegmenter:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._torch = _lazy_import("torch")
        model, vad_iterator_cls = _load_silero()
        self._iterator = vad_iterator_cls(
            model, threshold=cfg.vad_threshold, sampling_rate=TARGET_SR,
            min_silence_duration_ms=cfg.vad_min_silence_ms,
            speech_pad_ms=cfg.vad_speech_pad_ms,
        )
        self._preroll: deque = deque(maxlen=max(1, int(cfg.preroll_ms * TARGET_SR / 1000 / VAD_FRAME)))
        self._buffer: List[np.ndarray] = []
        self._in_speech = False
        self._min_samples = int(cfg.min_utterance_ms * TARGET_SR / 1000)
        self._max_samples = int(cfg.max_utterance_s * TARGET_SR)

    def reset(self) -> None:
        self._iterator.reset_states()
        self._preroll.clear()
        self._buffer = []
        self._in_speech = False

    def process(self, frame: np.ndarray) -> Optional[np.ndarray]:
        with self._torch.no_grad():
            event = self._iterator(self._torch.from_numpy(frame), return_seconds=False)

        started_now = False
        if not self._in_speech:
            self._preroll.append(frame)
            if event and "start" in event:
                self._in_speech = True
                started_now = True
                self._buffer = list(self._preroll)
                self._preroll.clear()

        if self._in_speech:
            if not started_now:
                self._buffer.append(frame)
            ended = bool(event and "end" in event)
            too_long = len(self._buffer) * VAD_FRAME >= self._max_samples
            if ended or too_long:
                return self._finalize()
        return None

    def _finalize(self) -> Optional[np.ndarray]:
        audio = np.concatenate(self._buffer) if self._buffer else np.zeros(0, np.float32)
        self.reset()
        if len(audio) < self._min_samples:
            return None
        return audio.astype(np.float32, copy=False)


# ==========================================================================
# 11) المسار الكامل مع الخيوط والطوابير
# ==========================================================================
ResultCallback = Callable[[IntentResult], None]


class BlindAssistantPipeline:
    """
    [Capture] -> raw_q -> [VAD thread] -> utt_q -> [Worker: STT -> Fast-Path -> NLU] -> callback
    الاستماع لا يتوقف أثناء المعالجة.
    """

    def __init__(self, cfg: Optional[PipelineConfig] = None,
                 on_result: Optional[ResultCallback] = None,
                 on_emergency: Optional[ResultCallback] = None):
        self.cfg = cfg or PipelineConfig()
        self.on_result = on_result
        self.on_emergency = on_emergency

        self.normalizer = ArabicTextNormalizer()
        self.fast_path = EmergencyFastPath()
        self.entities = EntityExtractor(self.normalizer)
        self.stt = WhisperTranscriber(self.cfg, self.normalizer)
        self.intent = IntentClassifier(self.cfg, self.normalizer)
        self.segmenter: Optional[VADSegmenter] = None

        self._raw_q: queue.Queue = queue.Queue(maxsize=self.cfg.raw_queue_size)
        self._utt_q: queue.Queue = queue.Queue(maxsize=self.cfg.utterance_queue_size)
        self._results_q: queue.Queue = queue.Queue(maxsize=self.cfg.results_queue_size)

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._vad_reset = threading.Event()
        self._threads: List[threading.Thread] = []
        self._stream_sr = TARGET_SR
        self._resampler: Optional[StreamResampler] = None
        self._dropped_blocks = 0
        self._models_loaded = False
        self._nlu_loaded = False
        self._fatal_error: Optional[str] = None
        self._feedback_lock = threading.Lock()

    # ----- تحميل النماذج -----
    def load_nlu(self, force_retrain: bool = False) -> None:
        if self._nlu_loaded and not force_retrain:
            return
        _lazy_import("torch").set_num_threads(self.cfg.torch_threads)
        self.intent.load_embedder()
        if force_retrain:
            self.intent.train()
            self.intent.save()
        else:
            try:
                self.intent.load()
            except (FileNotFoundError, ValueError, KeyError, EOFError) as exc:
                logger.warning("تعذّر تحميل نموذج النوايا (%s) — سيتم التدريب الآن.", exc)
                self.intent.train()
                try:
                    self.intent.save()
                except OSError:
                    logger.exception("تعذّر حفظ النموذج (يعمل من الذاكرة فقط)")
        self._nlu_loaded = True

    def load_stt(self) -> None:
        if self.stt.model is None:
            self.stt.load()

    def load_models(self, force_retrain: bool = False) -> None:
        if self._models_loaded and not force_retrain:
            return
        self.load_nlu(force_retrain)
        self.load_stt()
        self.segmenter = VADSegmenter(self.cfg)
        try:
            self.intent.predict(self.normalizer("تسخين"))
        except Exception:
            logger.exception("Warm-up failed (غير حرج)")
        self._models_loaded = True
        logger.info("All models ready.")

    # ----- تحليل النص (يصلح للاختبار بدون مايك) -----
    def analyze_text(self, text: str, stt_conf: float = 0.0) -> Optional[IntentResult]:
        t0 = time.perf_counter()
        norm = self.normalizer(text)
        if not norm:
            return None

        keyword = self.fast_path.match(norm)
        if keyword:
            result = IntentResult(
                text=text, normalized=norm, intent=EMERGENCY, confidence=1.0,
                source="fast_path", is_emergency=True, matched_keyword=keyword,
                raw_intent=EMERGENCY, stt_confidence=round(stt_conf, 3),
                nlu_ms=(time.perf_counter() - t0) * 1000,
            )
            self._attach_command(result)
            return result

        pred = self.intent.predict(norm)
        target = pred.intent if pred.intent != UNKNOWN else (
            pred.raw_intent if pred.needs_confirmation else UNKNOWN)
        ents = self.entities.extract(norm) if target in ENTITY_INTENTS else {}
        result = IntentResult(
            text=text, normalized=norm, intent=pred.intent, confidence=round(pred.confidence, 4),
            source="svm", raw_intent=pred.raw_intent, entities=ents,
            is_emergency=(pred.intent == EMERGENCY),
            needs_confirmation=pred.needs_confirmation, alternatives=pred.alternatives,
            margin=round(pred.margin, 4), max_similarity=round(pred.max_similarity, 4),
            stt_confidence=round(stt_conf, 3),
            nlu_ms=(time.perf_counter() - t0) * 1000,
        )
        self._attach_command(result)
        return result

    @staticmethod
    def _attach_command(r: IntentResult) -> None:
        """يربط النتيجة بالأمر الثابت: هذا هو المخرج النهائي (الجملة الموحّدة)."""
        spec = COMMANDS.get(r.intent) if r.intent != UNKNOWN else None
        if spec:
            r.command_id = r.intent
            r.canonical = build_canonical(r.intent, r.entities)
            r.answers = list(spec["answers"])
        if r.needs_confirmation and r.raw_intent in COMMANDS:
            r.suggested_canonical = build_canonical(r.raw_intent, r.entities)

    # ----- التقاط الصوت -----
    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.debug("Audio status: %s", status)
        if self._paused.is_set():
            return
        try:
            self._raw_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self._dropped_blocks += 1

    def _open_stream(self):
        sd = _lazy_import("sounddevice")
        common = dict(device=self.cfg.input_device, channels=1, dtype="float32",
                      callback=self._audio_callback)
        try:
            self._stream_sr = TARGET_SR
            self._resampler = None
            return sd.InputStream(samplerate=TARGET_SR, blocksize=VAD_FRAME, **common)
        except (sd.PortAudioError, ValueError) as exc:
            info = sd.query_devices(self.cfg.input_device, "input")
            sr = int(info["default_samplerate"])
            logger.warning("الجهاز لا يدعم 16kHz (%s). سيُلتقط عند %d Hz ويُعاد تشكيله.", exc, sr)
            self._stream_sr = sr
            self._resampler = StreamResampler(sr)
            return sd.InputStream(samplerate=sr, blocksize=int(sr * VAD_FRAME / TARGET_SR), **common)

    def _capture_loop(self) -> None:
        retries = 0
        while not self._stop.is_set():
            try:
                stream = self._open_stream()
                with stream:
                    logger.info("Microphone is open (%d Hz).", self._stream_sr)
                    retries = 0
                    while not self._stop.is_set():
                        if not stream.active:
                            raise RuntimeError("Audio stream stopped unexpectedly")
                        time.sleep(0.1)
            except Exception as exc:
                retries += 1
                logger.error("Microphone error (%d/%d): %s", retries, self.cfg.mic_max_retries, exc)
                if retries > self.cfg.mic_max_retries:
                    self._fatal_error = f"Microphone unavailable: {exc}"
                    self._stop.set()
                    return
                self._stop.wait(1.0)

    # ----- خيط VAD -----
    def _vad_loop(self) -> None:
        carry = np.zeros(0, dtype=np.float32)
        while not self._stop.is_set():
            if self._vad_reset.is_set():
                self._vad_reset.clear()
                carry = np.zeros(0, dtype=np.float32)
                with self._raw_q.mutex:
                    self._raw_q.queue.clear()
                if self._resampler is not None:
                    self._resampler.reset()
                self.segmenter.reset()
            try:
                block = self._raw_q.get(timeout=0.1)
            except queue.Empty:
                continue

            resampler = self._resampler
            if resampler is not None:
                block = resampler.process(block)
            carry = np.concatenate([carry, block])

            while len(carry) >= VAD_FRAME:
                frame, carry = carry[:VAD_FRAME], carry[VAD_FRAME:]
                try:
                    utterance = self.segmenter.process(frame)
                except Exception:
                    logger.exception("VAD error — resetting segmenter")
                    self.segmenter.reset()
                    continue
                if utterance is not None:
                    self._enqueue_utterance(utterance)

    def _enqueue_utterance(self, audio: np.ndarray) -> None:
        item = (time.monotonic(), audio)
        while True:
            try:
                self._utt_q.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._utt_q.get_nowait()
                    logger.warning("طابور الجمل ممتلئ — تم حذف الأقدم.")
                except queue.Empty:
                    pass

    # ----- خيط المعالجة -----
    @staticmethod
    def _score(r: IntentResult) -> Tuple[bool, bool, float]:
        return (r.is_emergency, r.intent != UNKNOWN, r.confidence)

    def _should_retry(self, r: IntentResult, stt: STTResult) -> bool:
        if r.is_emergency or self.stt.retry_beam <= self.stt.beam:
            return False
        return r.needs_confirmation or stt.confidence < self.cfg.whisper_retry_below

    def process_audio(self, audio: np.ndarray) -> Optional[IntentResult]:
        """STT -> Fast-Path/NLU مع مرور Whisper ثانٍ عند الشك."""
        t0 = time.perf_counter()
        retried = False
        stt = self.stt.transcribe(audio, self.stt.beam)
        if not stt.text and stt.degenerate and self.stt.retry_beam > self.stt.beam:
            retried = True
            stt = self.stt.transcribe(audio, self.stt.retry_beam)
        if not stt.text:
            return None
        result = self.analyze_text(stt.text, stt.confidence)
        if result is not None and not retried and self._should_retry(result, stt):
            retried = True
            stt2 = self.stt.transcribe(audio, self.stt.retry_beam)
            if stt2.text:
                r2 = self.analyze_text(stt2.text, stt2.confidence)
                if r2 is not None and self._score(r2) >= self._score(result):
                    result = r2
        if result is None:
            return None
        result.retried = retried
        result.audio_s = round(len(audio) / TARGET_SR, 2)
        result.stt_ms = round((time.perf_counter() - t0) * 1000 - result.nlu_ms, 1)
        result.nlu_ms = round(result.nlu_ms, 1)
        return result

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                enq_t, audio = self._utt_q.get(timeout=0.1)
            except queue.Empty:
                continue

            wait_s = time.monotonic() - enq_t
            if wait_s > self.cfg.max_utterance_age_s:
                logger.warning("تجاهل جملة قديمة (%.1fs في الطابور).", wait_s)
                continue
            if float(np.sqrt(np.mean(np.square(audio)))) < self.cfg.min_rms:
                continue

            try:
                result = self.process_audio(audio)
            except Exception:
                logger.exception("Processing error (الخيط مستمر)")
                continue
            if result is None:
                continue

            result.queue_wait_ms = round(wait_s * 1000, 1)
            result.total_ms = round(result.queue_wait_ms + result.stt_ms + result.nlu_ms, 1)
            self._emit(result)

    def _log_uncertain(self, r: IntentResult) -> None:
        """يسجّل الجمل غير المؤكدة محلياً لمراجعتها وإضافتها للتدريب (--add)."""
        try:
            path = self.cfg.feedback_path
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {"ts": round(r.timestamp, 1), "text": r.text, "normalized": r.normalized,
                   "intent": r.intent, "raw_intent": r.raw_intent,
                   "confidence": r.confidence, "stt_confidence": r.stt_confidence,
                   "needs_confirmation": r.needs_confirmation}
            with self._feedback_lock, path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("feedback logging failed", exc_info=True)

    def _emit(self, result: IntentResult) -> None:
        if result.is_emergency and self.on_emergency:        # الطوارئ أولاً بدون تأخير
            self._safe_call(self.on_emergency, result)
        if self.on_result:
            self._safe_call(self.on_result, result)
        if (self.cfg.log_uncertain and not result.is_emergency
                and (result.intent == UNKNOWN or result.needs_confirmation)):
            self._log_uncertain(result)
        while True:
            try:
                self._results_q.put_nowait(result)
                break
            except queue.Full:
                try:
                    self._results_q.get_nowait()
                except queue.Empty:
                    pass

    @staticmethod
    def _safe_call(fn: ResultCallback, result: IntentResult) -> None:
        try:
            fn(result)
        except Exception:
            logger.exception("Callback raised an exception")

    # ----- واجهة التحكم -----
    def start(self) -> None:
        if self._threads:
            return
        self.load_models()
        self._stop.clear()
        self._fatal_error = None
        for name, target in (("capture", self._capture_loop),
                             ("vad", self._vad_loop),
                             ("worker", self._worker_loop)):
            t = threading.Thread(target=target, name=f"ba-{name}", daemon=True)
            t.start()
            self._threads.append(t)
        logger.info("Pipeline started.")

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3.0)
        self._threads.clear()
        logger.info("Pipeline stopped.")

    def pause(self) -> None:
        """أوقف الاستماع مؤقتاً (مثلاً أثناء نطق النظام بالـ TTS)."""
        self._paused.set()
        self._vad_reset.set()

    def resume(self) -> None:
        self._vad_reset.set()
        self._paused.clear()

    def results(self) -> Iterator[IntentResult]:
        while not self._stop.is_set():
            try:
                yield self._results_q.get(timeout=0.2)
            except queue.Empty:
                continue
        if self._fatal_error:
            raise RuntimeError(self._fatal_error)

    def __enter__(self) -> "BlindAssistantPipeline":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


# ==========================================================================
# 12) CLI: يطبع الجملة الموحّدة فقط
# ==========================================================================
_last_canonical: Optional[str] = None     # آخر جملة موحّدة (لأمر repeat_last)


def print_canonical(r: IntentResult) -> None:
    """الطباعة النهائية: الجملة الموحّدة + نوع الأمر (+ ما سمعه Whisper للمراجعة)."""
    global _last_canonical
    if r.is_emergency:
        print(f"\n🛑 {r.canonical}      [{EMERGENCY}]   (سمعت: {r.text})")
    elif r.command_id == "repeat_last":
        print(f"\n🔁 {_last_canonical or 'لا يوجد أمر سابق'}      [repeat_last]   (سمعت: {r.text})")
    elif r.canonical:
        _last_canonical = r.canonical
        print(f"\n📤 {r.canonical}      [{r.command_id}]   (سمعت: {r.text})")
    elif r.needs_confirmation and r.suggested_canonical:
        print(f"\n🤔 هل تقصد: «{r.suggested_canonical}»؟   (سمعت: {r.text})")
    else:
        print(f"\n❓ غير مفهوم / ليس أمراً   (سمعت: {r.text})")


def _print_metrics(m: Dict[str, object]) -> None:
    if "report" not in m:
        print("لا توجد مقاييس (تم التدريب بدون تقييم).")
        return
    print("\n" + "=" * 70)
    print(f" CV ({m['cv_folds']}-fold, grouped) | best SVM: {m['best_params']}")
    print(f" raw accuracy={m['accuracy_raw']:.3f}  raw macro-F1={m['macro_f1_raw']:.3f}")
    print(f" threshold={m['threshold']:.2f}  margin={m['margin']:.2f}  sim_floor={m['sim_floor']:.3f}")
    print(f" precision(accepted)={m['precision_accepted']:.3f}  coverage={m['coverage']:.3f}")
    print(f" false-accept(unknown->command)={m['false_accept_unknown']:.3f}   <- أهم رقم")
    print("=" * 70)
    print(m["report"])
    labels = m["confusion_labels"]
    print("Confusion matrix (الصفوف = الحقيقي، الأعمدة = المتوقع):")
    print("   " + " ".join(f"{l[:8]:>8}" for l in labels))
    for l, row in zip(labels, m["confusion"]):
        print(f"{l[:8]:>8} " + " ".join(f"{v:>8}" for v in row))
    if m.get("errors"):
        print("\nأخطاء الـ CV (النص، الحقيقي، المتوقع، الثقة) — أضف عينات مشابهة:")
        for t, y, p, c in m["errors"]:
            print(f"  '{t}'  true={y}  pred={p}  p={c}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind assistant: speech -> canonical command")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", type=int, default=None, help="رقم جهاز الإدخال (المايك)")
    ap.add_argument("--model-size", default=None, help="auto/tiny/base/small/medium/large-v3/large-v3-turbo")
    ap.add_argument("--whisper-device", default=None, choices=["auto", "cuda", "cpu"])
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--threshold", type=float, default=None, help="تجاوز يدوي للعتبة المعايرة")
    ap.add_argument("--train", action="store_true", help="درّب SVM مع تقرير CV واحفظه")
    ap.add_argument("--eval", action="store_true", help="تقرير CV فقط بدون حفظ")
    ap.add_argument("--add", type=str, default=None, help="أضف جملة للتدريب (مع --label)")
    ap.add_argument("--label", type=str, default=None)
    ap.add_argument("--text", type=str, default=None, help="اختبار على نص بدون مايك")
    ap.add_argument("--offline", action="store_true", help="يمنع اتصال HuggingFace بعد أول تحميل")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    if args.list_devices:
        print(_lazy_import("sounddevice").query_devices())
        return

    cfg = PipelineConfig(input_device=args.device)
    if args.model_size:
        cfg.whisper_size = args.model_size
    if args.whisper_device:
        cfg.whisper_device = args.whisper_device
    if args.embed_model:
        cfg.embed_model = args.embed_model
    if args.threshold is not None:
        cfg.confidence_threshold = args.threshold

    if args.add:
        if not args.label:
            ap.error("--add يتطلب --label")
        add_extra_sample(cfg, args.add, args.label)
        print(f"تمت الإضافة: '{args.add}' -> {args.label}. شغّل --train لإعادة التدريب.")
        return

    if args.train or args.eval:
        logging.getLogger().setLevel(logging.INFO)
        clf = IntentClassifier(cfg, ArabicTextNormalizer())
        _print_metrics(clf.train())
        if args.train:
            clf.save()
        return

    if args.text:
        pipe = BlindAssistantPipeline(cfg)
        pipe.load_nlu()
        r = pipe.analyze_text(args.text)
        if r is None:
            print("نص فارغ")
        else:
            print_canonical(r)
            print(f"   intent={r.intent} conf={r.confidence:.2f} margin={r.margin:.2f} "
                  f"sim={r.max_similarity:.2f} entities={r.entities}")
        return

    pipe = BlindAssistantPipeline(cfg, on_result=print_canonical)
    try:
        pipe.start()
        print("\n🎙️  جاهز. تحدّث (Ctrl+C للخروج)...\n")
        for _ in pipe.results():
            pass
    except KeyboardInterrupt:
        print("\nإيقاف...")
    except RuntimeError as exc:
        logger.error("%s", exc)
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
