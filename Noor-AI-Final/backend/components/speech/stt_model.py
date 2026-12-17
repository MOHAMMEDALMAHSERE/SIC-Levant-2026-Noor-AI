

from __future__ import annotations

import argparse
import difflib
import importlib
import inspect
import json
import logging
import math
import os
import sys
import queue
import random
import re
import threading
import time
import unicodedata
import wave
import warnings
import hashlib
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

# يمنع تحذيرات/تضارب الخيوط من tokenizers (يجب ضبطه قبل تحميل المكتبة)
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
        "ثبّت المتطلبات:\n"
        "pip install numpy scipy sounddevice faster-whisper silero-vad torch "
        "sentence-transformers scikit-learn joblib"
    ) from exc

logger = logging.getLogger("blind_assistant")
# sklearn>=1.9 يحذّر من SVC(probability=True) (سيُزال في 1.11). نثبّت scikit-learn<1.11 أو
# نستبدله لاحقاً بـ CalibratedClassifierCV؛ التحذير غير مؤثر على النتائج الآن.
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)

TARGET_SR = 16_000      # Silero VAD و Whisper يعملان على 16kHz Mono
VAD_FRAME = 512         # Silero VAD يقبل 512 عينة لكل إطار عند 16kHz (32ms)
UNKNOWN = "unknown"
EMERGENCY = "emergency_stop"
MODEL_VERSION = 3       # يرتفع عند تغيّر صيغة الملف المحفوظ (يُجبر إعادة التدريب)
# v1.0: GPU defaults set from the 13 Dec measurement (GTX 1650, 6 synthetic samples): int8_float16 gave the SAME
# word/character errors as float16 and was ~4x faster (median 2.0 s vs 8.0 s); beam 1 vs 5 made no difference
# in speed or errors, so the quality-first beam 5 is kept. Override with the environment variables.
GPU_DEFAULT_COMPUTE = os.environ.get("NOOR_WHISPER_GPU_COMPUTE", "int8_float16")
GPU_DEFAULT_BEAM = int(os.environ.get("NOOR_WHISPER_GPU_BEAM", "5"))


def _add_nvidia_dll_dirs() -> None:
    """
    ويندوز: CTranslate2 يحتاج cublas64_12.dll و cudnn*.dll. عند تثبيتهما بـ
        pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
    تُوضع الـ DLL داخل site-packages/nvidia/*/bin ولا يجدها النظام تلقائياً، فنضيفها هنا.
    """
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
                logger.debug("DLL dir added: %s", d)
    except Exception:
        logger.debug("nvidia dll dirs setup failed", exc_info=True)


_add_nvidia_dll_dirs()


def _is_cuda_oom(exc: Exception) -> bool:
    """v1.0: نفاد ذاكرة الـ GPU (ليس نقص مكتبات)."""
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg or "cuda_error_out_of_memory" in msg


def _is_cuda_lib_error(exc: Exception) -> bool:
    """خطأ مكتبات CUDA ناقصة (لا فائدة من تجربة موديل بديل على نفس الـ GPU)."""
    if _is_cuda_oom(exc):        # v1.0: OOM was reported as "missing CUDA libraries" (misleading)
        return False
    msg = str(exc).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", ".dll", "libcu"))


def _cuda_libs_ok() -> Tuple[bool, str]:
    """v1.0: preflight before choosing the GPU plan, so large-v3-turbo (~1.6 GB) is not downloaded
    when CTranslate2 could not run on the GPU anyway (no device / cuBLAS / cuDNN missing)."""
    import ctypes
    try:                       # load torch's own CUDA/cuDNN DLLs first if torch is installed: loading the pip
        import torch  # noqa: F401   nvidia-cudnn copy first made torch fail later (WinError 127, laptop 13 Dec)
    except Exception:  # noqa: BLE001
        pass
    try:
        n = _lazy_import("ctranslate2").get_cuda_device_count()
    except Exception as exc:  # noqa: BLE001
        return False, f"ctranslate2 unavailable ({exc})"
    if n <= 0:
        return False, "no CUDA device visible to CTranslate2"
    names = (("cublas64_12.dll", "cudnn_ops64_9.dll") if os.name == "nt"
             else ("libcublas.so.12", "libcudnn_ops.so.9"))
    missing = []
    for nm in names:
        try:
            ctypes.CDLL(nm) if os.name != "nt" else ctypes.WinDLL(nm)
        except OSError:
            missing.append(nm)
    if missing:
        return False, "CUDA libraries not found: " + ", ".join(missing) + \
            " (pip install nvidia-cublas-cu12 nvidia-cudnn-cu12)"
    return True, "ok"


def _lazy_import(module: str, pip_name: Optional[str] = None):
    """استيراد كسول للمكتبات الثقيلة (torch/whisper/...) كي لا تُحمَّل إلا عند الحاجة."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(
            f"مكتبة ناقصة: {module}. ثبّتها بالأمر: pip install {pip_name or module}"
        ) from exc


# ==========================================================================
# 1) الإعدادات
# ==========================================================================
@dataclass
class PipelineConfig:
    # --- الصوت و VAD ---
    input_device: Optional[int] = None      # None = المايك الافتراضي
    vad_threshold: float = 0.5              # حساسية Silero (أعلى = أقل حساسية للضجيج)
    vad_min_silence_ms: int = 450           # صمت يُنهي الجملة (أقل = استجابة أسرع)
    vad_speech_pad_ms: int = 200            # حشوة حول الكلام كي لا تُقص الحروف الأولى/الأخيرة
    preroll_ms: int = 400                   # صوت قبل بداية الكلام
    min_utterance_ms: int = 250             # تجاهل الفرقعات القصيرة جداً
    max_utterance_s: float = 12.0           # قص إجباري للجملة الطويلة
    min_rms: float = 0.004                  # أي مقطع أهدأ من هذا يُعتبر صمتاً/ضجيجاً ولا يُرسل لـ Whisper
    mic_max_retries: int = 5
    push_to_talk: bool = False              # True: لا VAD؛ التسجيل بين ptt_start() و ptt_stop()
    # --- تجهيز الصوت قبل Whisper (يحسّن الدقة مع المايكات الهادئة/المشوّهة) ---
    audio_prepare: bool = True
    audio_highpass_hz: float = 70.0         # يزيل الدمدمة/ضجيج المروحة منخفض التردد
    audio_target_rms: float = 0.08          # مستوى الصوت المستهدف بعد التطبيع
    audio_max_gain: float = 12.0            # سقف التكبير (حتى لا نضخّم الضجيج فقط)
    # --- المرور الثاني الذكي: عند الشك نعيد التفريغ بـ beam أكبر + كلمات الأوامر (hotwords) ---
    second_pass: bool = True
    second_pass_min_stt: float = 0.40       # لا نقبل فرضية المرور الثاني إن كانت ثقتها أقل (تمنع الهلوسة)
    second_pass_hotwords: str = ("ماذا أمامي، شو قدامي، ما لون هذا، كم المسافة، أين الكرسي، "
                                 "هل الطريق آمن، اقرأ لي النص، توقف")
    use_cues: bool = True                   # طبقة الإشارات الحتمية فوق الـ SVM
    cue_min_stt: float = 0.40               # إشارة صريحة مع ثقة STT أقل من هذا => اسأل بدل التنفيذ
    confirm_timeout_s: float = 8.0          # مهلة انتظار "نعم/لا" بعد "هل تقصد ...؟" (0 = تعطيل)

    # --- Whisper ---
    # "auto" = اختيار تلقائي حسب العتاد (الأسرع مع أعلى دقة ممكنة):
    #   GPU: large-v3-turbo + float16 + beam=5 (مرور واحد يكفي)
    #   CPU: small + int8 + greedy، ومرور ثانٍ (beam=5) فقط عند الشك
    whisper_size: str = "auto"
    whisper_device: str = "auto"            # auto | cuda | cpu
    whisper_compute_type: str = "auto"      # auto | float16 | int8 | int8_float16
    whisper_cpu_threads: int = max(4, min(8, (os.cpu_count() or 8) // 2))
    whisper_beam_size: Optional[int] = None         # None = تلقائي (GPU: 5، CPU: 1)
    whisper_retry_beam_size: Optional[int] = None   # None = تلقائي (GPU: معطّل، CPU: 5)؛ 0 = تعطيل
    whisper_retry_below: float = 0.40       # ثقة STT أقل من هذا => مرور ثانٍ
    whisper_language: str = "ar"
    # initial_prompt و hotwords فارغان عمداً: ظهرت حلقة تكرار ("للللل...") ويُحتمل أن
    # التحفيز يزيدها. فعّلهما بـ --hotwords بعد قياس الفرق عبر --eval-audio.
    initial_prompt: str = ""
    hotwords: str = ""
    # حماية من حلقات التكرار (تُبطئ وتُنتج نصاً عشوائياً)
    max_tokens_per_sec: float = 8.0         # سقف الرموز المولَّدة = مدة الصوت × هذا + 12
    repetition_penalty: float = 1.05
    no_repeat_ngram_size: int = 4

    # --- NLU (Encoder مجمّد + SVM) ---
    # E5 متعدد اللغات: أدق بكثير من MiniLM في العربية/اللهجات. بدائل:
    #   "intfloat/multilingual-e5-small"  (أخف)   |  "BAAI/bge-m3" (أثقل وأدق)
    #   "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (النسخة القديمة)
    embed_model: str = "intfloat/multilingual-e5-base"
    embed_prefix: Optional[str] = None      # None = تلقائي ("query: " لعائلة E5، فارغ لغيرها)
    embed_max_seq_len: int = 64             # الأوامر قصيرة: تسريع دون خسارة
    embed_device: str = "auto"              # auto: cuda إن توفّر في torch وإلا cpu

    confidence_threshold: Optional[float] = None   # None = تُحسب تلقائياً من الـ CV
    default_threshold: float = 0.75         # احتياطي إن لم تُحسب العتبة
    min_margin: float = 0.10                # أدنى فرق بين أعلى صنفين (يمنع التخمين المتقارب)
    confirm_floor: float = 0.45             # بين هذا والعتبة => needs_confirmation (اسأل المستخدم)
    target_precision: float = 0.97          # الدقة المطلوبة للأوامر المقبولة (تُحدِّد العتبة)
    sim_percentile: float = 2.0             # حد التشابه الأدنى = هذا المئين من عينات صحيحة (CV)

    # --- التدريب ---
    augment_copies: int = 4                 # عدد النسخ المعدّلة لكل جملة (0 = بدون Augmentation)
    cv_splits: int = 5
    random_seed: int = 42
    model_dir: Path = Path("models")
    intent_model_file: str = "intent_svm.joblib"
    extra_data_file: str = "extra_samples.json"    # عينات صحّحتها بنفسك (--add)
    feedback_file: str = "feedback.jsonl"          # جمل غير مؤكدة لمراجعتها لاحقاً
    log_uncertain: bool = True                     # تنبيه: يخزّن نصوص الكلام محلياً فقط
    save_failed_audio: bool = True                 # يحفظ صوت الجمل غير المؤكدة (محلياً) لتحليلها
    failed_audio_keep: int = 200                   # أقصى عدد ملفات unlabeled__ محفوظة
    failed_audio_dir_name: str = "failed_audio"
    audio_eval_dir_name: str = "audio_eval"
    torch_threads: int = 2

    # --- الطوابير والمعالجة ---
    raw_queue_size: int = 256
    utterance_queue_size: int = 8           # عند الامتلاء يُحذف الأقدم
    max_utterance_age_s: float = 15.0       # جملة أقدم من هذا لا معنى للرد عليها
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

    @property
    def failed_audio_dir(self) -> Path:
        return Path(self.model_dir) / self.failed_audio_dir_name

    @property
    def audio_eval_dir(self) -> Path:
        return Path(self.model_dir) / self.audio_eval_dir_name


@dataclass
class IntentResult:
    text: str                       # نص Whisper الخام
    normalized: str                 # بعد التطبيع
    intent: str                     # النية النهائية (قد تكون "unknown")
    confidence: float
    source: str                     # "fast_path" | "svm"
    is_emergency: bool = False
    matched_keyword: Optional[str] = None
    raw_intent: Optional[str] = None        # أعلى تصنيف قبل تطبيق بوابات الرفض
    needs_confirmation: bool = False        # مرشّح معقول لكن غير مؤكد => اسأل "هل تقصد ...؟"
    alternatives: List[Tuple[str, float]] = field(default_factory=list)  # أفضل 3 تصنيفات
    margin: float = 0.0                     # الفرق بين أعلى صنفين
    max_similarity: float = 0.0             # أعلى تشابه مع عينات التدريب
    stt_confidence: float = 0.0             # exp(avg_logprob) من Whisper
    retried: bool = False                   # هل استُخدم مرور Whisper الثاني
    # --- الأمر الثابت (Closed-set) الذي يُرسل لنظام الإجابة/TTS ---
    command_id: Optional[str] = None        # = اسم النية عند القبول
    canonical: Optional[str] = None         # الجملة الموحّدة مثل "ماذا أمامي"
    suggested_canonical: Optional[str] = None   # عند needs_confirmation: "هل تقصد ...؟"
    answers: List[str] = field(default_factory=list)   # قوالب الإجابة لهذا الأمر
    total_ms: float = 0.0                   # انتظار + STT + NLU
    confirmation: Optional[str] = None      # "confirmed" | "rejected" عند الرد بنعم/لا
    entities: Dict[str, str] = field(default_factory=dict)
    audio_s: float = 0.0
    queue_wait_ms: float = 0.0
    stt_ms: float = 0.0
    nlu_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


# ==========================================================================
# 2) تطبيع النص العربي
# ==========================================================================
class ArabicTextNormalizer:
    """تطبيع موحّد يُستخدم في التدريب والاستدلال معاً (مهم جداً أن يتطابقا)."""

    _TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
    _BIDI = re.compile(r"[​-‏‪-‮⁦-⁩﻿]")  # علامات الاتجاه الخفية
    _PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
    _DIGITS = str.maketrans(
        "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
    )

    def __call__(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text)
        text = self._BIDI.sub("", text)
        text = self._TASHKEEL.sub("", text).replace("ـ", "")   # تشكيل + تطويل
        text = re.sub("[إأآٱ]", "ا", text)
        text = (
            text.replace("ى", "ي").replace("ة", "ه")
            .replace("ؤ", "و").replace("ئ", "ي")
            .replace("ک", "ك").replace("ی", "ي")      # أشكال فارسية/أردية يُخرجها Whisper أحياناً
        )
        text = text.translate(self._DIGITS)
        text = self._PUNCT.sub(" ", text)
        text = re.sub(r"(.)\1{2,}", r"\1", text)    # "قففف" -> "قف"
        return re.sub(r"\s+", " ", text).strip().lower()


# ==========================================================================
# 3) مسار الاستجابة الفورية للأوامر الحرجة
# ==========================================================================
class EmergencyFastPath:
    """
    فحص Regex سريع جداً على النص المطبَّع قبل أي تضمين أو تصنيف.

    إصلاح مهم: النسخة القديمة كانت تلتقط "خطر" و"قف" في أي مكان من الجملة، فجملة مثل
    "في خطر قدامي" (سؤال عوائق) كانت تُعتبر طوارئ. الآن كل نمط له حد أقصى لعدد
    الكلمات: أمر الطوارئ الحقيقي قصير، أما الجمل الطويلة فتذهب للمصنّف.
    الأنماط تُكتب بصيغتها المطبَّعة (بدون همزات/تاء مربوطة).
    """

    # كائنات الخطر المتحرك/الأرضي (بعد التطبيع؛ الألف واللام اختيارية)
    _HAZARD = r"(?:ال)?(?:سيار\w*|دراج\w*|موتور\w*|حفر\w*|درج|سلم|عربي\w*)"

    # (النمط، أقصى عدد كلمات في الجملة كي يُعتبر طوارئ)
    DEFAULT_PATTERNS: List[Tuple[str, int]] = [
        (r"(?<!\S)(قف|قفي|قفوا|توقف|توقفي|وقف|وقفي|اوقف|ستوب)(?!\S)", 4),
        (r"(?<!\S)(احذر|حاذر|انتبه)\s+فورا(?!\S)", 4),
        (r"(?<!\S)لا\s+تتحرك(?!\S)", 4),
        (r"(?<!\S)خطر(?!\S)", 2),
        # تحذير قصير مفرد: "انتبه" / "احذر" / "حاسب"
        (r"(?<!\S)(انتبه|احذر|حاذر|حاسب)(?!\S)", 2),
        # "انتبه في سيارة" / "دير بالك حفرة" (بدون "من" كي لا تتعارض مع "احذر من العوائق")
        (r"(?<!\S)(انتبه|احذر|حاذر|حاسب|دير\s+بالك)\s+(?:في\s+|فيه\s+)?" + _HAZARD + r"(?!\S)", 6),
        # "سيارة جاي/جاية/جايع(خطأ ASR لـ جاي)/قادمة"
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
# 4) استخراج الكيانات (أسماء الأشياء) — قاموس + مطابقة تقريبية لأخطاء Whisper
# ==========================================================================
class EntityExtractor:
    _RAW = {
        "كرسي": "chair", "كراسي": "chair", "مقعد": "chair", "طاولة": "table",
        "ترابيزة": "table", "مائدة": "table", "باب": "door", "سلم": "stairs",
        "درج": "stairs", "سلالم": "stairs", "سيارة": "car", "شخص": "person",
        "انسان": "person", "حائط": "wall", "جدار": "wall", "حيطة": "wall", "حيط": "wall",
        "نافذة": "window", "شباك": "window", "مفتاح": "key", "مفاتيح": "key",
        "هاتف": "phone", "جوال": "phone", "موبايل": "phone", "شنطة": "bag",
        "حقيبة": "bag", "سرير": "bed", "كنبة": "sofa", "اريكة": "sofa",
        "مصعد": "elevator", "اسانسير": "elevator", "كوب": "cup", "كاس": "cup",
        "ثلاجة": "fridge", "شاشة": "screen", "حاسوب": "computer", "لابتوب": "computer",
        "زجاجة": "bottle", "قنينة": "bottle", "عتبة": "threshold", "حفرة": "hole",
        "تلفاز": "screen", "تلفزيون": "screen", "تلفاز": "screen", "تلفون": "phone",
        "دراجة": "bicycle", "بسكليت": "bicycle", "كلب": "dog", "قطة": "cat", "قط": "cat",
        "حافلة": "bus", "باص": "bus", "كتاب": "book", "نبتة": "plant", "شجرة": "tree",
        "مقعد": "chair", "دولاب": "wardrobe", "خزانة": "wardrobe", "مكتب": "desk",
    }
    # سوابق نحوية تُزال لمطابقة الكلمة المجرّدة (وال/بال/كال/فال/لل/ال/و/ب/ل/ف)
    _PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف")

    @classmethod
    def arabic_name(cls, obj: str) -> str:
        """اسم عربي معرّف للكيان (chair -> الكرسي) لبناء الجملة الموحّدة."""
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
        # 1) مطابقة تامة أولاً
        for token in tokens:
            for cand in self._candidates(token):
                if cand in self._lex:
                    return {"object": self._lex[cand], "surface": token}
        # 2) مطابقة تقريبية لأخطاء الإملاء/الصوت (كلمات 4 أحرف فأكثر فقط)
        for token in tokens:
            for cand in self._candidates(token):
                if len(cand) < 4:
                    continue
                close = difflib.get_close_matches(cand, self._keys, n=1, cutoff=0.85)
                if close:
                    return {"object": self._lex[close[0]], "surface": token}
        return {}

    MASK_TOKEN = "الشي"

    def _match_token(self, token: str) -> Optional[str]:
        for cand in self._candidates(token):
            if cand in self._lex:
                return self._lex[cand]
        for cand in self._candidates(token):
            if len(cand) >= 4:
                close = difflib.get_close_matches(cand, self._keys, n=1, cutoff=0.85)
                if close:
                    return self._lex[close[0]]
        return None

    def mask(self, normalized_text: str) -> str:
        """
        يستبدل اسم الشيء بكلمة موحّدة قبل التضمين: "لون الشخص" و"لون الكرسي" => نفس الجملة.
        فيتعلّم الـ SVM النيّة لا اسم الشيء (يُطبَّق في التدريب والاستدلال معاً).
        """
        out = []
        for tok in normalized_text.split():
            out.append(self.MASK_TOKEN if self._match_token(tok) else tok)
        return " ".join(out)



# ==========================================================================
# 4b) طبقة الإشارات (Cue Rules): قواعد حتمية تفهم الجملة مهما تغيّرت صياغتها
#     "ما هو لون الشخص الذي قدامي" / "شو لون الكنبة" / "لونه ايش" كلها فيها إشارة «لون» => check_color.
#     أدق وأسرع من الاعتماد على التضمين وحده، ولا تحتاج تدريباً. الـ SVM يبقى للجمل الغريبة.
# ==========================================================================
@dataclass
class CueMatch:
    intent: str
    strength: str                    # "strong" | "weak"
    mode: Optional[str] = None       # describe_scene: nearest | count | identify
    why: str = ""


class CueIntentRules:
    _PRE = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ك", "ف")
    _SUF = ("ها", "هم", "ه", "ي", "ك", "نا")

    _PAST = {"كان", "كانت", "كنت", "امبارح", "مبارح", "بارح", "البارحه", "اشتريت"}
    _PAST_PREFIX = ("اشتري", "كنت", "كانو")

    _LEX = {
        "find": ["وين", "اين", "فين", "ويين", "دلني", "دليني", "ابحث", "دور", "دورلي", "لاقي"],
        "color": ["لون", "الوان", "لونه", "لونها", "شولون", "ملون"],
        "color_weak": ["شلون", "شلونه", "شلونها"],
        "distance": ["مسافه", "يبعد", "تبعد", "ابعد", "بعيد", "بعيده", "قريب", "قريبه", "يبعدني", "تبعدني"],
        "baad": ["بعد", "بعده", "بعدها", "بعدي"],
        "read": ["اقرا", "اقرالي", "اقراه", "اقراها", "قراءه", "مكتوب", "لافته", "يافطه", "ورقه", "كتابه", "نص", "اقري"],
        "read_weak": ["كتاب", "كتابي", "اكتب"],
        "obstacle": ["عايق", "عوايق", "عائق", "عوائق", "سالك", "سالكه", "امن", "امان", "حاجز", "حواجز", "عقبه", "عقبات", "مانع", "موانع"],
        "walk": ["امشي", "اتحرك", "امضي", "اسير", "ماشي", "طريق"],
        "hazard": ["خطر", "خطير", "خطيره", "خطرة"],
        "nearest": ["اقرب", "الاقرب", "اقربهم"],
        "count": ["عدد", "كم"],
        "thing": ["اشياء", "اشيا", "شي", "اشي", "شيء", "حاجات", "حاجه", "عناصر", "اغراض", "اشيائ"],
        "ident": ["اسمه", "اسمها"],
        "demo": ["هذا", "هاد", "هاي", "هذه", "ده", "دي", "هادا", "هادي", "هادول", "هذي", "هيدا", "هيدي"],
        "wh": ["شو", "ايش", "وش", "ماذا", "ما", "ايه", "اي", "شنو", "قولي", "قلي", "اخبرني", "خبرني", "احكي", "احكيلي"],
        "loc": ["قدامي", "امامي", "حولي", "حوالي", "حواليي", "حواليا", "حولين", "قدام", "امام", "جدامي", "كدامي",
                "جدام", "حولنا", "قدامنا", "حوالينا", "قدامه", "قدامها", "جدامه", "هون", "هنا", "امامه", "امامها"],
        "describe": ["وصف", "اوصف", "صف", "وصفلي", "اوصفلي", "شوفي", "شوف", "تشوف", "بتشوف", "ترى", "شايف", "تري", "اشوف"],
    }

    def __init__(self, normalizer: ArabicTextNormalizer):
        self.norm = normalizer
        self._sets = {k: {normalizer(w) for w in ws} for k, ws in self._LEX.items()}
        # كل الكلمات الطويلة للمطابقة التقريبية (أخطاء Whisper): نربط الكلمة بالإشارة
        self._fuzzy = {}
        for k in ("find", "color", "distance", "read", "obstacle", "nearest", "describe"):
            for w in self._sets[k]:
                if len(w) >= 4:
                    self._fuzzy[w] = k
        self._fuzzy_keys = list(self._fuzzy)

    def _forms(self, tok: str) -> List[str]:
        forms = [tok]
        for p in self._PRE:
            if tok.startswith(p) and len(tok) - len(p) >= 2:
                forms.append(tok[len(p):])
        more = []
        for f in forms:
            for s_ in self._SUF:
                if f.endswith(s_) and len(f) - len(s_) >= 3:
                    more.append(f[:-len(s_)])
        return forms + more

    def flags(self, toks: List[str]) -> set:
        out = set()
        for tok in toks:
            hit = False
            for f in self._forms(tok):
                for k, st in self._sets.items():
                    if f in st:
                        out.add(k)
                        hit = True
            if not hit and len(tok) >= 5:
                close = difflib.get_close_matches(tok, self._fuzzy_keys, n=1, cutoff=0.84)
                if close:
                    out.add(self._fuzzy[close[0]])
        return out

    def match(self, normalized: str, has_object: bool = False) -> Optional[CueMatch]:
        toks = normalized.split()
        if not toks or len(toks) > 12:
            return None
        # جمل خبرية عن الماضي ("لون القميص اللي اشتريته امبارح كان كحلي") ليست أسئلة
        if any(t in self._PAST or t.startswith(self._PAST_PREFIX) for t in toks):
            return None
        F = self.flags(toks)
        pron = any(t in ("هو", "هي", "هوا") or t.endswith(("ه", "ها")) and len(t) > 3 and
                   t[:-1] in self._sets["distance"] | self._sets["color"] for t in toks)

        if "find" in F:
            return CueMatch("find_object", "strong", why="find")
        if "color" in F:
            return CueMatch("check_color", "strong", why="color")
        if "distance" in F or ("baad" in F and (has_object or pron or "wh" in F)):
            return CueMatch("check_distance", "strong", why="distance")
        if "read" in F:
            return CueMatch("read_text", "strong", why="read")
        if "obstacle" in F or ("hazard" in F and "thing" in F):
            return CueMatch("check_obstacles", "strong", why="obstacle")
        if "nearest" in F:
            return CueMatch("describe_scene", "strong", mode="nearest", why="nearest")
        if "count" in F and "thing" in F:
            return CueMatch("describe_scene", "strong", mode="count", why="count")
        if "ident" in F or ("demo" in F and "wh" in F and len(toks) <= 5):
            return CueMatch("describe_scene", "strong", mode="identify", why="identify")
        if "describe" in F or ("wh" in F and "loc" in F) or ({"loc"} <= F and len(toks) <= 3):
            return CueMatch("describe_scene", "strong", why="describe")
        # إشارات ضعيفة: لا تُنفَّذ وحدها بل تُقترح
        if "color_weak" in F and has_object:
            return CueMatch("check_color", "weak", why="color_weak")
        if "read_weak" in F:
            return CueMatch("read_text", "weak", why="read_weak")
        if "walk" in F:
            return CueMatch("check_obstacles", "weak", why="walk")
        if "hazard" in F:
            return CueMatch("check_obstacles", "weak", why="hazard")
        return None


# ==========================================================================
# 5) بيانات تدريب النوايا (فصحى + أردني/شامي + مصري + خليجي + مغاربي/عراقي)
#    وسّعها بجمل حقيقية من مستخدمين عبر --add؛ كلما زادت اللهجات زادت الدقة.
# ==========================================================================
INTENT_TRAINING_DATA: Dict[str, List[str]] = {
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
        # أخطاء Whisper الفعلية (من لوج التشغيل)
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
        # أخطاء Whisper الفعلية (شولون ملتصقة)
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
        # أخطاء Whisper الفعلية (قديش -> كيف، الحيط -> الحياطة)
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
    EMERGENCY: [
        "قف", "توقف", "وقف", "قف مكانك", "توقف فورا", "احذر فورا", "ستوب",
        "قف قف", "وقفني", "لا تتحرك", "خطر", "يلا وقف", "وقفوا",
        "اثبت", "حاسب", "دير بالك", "ابعد", "اوقف بسرعة",
        "قف الان", "توقف الان", "اوقف", "وقف وقف",
        "انتبه", "احذر", "انتبه سيارة", "حاسب سيارة", "دير بالك سيارة جاية",
        "في سيارة جاية", "سيارة جاي", "انتبه في سيارة",
        # خطأ Whisper الفعلي (جاي -> جائع)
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
        # --- Hard negatives: تحتوي كلمات (كرسي/باب/لون/مسافة/قرأ) لكنها ليست أوامر ---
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
        # خطأ Whisper الفعلي لجملة ليست أمراً
        "لون الجميس اللي اشتريتهم بارح كهلي",
    ],
}


# ==========================================================================
# 5.1) الأوامر الثابتة (Closed-set): كل نية = أمر واحد + قوالب إجابة لنظام الـ TTS
#      عدّل الجمل والقوالب كما تريد؛ {…} أماكن تعبئة يملؤها نظام الرؤية عندك.
# ==========================================================================
COMMANDS: Dict[str, dict] = {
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
    EMERGENCY: {"canonical": "قف", "answers": ["قف! خطر."]},
}


_N = ArabicTextNormalizer()
_YES = {_N(w) for w in ["نعم", "ايوه", "ايوا", "ايوة", "اي", "اه", "اجل", "صح", "صحيح",
                        "تمام", "اكيد", "طبعا", "يب", "اوكي", "اوك", "بلى", "ايو"]}
_NO = {_N(w) for w in ["لا", "لأ", "كلا", "لاء", "ابدا", "غلط", "الغاء", "الغي", "كنسل", "مش", "مو"]}
_YN_FILLER = {_N(w) for w in ["شكرا", "من", "فضلك", "لو", "سمحت", "يا", "مساعد", "هيك", "كده"]}


def parse_yes_no(normalized: str) -> Optional[bool]:
    """
    True=نعم، False=لا، None=ليس ردّ تأكيد. قاموس مغلق وكل الكلمات يجب أن تكون منه
    (فجملة مثل "اي لون هذا" لا تُفهم "نعم").
    """
    toks = normalized.split()
    if not toks or len(toks) > 4:
        return None
    yes = no = False
    for t in toks:
        if t in _YES:
            yes = True
        elif t in _NO:
            no = True
        elif t not in _YN_FILLER:
            return None
    if yes == no:
        return None
    return yes


def build_canonical(intent: str, entities: Dict[str, str]) -> Optional[str]:
    """يبني الجملة الموحّدة للنية (مع اسم الغرض إن وُجد)."""
    spec = COMMANDS.get(intent)
    if not spec:
        return None
    obj = entities.get("object")
    if obj and "canonical_obj" in spec:
        return spec["canonical_obj"].format(obj=EntityExtractor.arabic_name(obj))
    return spec["canonical"]



# قوالب تُولّد جمل تدريب إضافية بتنويعات لهجية (الشيء يُحجب أثناء التضمين فلا يهم أيّ شيء اخترنا)
_TEMPLATES: Dict[str, List[str]] = {
    "check_color": [
        "ما لون {X}", "شو لون {X}", "ايش لون {X}", "وش لون {X}", "ما هو لون {X} الذي امامي",
        "شو لون {X} اللي قدامي", "ما هو لون {X} اللي جدامي", "لون {X} ايش", "قولي لون {X}",
        "شو هو لون {X}", "ممكن تقول لي لون {X}", "اي لون {X}", "شو لونه", "ما لونه",
    ],
    "check_distance": [
        "كم يبعد {X}", "كم تبعد {X}", "كم المسافة الى {X}", "قديش بعد {X}", "كم بعد {X} عني",
        "هل {X} بعيد", "هل {X} قريب", "ما هي مسافة {X}", "شو مسافة {X}", "قديش المسافة لل{X}",
        "كم المسافة بيني وبين {X}", "هل هو بعيد", "هل هو قريب", "كم يبعد عني", "قديش بعيد",
    ],
    "find_object": [
        "اين {X}", "وين {X}", "فين {X}", "اين اجد {X}", "وين مكان {X}", "دلني على {X}",
        "وين ال{X} اللي هون", "هل في {X} قدامي", "هل يوجد {X} قريب", "دورلي على {X}", "ابحث لي عن {X}",
    ],
    "describe_scene": [
        "شو اقرب اشي قدامي", "ايش اقرب ايش", "ما هو اقرب شيء", "شو اسمه", "شو هذا", "ما هذا الذي امامي",
        "شو هاد", "كم شي قدامي", "شو عدد الاشياء اللي جدامي", "كم عدد الاشياء حولي", "ايش هاي",
        "شو الموجود قدامي", "شوفي قدامي", "شوف شو قدامي", "خبرني شو حولي",
    ],
    "check_obstacles": [
        "في اشي خطر", "هل في اشي خطر قدامي", "هل الطريق سالك", "في عائق قدامي", "اقدر امشي",
        "هل اقدر امشي", "هل في شي يعيق طريقي", "الطريق امن", "هل في عقبة قدامي", "في شي بوجهي",
    ],
}


def generate_template_samples(objects: Optional[List[str]] = None) -> Dict[str, List[str]]:
    objs = objects or ["الكرسي", "الشخص"]
    out: Dict[str, List[str]] = {}
    for intent, tpls in _TEMPLATES.items():
        rows: List[str] = []
        for t in tpls:
            if "{X}" in t:
                rows.extend(t.format(X=o) for o in objs)
            else:
                rows.append(t)
        out[intent] = rows
    return out


def load_extra_samples(path: Path) -> Dict[str, List[str]]:
    """عينات صحّحتها بنفسك عبر --add (JSON: {intent: [جمل]})."""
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
# 6) Data Augmentation — يحاكي أخطاء Whisper وتنويعات الكلام (للتدريب فقط)
# ==========================================================================
class TextAugmenter:
    """
    كل التعديلات تُطبَّق على نص مطبَّع مسبقاً ثم يُعاد تطبيعها.
    الهدف: SVM يتعلم أن "وين الكرسي لو سمحت" و"وين الكرسى" و"وين الكرصي" نفس النية.
    """

    _PREFIXES = ["لو سمحت", "من فضلك", "يا مساعد", "ممكن", "طيب", "يعني", "هلا"]
    _SUFFIXES = ["لو سمحت", "من فضلك", "الان", "بسرعه"]
    # التباسات صوتية شائعة في مخرجات ASR العربي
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
        if len(words) < 5:               # لا نحذف من الجمل القصيرة كي لا يتغير المعنى
            return t
        del words[self.rng.randrange(1, len(words))]   # لا نحذف الكلمة الأولى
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
# 7) مصنّف النوايا: Frozen Sentence-Encoder + SVM (الطبقة الأخيرة فقط تتدرب)
# ==========================================================================
@dataclass
class Prediction:
    intent: str                 # النية النهائية بعد البوابات
    confidence: float           # احتمال أعلى صنف
    raw_intent: str             # أعلى صنف قبل البوابات
    margin: float
    max_similarity: float
    needs_confirmation: bool
    alternatives: List[Tuple[str, float]]


def _auto_prefix(model_name: str) -> str:
    # نماذج E5 تتطلب بادئة "query: " وإلا تنخفض الدقة بشكل ملحوظ
    return "query: " if "e5" in model_name.lower() else ""


class IntentClassifier:
    # شبكة بحث صغيرة لـ SVM (تُقيَّم بـ Grouped-CV على Macro-F1)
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
        # معاملات تُحسب في التدريب وتُحفظ مع النموذج
        self.params: dict = dict(self._DEFAULT_PARAMS)
        self.tuned_threshold: Optional[float] = None
        self.sim_floor: float = 0.0
        self.ref_X: Optional[np.ndarray] = None     # تضمينات عينات التدريب الأصلية (لبوابة التشابه)
        self.metrics: Dict[str, object] = {}
        self.masker = None          # يُضبط من الـ Pipeline: دالة تحجب أسماء الأشياء قبل التضمين

    # ----- التضمين (Encoder مجمّد) -----
    def load_embedder(self) -> None:
        if self.embedder is not None:
            return
        logger.info("Loading FROZEN embedding model: %s", self.cfg.embed_model)
        st = _lazy_import("sentence_transformers", "sentence-transformers")
        dev = self.cfg.embed_device
        if dev == "auto":
            try:
                dev = "cuda" if _lazy_import("torch").cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
        try:
            self.embedder = st.SentenceTransformer(self.cfg.embed_model, device=dev)
        except Exception as exc:
            logger.warning("تعذّر تحميل التضمين على %s (%s) — استخدام CPU", dev, exc)
            dev = "cpu"
            self.embedder = st.SentenceTransformer(self.cfg.embed_model, device="cpu")
        logger.info("Embedder device: %s", dev)
        self.embedder.max_seq_length = self.cfg.embed_max_seq_len
        # تجميد كامل: وضع التقييم (يعطّل dropout) + منع أي تدرّج
        self.embedder.eval()
        for p in self.embedder.parameters():
            p.requires_grad_(False)

    def _embed(self, texts: List[str]) -> np.ndarray:
        self.load_embedder()
        if self.masker is not None:
            texts = [self.masker(t) for t in texts]
        vecs = self.embedder.encode(
            [self.prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    # ----- تجهيز البيانات -----
    def _merged_data(self, data: Optional[Dict[str, List[str]]]) -> Dict[str, List[str]]:
        base = {k: list(v) for k, v in (data or INTENT_TRAINING_DATA).items()}
        if data is None:                                  # ندمج عينات المستخدم فقط مع البيانات الافتراضية
            for label, samples in generate_template_samples().items():
                base.setdefault(label, []).extend(samples)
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
                    conflicts.add(norm)           # نفس الجملة بنيتين = ضجيج في التدريب
                seen.setdefault(norm, label)
        if conflicts:
            logger.warning("حذف %d جملة متعارضة التصنيف: %s", len(conflicts), sorted(conflicts)[:5])
        pairs = [(t, l) for t, l in seen.items() if t not in conflicts]
        return [t for t, _ in pairs], [l for _, l in pairs]

    def _new_svm(self, params: dict, probability: bool) -> SVC:
        # class_weight="balanced" لأن أصناف النوايا غير متساوية العدد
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
            raise ValueError(f"كل صنف يحتاج 5 عينات على الأقل (معايرة الاحتمالات): {dict(counts)}")

        # --- Augmentation: النسخ المعدّلة تحمل نفس group id لعينتها الأصلية ---
        rng = random.Random(cfg.random_seed)
        aug = TextAugmenter(self.normalizer, rng)
        all_texts: List[str] = []
        all_labels: List[str] = []
        groups: List[int] = []
        orig_rows: List[int] = []
        taken = set(texts)                       # يمنع تكرار نص أو تصادمه مع صنف آخر
        for i, (t, l) in enumerate(zip(texts, labels)):
            orig_rows.append(len(all_texts))
            all_texts.append(t); all_labels.append(l); groups.append(i)
        if cfg.augment_copies > 0:
            for i, (t, l) in enumerate(zip(texts, labels)):
                if l == EMERGENCY:               # أوامر الطوارئ قصيرة جداً: لا تُعدَّل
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
            # التقسيم على الجمل الأصلية؛ نسخها المعدّلة تتبعها (لا تسرّب بين train/test)
            folds = list(skf.split(np.zeros(len(texts)), y_orig))

            def train_rows(tr_i):
                return np.where(np.isin(g_all, tr_i))[0]

            # 1) Grid-Search بمقياس Macro-F1 على الجمل الأصلية فقط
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

            # 2) احتمالات Out-of-Fold + تشابه كل عينة مع عينات تدريب الطيّة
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

            # 3) حد التشابه الأدنى: مئين منخفض من العينات الصحيحة (غير unknown)
            ok = (raw_pred == y_orig) & (y_orig != UNKNOWN)
            if ok.sum() >= 10:
                sim_floor = float(np.percentile(sims[ok], cfg.sim_percentile))

            # 4) أدنى عتبة تحقق Precision المطلوبة => أعلى تغطية ممكنة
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
                # الأوامر الصحيحة التي قُبلت بصحة / الأوامر الحقيقية الكلية
                "coverage": float(((final_pred == y_orig) & cmd).sum() / max(1, cmd.sum())),
                # أخطر مقياس: جمل ليست أوامر لكن النظام نفّذها كأمر
                "false_accept_unknown": float(accepted[y_orig == UNKNOWN].mean())
                if (y_orig == UNKNOWN).any() else 0.0,
                "report": classification_report(y_orig, final_pred, labels=list(classes),
                                                zero_division=0, digits=3),
                "confusion_labels": list(classes),
                "confusion": confusion_matrix(y_orig, final_pred, labels=list(classes)).tolist(),
            })
            # أخطاء الـ CV بالتفصيل: أهم مصدر لتحسين البيانات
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
        # الطوارئ الحقيقية تُلتقط في EmergencyFastPath (Regex) قبل SVM، لذا لا نخفّف
        # البوابات هنا: التخفيف رفع قبول الجمل العادية كأوامر في الاختبار.
        return self._strict_mask(pred, p1, p2, sims, thr, margin, sim_floor)

    def _tune_threshold(self, raw_pred, y_true, p1, p2, sims, sim_floor) -> float:
        cfg = self.cfg
        best_fallback = (-1.0, float(cfg.default_threshold))
        for t in np.arange(0.40, 0.96, 0.01):
            # المعايرة على الأوامر العادية فقط؛ الطوارئ لها بوابتها المستقلة
            acc = self._strict_mask(raw_pred, p1, p2, sims, t, cfg.min_margin, sim_floor) \
                & (raw_pred != EMERGENCY)
            if not acc.any():
                continue
            precision = float((raw_pred[acc] == y_true[acc]).mean())
            if precision >= cfg.target_precision:
                return float(np.clip(t, 0.55, 0.90))       # أصغر عتبة تحقق الهدف
            if precision > best_fallback[0]:
                best_fallback = (precision, float(t))
        logger.warning("لم يتحقق هدف الدقة %.2f؛ أفضل دقة ممكنة %.3f — زِد البيانات.",
                       cfg.target_precision, best_fallback[0])
        return float(np.clip(best_fallback[1], 0.55, 0.90))

    # ----- الحفظ والتحميل -----
    def _data_signature(self) -> str:
        """بصمة بيانات التدريب + إعدادات الـ Augmentation: تتغير بتغيّر أي عينة."""
        texts, labels = self._dedupe(self._merged_data(None))
        blob = json.dumps([sorted(zip(texts, labels)), self.cfg.augment_copies,
                           self.cfg.random_seed, "mask-v1", self.masker is not None],
                          ensure_ascii=False)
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
            raise ValueError(
                f"النموذج المحفوظ مدرَّب بتضمين مختلف ({payload.get('embed_model')}) "
                f"عن الحالي ({self.cfg.embed_model}). أعد التدريب.")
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
        if self.cfg.confidence_threshold is not None:      # تجاوز يدوي (--threshold)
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
        p1, p2 = float(proba[order[0]]), float(proba[order[1]]) if len(order) > 1 else 0.0
        raw = str(classes[order[0]])
        sim = float((self.ref_X @ vec[0]).max()) if self.ref_X is not None else 1.0
        margin = p1 - p2

        accepted = bool(self._accept_mask(
            np.array([raw]), np.array([p1]), np.array([p2]), np.array([sim]),
            self.threshold, self.cfg.min_margin, self.sim_floor)[0])
        final = raw if accepted else UNKNOWN
        # مرشّح معقول لكنه لم يجتز البوابات => اسأل المستخدم بدل التجاهل الصامت
        needs_conf = (not accepted) and raw != UNKNOWN and p1 >= self.cfg.confirm_floor
        alts = [(str(classes[i]), round(float(proba[i]), 4)) for i in order[:3]]
        return Prediction(final, p1, raw, margin, sim, needs_conf, alts)


# ==========================================================================
# 8) Faster-Whisper
# ==========================================================================
@dataclass
class STTResult:
    text: str
    confidence: float           # exp(avg_logprob) في [0,1]
    degenerate: bool = False    # حلقة تكرار/هلوسة (النص مرفوض)


_REPEAT_CHAR = re.compile(r"(.)\1{4,}")    # نفس الحرف 5 مرات متتالية فأكثر (على النص الخام)


def _is_degenerate(text: str) -> bool:
    """يكشف حلقات التكرار ("للللل..." أو نفس الكلمة 5+ مرات) قبل أن تصل للمصنّف."""
    if _REPEAT_CHAR.search(text):
        return True
    toks = text.split()
    return len(toks) >= 5 and Counter(toks).most_common(1)[0][1] >= 5


def prepare_audio(audio: np.ndarray, cfg: "PipelineConfig") -> np.ndarray:
    """
    تجهيز الجملة قبل Whisper: إزالة DC، فلتر high-pass، ثم تطبيع المستوى (RMS) بسقف تكبير.
    الأصوات الهادئة تُنتج أخطاء كثيرة؛ هذا أرخص تحسين دقة ولا يضيف زمناً يُذكر (<2ms).
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.size < 800 or not cfg.audio_prepare:
        return x
    x = x - float(np.mean(x))
    if cfg.audio_highpass_hz > 0:
        try:
            sig = _lazy_import("scipy.signal", "scipy")
            sos = sig.butter(2, cfg.audio_highpass_hz, btype="high", fs=TARGET_SR, output="sos")
            x = sig.sosfilt(sos, x).astype(np.float32)
        except Exception:
            pass
    # RMS على الأجزاء الأعلى طاقة فقط (حتى لا يُخفض الصمت الطويل المتوسط فيُبالَغ في التكبير)
    frame = 320
    n = (len(x) // frame) * frame
    if n >= frame:
        fr = np.sqrt(np.mean(np.square(x[:n].reshape(-1, frame)), axis=1))
        voiced = fr[fr >= 0.5 * np.max(fr)]
        rms = float(np.mean(voiced)) if voiced.size else float(np.sqrt(np.mean(np.square(x))))
    else:
        rms = float(np.sqrt(np.mean(np.square(x))))
    if rms < 1e-5:
        return x
    peak = float(np.max(np.abs(x))) or 1.0
    gain = min(cfg.audio_target_rms / rms, cfg.audio_max_gain, 0.97 / peak)
    return (x * gain).astype(np.float32)


class AsrFixes:
    """
    تصحيح أخطاء Whisper المتكررة (قاموس خطأ -> صواب) قبل الـ NLU. الأخطاء المدمجة مأخوذة من لوج التشغيل
    الفعلي؛ وتستطيع إضافة أخطائك في ملف asr_fixes.json داخل مجلد النموذج: {"روفي": "شوفي", ...}.
    مطابقة كلمات كاملة فقط، فلا تُشوَّه كلمات صحيحة.
    """
    _BUILTIN = {
        "روفي": "شوفي", "جدامي": "قدامي", "كدامي": "قدامي", "جدام": "قدام",
        "افحالك": "كيف حالك", "ايفحالك": "كيف حالك", "اف حالك": "كيف حالك",
        "شولون": "شو لون", "اشفيه": "شو في", "اشي": "شي",
        "قدماي": "قدامي", "امامى": "امامي",
    }

    def __init__(self, normalizer: "ArabicTextNormalizer", path: Optional[Path] = None):
        fixes = dict(self._BUILTIN)
        if path is not None and Path(path).exists():
            try:
                fixes.update(json.loads(Path(path).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                logger.warning("تعذّرت قراءة %s", path)
        self._map = {normalizer(k): normalizer(v) for k, v in fixes.items() if normalizer(k)}
        keys = sorted(self._map, key=len, reverse=True)
        self._re = re.compile(r"(?<!\S)(?:" + "|".join(re.escape(k) for k in keys) + r")(?!\S)") if keys else None

    def __call__(self, norm: str) -> str:
        if not self._re:
            return norm
        return self._re.sub(lambda m: self._map[m.group(0)], norm)


class WhisperTranscriber:
    # عبارات هلوسة معروفة يولّدها Whisper على الضجيج بالعربية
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
        self.beam = 1               # تُحدَّد عند التحميل حسب العتاد
        self.retry_beam = 0
        self._params: set = set()   # معاملات transcribe المدعومة في إصدارك من faster-whisper
        self._norm_prompt = normalizer(cfg.initial_prompt)
        self._norm_halluc = {normalizer(h) for h in self._HALLUCINATIONS}

    # ----- اختيار الإعدادات حسب العتاد -----
    @staticmethod
    def _cuda_available() -> bool:
        try:
            return _lazy_import("ctranslate2").get_cuda_device_count() > 0
        except Exception:
            return False

    def _plan(self) -> List[Tuple[str, str, str]]:
        """قائمة محاولات التحميل بالترتيب: الأفضل أولاً ثم بدائل آمنة."""
        cfg = self.cfg
        device = cfg.whisper_device
        if device in ("auto", "cuda"):
            ok, why = _cuda_libs_ok()
            if not ok:
                if device == "cuda":
                    logger.warning("GPU requested but not usable: %s -> CPU", why)
                else:
                    logger.info("Whisper on CPU: %s", why)
                device = "cpu"
            elif device == "auto":
                device = "cuda"
        self.plan_reason = locals().get("why", "ok")
        size = cfg.whisper_size
        if size == "auto":
            size = "large-v3-turbo" if device == "cuda" else "small"
        comp = cfg.whisper_compute_type
        if comp == "auto":
            # v1.0: GPU default chosen from the 13 Dec measurement (see report); CPU int8
            comp = GPU_DEFAULT_COMPUTE if device == "cuda" else "int8"
        plans = [(size, device, comp)]
        if size == "large-v3-turbo":     # إصدارات faster-whisper القديمة لا تعرف الاسم المختصر
            plans.append(("deepdml/faster-whisper-large-v3-turbo-ct2", device, comp))
        if device == "cuda":             # مكتبات CUDA ناقصة (cuBLAS/cuDNN) => لا نفشل، نعود للمعالج
            plans.append(("small", "cpu", "int8"))
        return plans

    def _set_beams(self) -> None:
        cuda = self.device == "cuda"
        cfg = self.cfg
        self.beam = cfg.whisper_beam_size or (GPU_DEFAULT_BEAM if cuda else 1)
        self.retry_beam = (cfg.whisper_retry_beam_size
                           if cfg.whisper_retry_beam_size is not None else 5)

    def load(self) -> None:
        fw = _lazy_import("faster_whisper", "faster-whisper")
        last_exc: Optional[Exception] = None
        cuda_broken = False
        for size, device, comp in self._plan():
            if cuda_broken and device == "cuda":
                continue            # مكتبات CUDA ناقصة: لا نحمّل موديلات إضافية على الـ GPU
            try:
                logger.info("Loading Faster-Whisper '%s' (%s/%s)", size, device, comp)
                self.model = fw.WhisperModel(size, device=device, compute_type=comp,
                                             cpu_threads=self.cfg.whisper_cpu_threads)
                self.device, self.size, self.compute = device, size, comp
                self._params = set(inspect.signature(self.model.transcribe).parameters)
                self._set_beams()
                # فحص تشغيل حقيقي: أخطاء CUDA الناقصة تظهر هنا لا عند التحميل
                self.transcribe(np.zeros(TARGET_SR, dtype=np.float32))
                logger.info("Whisper ready: %s on %s | beam=%d retry_beam=%d",
                            size, device, self.beam, self.retry_beam)
                return
            except Exception as exc:
                last_exc = exc
                self.model = None
                if device == "cuda" and _is_cuda_oom(exc):
                    cuda_broken = True
                    logger.warning("GPU memory is full (out of memory) while loading Whisper '%s' — "
                                   "close other GPU models or use a smaller size; falling back to CPU now.", size)
                elif device == "cuda" and _is_cuda_lib_error(exc):
                    cuda_broken = True
                    logger.warning(
                        "مكتبات CUDA ناقصة (%s). للتسريع على GPU نفّذ:\n"
                        "    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12\n"
                        "الآن سيُستخدم المعالج (CPU) مؤقتاً.", exc)
                else:
                    logger.warning("فشل Whisper '%s' على %s: %s — تجربة بديل", size, device, exc)
        raise RuntimeError(f"تعذّر تحميل Whisper: {last_exc}")

    def warmup(self) -> None:
        self.transcribe(np.zeros(TARGET_SR, dtype=np.float32))

    def transcribe(self, audio: np.ndarray, beam_size: Optional[int] = None,
                   hotwords: Optional[str] = None) -> STTResult:
        if self.model is None:
            raise RuntimeError("نموذج Whisper غير محمّل.")
        cfg = self.cfg
        dur = len(audio) / TARGET_SR
        kwargs = dict(
            language=cfg.whisper_language,
            task="transcribe",
            beam_size=beam_size or self.beam,
            temperature=0.0,                    # حتمي وأسرع؛ المرور الثاني (beam أكبر) هو شبكة الأمان
            initial_prompt=cfg.initial_prompt or None,
            condition_on_previous_text=False,   # يمنع تسرب الجمل السابقة
            vad_filter=False,                   # VAD تم مسبقاً عبر Silero
            without_timestamps=True,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )
        # حماية من حلقة التكرار: سقف رموز متناسب مع مدة الصوت (الأوامر قصيرة)
        if "max_new_tokens" in self._params:
            kwargs["max_new_tokens"] = int(min(224, dur * cfg.max_tokens_per_sec + 12))
        if "repetition_penalty" in self._params:
            kwargs["repetition_penalty"] = cfg.repetition_penalty
        if "no_repeat_ngram_size" in self._params:
            kwargs["no_repeat_ngram_size"] = cfg.no_repeat_ngram_size
        hw = hotwords or cfg.hotwords
        if "hotwords" in self._params and hw:
            kwargs["hotwords"] = hw
        segments, _info = self.model.transcribe(audio, **kwargs)

        parts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue    # على الأغلب ضجيج
            parts.append(seg.text.strip())
            logprobs.append(seg.avg_logprob)
        text = " ".join(p for p in parts if p).strip()

        if _is_degenerate(text):
            logger.debug("حلقة تكرار مرفوضة: %.40s...", text)
            return STTResult("", 0.0, degenerate=True)
        norm = self.normalizer(text)
        if not norm or norm in self._norm_halluc or (self._norm_prompt and norm == self._norm_prompt):
            return STTResult("", 0.0)       # هلوسة أو تسرّب للـ initial_prompt
        conf = float(math.exp(np.mean(logprobs))) if logprobs else 0.0
        return STTResult(text, max(0.0, min(1.0, conf)))


# ==========================================================================
# 9) تحويل معدل العيّنة (Streaming) بدون قطع بين الكتل
# ==========================================================================
class StreamResampler:
    """
    تحويل إلى 16kHz لتيار مستمر: فلتر Low-pass (حالة محفوظة بين الكتل) ثم استيفاء
    خطي مع حفظ الموضع الكسري. أدق من np.interp لكل كتلة منفصلة (التي تُحدث aliasing
    وقفزات عند حدود الكتل وتُضعف دقة Whisper).
    """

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
        return model, utils[3]      # utils[3] = VADIterator


class VADSegmenter:
    """يستقبل إطارات 512 عينة ويعيد جملة كاملة (np.float32) عند انتهاء الكلام."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._torch = _lazy_import("torch")
        model, vad_iterator_cls = _load_silero()
        self._iterator = vad_iterator_cls(
            model,
            threshold=cfg.vad_threshold,
            sampling_rate=TARGET_SR,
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
                self._buffer = list(self._preroll)   # يتضمن الإطار الحالي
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
    الخيوط:
      [Capture callback]  -> raw_q  -> [VAD thread] -> utt_q -> [Worker thread]
                                                                (STT -> Fast-Path -> NLU)
    الاستماع لا يتوقف أبداً أثناء المعالجة: الجمل الجديدة تُخزَّن في utt_q.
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
        self.on_event = None          # دالة (kind, dict) لأحداث التشخيص: heard/too_quiet/no_text/ignored_speaking
        self.fixes = AsrFixes(self.normalizer, Path(self.cfg.model_dir) / "asr_fixes.json")
        self.stt = WhisperTranscriber(self.cfg, self.normalizer)
        self.intent = IntentClassifier(self.cfg, self.normalizer)
        self.intent.masker = self.entities.mask
        self.cues = CueIntentRules(self.normalizer)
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
        # تأكيد نعم/لا (يُلمَس من خيط المعالجة فقط)
        self._pending: Optional[Tuple[IntentResult, float]] = None
        # وضع "النظام يتكلم": استماع للطوارئ فقط
        self._speaking = threading.Event()
        self._speak_norm = ""
        # اضغط وتكلّم
        self._ptt_active = threading.Event()
        self._ptt_buf: List[np.ndarray] = []
        self._ptt_lock = threading.Lock()

    # ------------------------------------------------------------------
    # تحميل النماذج
    # ------------------------------------------------------------------
    def load_nlu(self, force_retrain: bool = False) -> None:
        """يحمّل الـ Encoder المجمّد + SVM فقط (بدون Whisper/VAD)."""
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
        self.segmenter = None if self.cfg.push_to_talk else VADSegmenter(self.cfg)

        # تسخين المصنّف لتفادي بطء أول استدعاء (Whisper سُخّن أثناء التحميل)
        try:
            self.intent.predict(self.normalizer("تسخين"))
        except Exception:
            logger.exception("Warm-up failed (غير حرج)")

        self._models_loaded = True
        logger.info("All models ready.")

    # ------------------------------------------------------------------
    # تحليل النص (يُستخدم داخلياً ويصلح للاختبار بدون مايك)
    # ------------------------------------------------------------------
    def analyze_text(self, text: str, stt_conf: float = 0.0) -> Optional[IntentResult]:
        t0 = time.perf_counter()
        norm = self.normalizer(text)
        if not norm:
            return None
        keyword = self.fast_path.match(norm)
        if keyword is None:
            norm = self.fixes(norm)             # تصحيح أخطاء Whisper المعروفة (بعد فحص الطوارئ على النص الخام)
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
        ents_all = self.entities.extract(norm)
        cue = self.cues.match(norm, has_object=bool(ents_all)) if self.cfg.use_cues else None
        intent, conf, source = pred.intent, pred.confidence, "svm"
        needs_conf, raw_intent = pred.needs_confirmation, pred.raw_intent
        mode = None
        if cue is not None:
            mode = cue.mode
            low_stt = 0.0 < stt_conf < self.cfg.cue_min_stt
            if cue.strength == "strong" and not low_stt:
                # إشارة صريحة في الجملة تتغلّب على الـ SVM (إلا الطوارئ فهي أعلاه)
                intent, conf, source, needs_conf, raw_intent = cue.intent, max(0.9, pred.confidence), "cue", False, cue.intent
            elif pred.intent == UNKNOWN:
                # إشارة ضعيفة أو STT ضعيف: لا ننفّذ، نقترح فقط
                intent, needs_conf, raw_intent, source = UNKNOWN, True, cue.intent, "cue"
                conf = max(pred.confidence, 0.5)
        target = intent if intent != UNKNOWN else (raw_intent if needs_conf else UNKNOWN)
        ents = dict(ents_all) if target in (
            "find_object", "check_distance", "check_color", "check_obstacles", "describe_scene") else {}
        if mode:
            ents["mode"] = mode
        result = IntentResult(
            text=text, normalized=norm, intent=intent, confidence=round(conf, 4),
            source=source, raw_intent=raw_intent, entities=ents,
            # إصلاح: النسخة القديمة لم تعتبر emergency_stop القادمة من SVM حالة طوارئ
            is_emergency=(intent == EMERGENCY),
            needs_confirmation=needs_conf, alternatives=pred.alternatives,
            margin=round(pred.margin, 4), max_similarity=round(pred.max_similarity, 4),
            stt_confidence=round(stt_conf, 3),
            nlu_ms=(time.perf_counter() - t0) * 1000,
        )
        self._attach_command(result)
        return result

    @staticmethod
    def _attach_command(r: IntentResult) -> None:
        """يربط النتيجة بالأمر الثابت: هذا ما يُرسل لنظام الإجابة/TTS بدل النص الخام."""
        spec = COMMANDS.get(r.intent) if r.intent != UNKNOWN else None
        if spec:
            r.command_id = r.intent
            r.canonical = build_canonical(r.intent, r.entities)
            r.answers = list(spec["answers"])
        if r.needs_confirmation and r.raw_intent in COMMANDS:
            r.suggested_canonical = build_canonical(r.raw_intent, r.entities)

    # ------------------------------------------------------------------
    # التقاط الصوت
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # خيط VAD
    # ------------------------------------------------------------------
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
                if self.segmenter is not None:
                    self.segmenter.reset()
            try:
                block = self._raw_q.get(timeout=0.1)
            except queue.Empty:
                continue

            resampler = self._resampler
            if resampler is not None:
                block = resampler.process(block)
            if self.cfg.push_to_talk:       # بدون VAD: التقطيع يدوي
                self._ptt_feed(block)
                continue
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

    # ------------------------------------------------------------------
    # خيط المعالجة (STT -> Fast-Path -> NLU) مع مرور Whisper ثانٍ عند الشك
    # ------------------------------------------------------------------
    @staticmethod
    def _score(r: IntentResult) -> Tuple[bool, bool, float]:
        # الأفضلية: طوارئ، ثم نية مفهومة، ثم أعلى ثقة
        return (r.is_emergency, r.intent != UNKNOWN, r.confidence)

    def _should_retry(self, r: IntentResult, stt: STTResult) -> bool:
        """مرور ثانٍ عند الشك فقط: نية غير مفهومة/تحتاج تأكيد/ثقة STT ضعيفة. الطوارئ لا تنتظر أبداً."""
        if r.is_emergency or not self.cfg.second_pass or self.cfg.whisper_retry_beam_size == 0:
            return False
        return (r.intent == UNKNOWN or r.needs_confirmation
                or stt.confidence < self.cfg.whisper_retry_below)

    def process_audio(self, audio: np.ndarray) -> Optional[IntentResult]:
        """
        تجهيز الصوت -> STT -> Fast-Path/NLU، ومع الشك مرور ثانٍ (beam أكبر + hotwords الأوامر)،
        ونختار الفرضية التي يفهمها الـ NLU أفضل. مشتركة بين الوقت الحقيقي و --eval-audio.
        """
        t0 = time.perf_counter()
        retried = False
        audio = prepare_audio(audio, self.cfg)
        stt = self.stt.transcribe(audio, self.stt.beam)
        # حلقة تكرار: جرّب beam أكبر بدل ضياع الأمر
        if not stt.text and stt.degenerate and self.cfg.whisper_retry_beam_size != 0:
            retried = True
            stt = self.stt.transcribe(audio, self.stt.retry_beam)
        if not stt.text:
            return None
        result = self.analyze_text(stt.text, stt.confidence)
        if result is not None and not retried and self._should_retry(result, stt):
            retried = True
            stt2 = self.stt.transcribe(audio, self.stt.retry_beam, hotwords=self.cfg.second_pass_hotwords)
            # فرضية hotwords قد تهلوس أوامر من الضجيج: لا تُقبل إن كانت ثقتها ضعيفة
            if stt2.text and stt2.confidence >= self.cfg.second_pass_min_stt:
                r2 = self.analyze_text(stt2.text, stt2.confidence)
                if r2 is not None and self._score(r2) > self._score(result):
                    logger.debug("المرور الثاني حسّن النتيجة: %r -> %r", stt.text, stt2.text)
                    result = r2
        if result is None:
            return None
        result.retried = retried
        result.audio_s = round(len(audio) / TARGET_SR, 2)
        result.stt_ms = round((time.perf_counter() - t0) * 1000 - result.nlu_ms, 1)
        result.nlu_ms = round(result.nlu_ms, 1)
        return result

    def _save_audio(self, audio: np.ndarray, r: IntentResult) -> None:
        """يحفظ صوت الجملة غير المؤكدة. صحّح اسمه (unlabeled__ -> النية__) ثم استعمل --eval-audio."""
        try:
            d = self.cfg.failed_audio_dir
            d.mkdir(parents=True, exist_ok=True)
            stem = f"unlabeled__{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
            write_wav_16k(d / f"{stem}.wav", audio)
            (d / f"{stem}.json").write_text(json.dumps(
                {"whisper_text": r.text, "intent": r.intent, "raw_intent": r.raw_intent,
                 "confidence": r.confidence, "stt_confidence": r.stt_confidence},
                ensure_ascii=False), encoding="utf-8")
            old = sorted(d.glob("unlabeled__*.wav"))[:-max(1, self.cfg.failed_audio_keep)]
            for f in old:                       # تنظيف الأقدم فقط (ملفاتك المصحّحة لا تُمَس)
                f.unlink(missing_ok=True)
                f.with_suffix(".json").unlink(missing_ok=True)
        except OSError:
            logger.debug("save_audio failed", exc_info=True)

    def _note(self, kind: str, **info) -> None:
        cb = self.on_event
        if cb is not None:
            try:
                cb(kind, info)
            except Exception:
                logger.debug("on_event failed", exc_info=True)

    def fatal_error(self) -> Optional[str]:
        return self._fatal_error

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
            # بوابة الطاقة: مقاطع شبه صامتة تُنتج هلوسة في Whisper
            rms = float(np.sqrt(np.mean(np.square(audio))))
            self._note("heard", dur=round(len(audio) / TARGET_SR, 2), rms=round(rms, 4))
            if rms < self.cfg.min_rms:
                self._note("too_quiet", rms=round(rms, 4), min_rms=self.cfg.min_rms)
                continue

            try:
                result = self.process_audio(audio)
            except Exception as exc:
                logger.exception("Processing error (الخيط مستمر)")
                self._note("error", error=f"{type(exc).__name__}: {exc}")
                continue
            if result is None:
                self._note("no_text")
                continue

            result.queue_wait_ms = round(wait_s * 1000, 1)
            # أثناء نطق الـ TTS: نقبل الطوارئ فقط (وبدون صدى الـ TTS نفسه)
            if self._speaking.is_set() and not self._is_live_emergency(result):
                self._note("ignored_speaking", text=result.text)
                continue
            result = self._apply_confirmation(result)
            result.total_ms = round(result.queue_wait_ms + result.stt_ms + result.nlu_ms, 1)
            self._emit(result)      # الطوارئ والنتائج أولاً؛ الحفظ بعدها كي لا يؤخّر شيئاً
            if (self.cfg.save_failed_audio and not result.is_emergency
                    and result.confirmation is None
                    and (result.intent == UNKNOWN or result.needs_confirmation)):
                self._save_audio(audio, result)

    def _apply_confirmation(self, r: IntentResult) -> IntentResult:
        """
        تدفق التأكيد: بعد "هل تقصد ...؟" يُفسَّر ردّ المستخدم التالي بقاموس مغلق:
          نعم  -> نتيجة مؤكَّدة بالنية المقترحة (confirmation="confirmed")
          لا   -> نتيجة confirmation="rejected" (اطلب منه إعادة الأمر)
          غير ذلك -> أمر جديد (يُلغى الانتظار)
        التطبيق مسؤول عن نطق السؤال (suggested_canonical) ثم استدعاء end_speaking().
        """
        now = time.monotonic()
        pend = self._pending
        if pend is not None and now > pend[1]:
            pend = self._pending = None
        if pend is not None:
            self._pending = None
            if r.is_emergency:
                return r
            yn = parse_yes_no(r.normalized)
            if yn is True:
                p = pend[0]
                c = dc_replace(
                    p, intent=p.raw_intent, source="confirmation", confirmation="confirmed",
                    needs_confirmation=False, suggested_canonical=None,
                    is_emergency=(p.raw_intent == EMERGENCY),
                    command_id=None, canonical=None, answers=[],
                    audio_s=r.audio_s, queue_wait_ms=r.queue_wait_ms,
                    stt_ms=r.stt_ms, nlu_ms=r.nlu_ms, timestamp=time.time())
                self._attach_command(c)
                return c
            if yn is False:
                return dc_replace(
                    r, intent=UNKNOWN, confidence=1.0, source="confirmation",
                    confirmation="rejected", needs_confirmation=False,
                    suggested_canonical=None, command_id=None, canonical=None,
                    answers=[], raw_intent=None, alternatives=[])
        if r.needs_confirmation and self.cfg.confirm_timeout_s > 0:
            self._pending = (r, now + self.cfg.confirm_timeout_s)
        return r

    def _is_live_emergency(self, r: IntentResult) -> bool:
        """أثناء نطق الـ TTS: طوارئ حقيقية فقط (Regex) وليست صدى لكلام النظام نفسه."""
        if not r.is_emergency or r.source != "fast_path":
            return False
        spoken = self._speak_norm
        if spoken and (r.normalized in spoken
                       or difflib.SequenceMatcher(None, r.normalized, spoken).ratio() > 0.8):
            return False
        return True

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
        # الطوارئ أولاً وبدون أي تأخير
        if result.is_emergency and self.on_emergency:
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

    # ------------------------------------------------------------------
    # واجهة التحكم
    # ------------------------------------------------------------------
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
        """أوقف الاستماع مؤقتاً (مثلاً أثناء نطق النظام بالـ TTS كي لا يسمع نفسه)."""
        self._paused.set()
        self._vad_reset.set()

    def resume(self) -> None:
        self._vad_reset.set()
        self._paused.clear()

    def begin_speaking(self, text: str = "", listen_for_emergency: bool = True) -> None:
        """
        استدعِها قبل نطق الـ TTS. الافتراضي: يبقى الاستماع شغّالاً لكن لا يُقبل إلا أمر
        طوارئ حقيقي (كي يقدر المستخدم يقول "قف" أثناء كلام النظام)، مع تجاهل صدى النص
        المنطوق. مع سماعات الرأس لا يوجد صدى أصلاً. الأوامر العادية تُتجاهل أثناء النطق.
        تجنّب كلمات الطوارئ (قف/خطر/انتبه) داخل ردود الـ TTS العادية.
        listen_for_emergency=False: يوقف الاستماع كلياً (pause) بدل ذلك.
        """
        self._speak_norm = self.normalizer(text)
        if listen_for_emergency:
            self._speaking.set()
        else:
            self.pause()

    def end_speaking(self) -> None:
        """استدعِها بعد انتهاء النطق (وقبل انتظار ردّ نعم/لا من المستخدم)."""
        self._speaking.clear()
        self._speak_norm = ""
        if self._paused.is_set():
            self.resume()

    # ----- اضغط وتكلّم (cfg.push_to_talk=True): اربطها بزر فعلي أو مفتاح -----
    def ptt_start(self) -> None:
        with self._ptt_lock:
            self._ptt_buf = []
            self._ptt_active.set()

    def ptt_stop(self) -> None:
        with self._ptt_lock:
            self._ptt_active.clear()
            chunks, self._ptt_buf = self._ptt_buf, []
        if chunks:
            audio = np.concatenate(chunks).astype(np.float32, copy=False)
            if len(audio) >= int(self.cfg.min_utterance_ms * TARGET_SR / 1000):
                self._enqueue_utterance(audio)

    def _ptt_feed(self, block: np.ndarray) -> None:
        if not self._ptt_active.is_set():
            return
        with self._ptt_lock:
            self._ptt_buf.append(block)
            too_long = (sum(len(b) for b in self._ptt_buf)
                        >= int(self.cfg.max_utterance_s * TARGET_SR))
        if too_long:                        # قص إجباري كي لا ينمو التسجيل بلا حد
            self.ptt_stop()

    def results(self) -> Iterator[IntentResult]:
        """مولّد يعيد النتائج أولاً بأول. ينتهي عند stop() أو خطأ مايك قاتل."""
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
# 12) تشغيل تجريبي (CLI)
# ==========================================================================
# --------------------------------------------------------------------------
# WAV + WER (بدون مكتبات إضافية)
# --------------------------------------------------------------------------
def write_wav_16k(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(pcm.tobytes())


def read_wav_16k(path: Path) -> np.ndarray:
    """يقرأ WAV (PCM 16-bit) ويحوّله إلى 16kHz Mono float32."""
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path.name}: يدعم PCM 16-bit فقط")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != TARGET_SR:
        x = StreamResampler(sr, TARGET_SR).process(x)
    return x


def word_error_rate(ref: str, hyp: str) -> float:
    """WER على مستوى الكلمات (مسافة Levenshtein) بين نصين مطبَّعين."""
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


# --------------------------------------------------------------------------
# اختبار ذاتي على النص (بدون مايك)
# --------------------------------------------------------------------------
# جمل الاختبار الأصلية: لا تُضاف للتدريب (held-out). يتحقق --selftest من عدم تسرّبها.
SELFTEST_PROMPTS: List[Tuple[str, str]] = [
    ("شو عم بيصير حولي بهالمكان؟", "describe_scene"),
    ("البلوزة اللي ماسكها شو لونها؟", "check_color"),
    ("اقرأ لي التاريخ اللي على العلبة", "read_text"),
    ("قديش بيفصلني عن الحيط اللي بوجهي؟", "check_distance"),
    ("انتبه في سيارة جاي!", EMERGENCY),
    ("لون القميص اللي اشتريته امبارح كان كحلي", UNKNOWN),
]
# مخرجات Whisper الفعلية لنفس الجمل من لوج التشغيل (أُضيفت لبيانات التدريب => اختبار انحدار فقط)
SELFTEST_REAL_STT: List[Tuple[str, str]] = [
    ("وبصير حولي في هذا المكان", "describe_scene"),
    ("لبلوس المسيكة شولون", "check_color"),
    ("اقرأ للتاريخ", "read_text"),
    ("كيف يفصلني عن الحياطة اللي بوجهة؟", "check_distance"),
    ("انتبه في سيار جائع", EMERGENCY),
    ("لون الجميس اللي اشتريتهم بارح كهلي", UNKNOWN),
]


def run_selftest(pipe: "BlindAssistantPipeline") -> Tuple[int, int]:
    """يعيد (عدد النجاحات، الإجمالي). الجمل غير المؤكدة لا تُحسب نجاحاً إلا إن كان المتوقع unknown."""
    train = {pipe.normalizer(t) for v in INTENT_TRAINING_DATA.values() for t in v}
    for v in load_extra_samples(pipe.cfg.extra_data_path).values():
        train |= {pipe.normalizer(t) for t in v}
    passed = total = 0
    for title, cases in (("جمل الاختبار الأصلية (held-out)", SELFTEST_PROMPTS),
                         ("مخرجات Whisper الفعلية من اللوج (انحدار)", SELFTEST_REAL_STT)):
        print(f"\n== {title} ==")
        for text, expected in cases:
            r = pipe.analyze_text(text)
            leak = pipe.normalizer(text) in train
            if expected == EMERGENCY:
                ok = r.is_emergency
            else:
                ok = r.intent == expected
            soft = (not ok and r.needs_confirmation and r.raw_intent == expected)
            mark = "✅" if ok else ("🤔" if soft else "❌")
            got = EMERGENCY if r.is_emergency else r.intent
            print(f"{mark} {text!r:48} متوقع={expected:15} حصل={got:15} "
                  f"p={r.confidence:.2f} [{r.source}]"
                  + (" | تأكيد: " + str(r.suggested_canonical) if soft else "")
                  + ("  ⚠ الجملة موجودة في التدريب!" if leak and cases is SELFTEST_PROMPTS else ""))
            passed += ok
            total += 1
    print(f"\nالنتيجة: {passed}/{total}  (🤔 = لم تُنفَّذ لكن سيُسأل المستخدم عنها)")
    return passed, total


# --------------------------------------------------------------------------
# تقييم على صوت حقيقي: يفصل خطأ STT عن خطأ NLU
# --------------------------------------------------------------------------
def run_diag(cfg: "PipelineConfig") -> None:
    """يفحص العتاد ويخبرك لماذا Whisper على CPU أو GPU وما سرعته الفعلية."""
    print("== تشخيص التعرّف على الكلام ==")
    try:
        ct = _lazy_import("ctranslate2")
        n = ct.get_cuda_device_count()
        print(f"CTranslate2 {ct.__version__}: عدد كروت CUDA = {n}")
        if n:
            print("  أنواع الحساب المدعومة:", sorted(ct.get_supported_compute_types("cuda")))
    except Exception as exc:
        print("CTranslate2:", exc)
    try:
        torch = _lazy_import("torch")
        print(f"torch {torch.__version__}: cuda متاح = {torch.cuda.is_available()}"
              + ("" if torch.cuda.is_available() else "  <- نسخة CPU فقط (التضمين يعمل على CPU؛ لا يؤثر على Whisper)"))
    except Exception as exc:
        print("torch:", exc)
    if os.name == "nt":
        dlls = list(Path(sys.prefix, "Lib", "site-packages", "nvidia").glob("*/bin/*.dll"))
        print(f"DLLs من حزم nvidia: {len(dlls)} ملف" + ("" if dlls else "  <- نفّذ: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"))
    t = WhisperTranscriber(cfg, ArabicTextNormalizer())
    t0 = time.perf_counter()
    t.load()
    print(f"\\nالنموذج المحمّل: {getattr(t, 'size', '?')} على {t.device} | beam={t.beam} | تحميل {time.perf_counter() - t0:.1f}s")
    sec = 3.0
    x = (np.random.default_rng(0).standard_normal(int(sec * TARGET_SR)) * 0.01).astype(np.float32)
    t1 = time.perf_counter()
    t.transcribe(x, t.beam)
    dt = time.perf_counter() - t1
    print(f"تفريغ {sec:.0f}s صوت: {dt * 1000:.0f}ms  (RTF={dt / sec:.2f})")
    if t.device == "cpu":
        print("\\n⚠️ Whisper على CPU: الدقة أقل بكثير من GPU. لتحسين الدقة:\\n"
              "   1) pip install nvidia-cublas-cu12 nvidia-cudnn-cu12  ثم أعد التشغيل (إن كان عندك كرت NVIDIA)\\n"
              "   2) أو جرّب نموذجاً أدق على CPU:  --model-size medium  (أبطأ 3-4 مرات)")
    else:
        print("\\n✅ Whisper على GPU.")


def run_mic_test(cfg: "PipelineConfig", seconds: float = 5.0) -> None:
    """اختبار المايك: يعرض الأجهزة ومستوى الصوت لحظياً، ثم يفرّغ ما قلته. يكشف: المايك الخاطئ/الصامت/المستوى المنخفض."""
    sd = _lazy_import("sounddevice")
    print("== أجهزة الإدخال ==")
    default_in = sd.default.device[0]
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "  <== الافتراضي" if i == default_in else ""
            print(f"  [{i}] {d['name']}  ({int(d['default_samplerate'])}Hz){mark}")
    dev = cfg.input_device if cfg.input_device is not None else default_in
    info = sd.query_devices(dev)
    print(f"\nسيُستخدم: [{dev}] {info['name']}")
    sr = int(info["default_samplerate"])
    print(f"\nتحدّث الآن لمدة {seconds:.0f} ثوانٍ (قل مثلاً: شو قدامي) ...")
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=dev)
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.5)
        i1 = int(min(len(rec) - 1, (time.time() - t0) * sr))
        seg = rec[max(0, i1 - sr // 2):i1, 0]
        lvl = float(np.sqrt(np.mean(np.square(seg)))) if seg.size else 0.0
        print(f"  {'█' * min(40, int(lvl * 400)):<40} {lvl:.4f}")
    sd.wait()
    x = rec[:, 0]
    if sr != TARGET_SR:
        x = StreamResampler(sr).process(x)
    rms, peak = float(np.sqrt(np.mean(np.square(x)))), float(np.max(np.abs(x)))
    print(f"\nمتوسط المستوى RMS={rms:.4f}  القمة={peak:.3f}   (الحد الأدنى المقبول min_rms={cfg.min_rms})")
    if peak < 0.02:
        print("⚠️ المايك شبه صامت: اختر جهازاً آخر (--device رقم) أو ارفع مستوى الإدخال في إعدادات ويندوز / تأكد أن المايك غير مكتوم.")
    elif rms < cfg.min_rms:
        print("⚠️ المستوى منخفض ويُتجاهل كصمت: ارفع مستوى المايك في ويندوز أو اقترب منه، أو خفّض --min-rms.")
    else:
        print("✅ مستوى الصوت جيد.")
    pipe = BlindAssistantPipeline(cfg)
    pipe.load_nlu()
    pipe.load_stt()
    r = pipe.process_audio(x.astype(np.float32))
    if r is None:
        print("Whisper لم يلتقط كلاماً. جرّب الاقتراب من المايك أو التحدث بصوت أعلى.")
    else:
        _print_result(r)


def evaluate_audio_dir(pipe: "BlindAssistantPipeline", folder: Path) -> None:
    """
    ملفات المجلد: <النية>__أي_اسم.wav  (مثال describe_scene__01.wav)
    اختيارياً بجانب كل ملف <نفس_الاسم>.txt فيه النص الصحيح لحساب WER.
    """
    folder = Path(folder)
    files = sorted(folder.glob("*.wav"))
    if not files:
        print(f"لا توجد ملفات wav في {folder}")
        return
    per_intent: Dict[str, List[bool]] = {}
    wers: List[float] = []
    lats: List[float] = []
    fails: List[str] = []
    for f in files:
        expected = f.stem.split("__")[0]
        if expected not in INTENT_TRAINING_DATA:
            print(f"تخطي {f.name}: اسم الملف يجب أن يبدأ بالنية ثم __ (مثال describe_scene__01.wav)")
            continue
        r = pipe.process_audio(read_wav_16k(f))
        if r is None:
            got, text, ok = "(بدون نص)", "", expected == UNKNOWN
        else:
            got = EMERGENCY if r.is_emergency else r.intent
            text, ok = r.text, got == expected
            lats.append(r.stt_ms + r.nlu_ms)
        txt = f.with_suffix(".txt")
        if txt.exists():
            wers.append(word_error_rate(pipe.normalizer(txt.read_text(encoding="utf-8")),
                                        pipe.normalizer(text)))
        per_intent.setdefault(expected, []).append(ok)
        if not ok:
            fails.append(f"  {f.name}: متوقع={expected} حصل={got} | Whisper: {text!r}")

    allv = [v for vs in per_intent.values() for v in vs]
    print("\n" + "=" * 66)
    print(f" دقة النية على الصوت الحقيقي: {sum(allv)}/{len(allv)} = {np.mean(allv):.1%}")
    for k, vs in sorted(per_intent.items()):
        print(f"   {k:16} {sum(vs)}/{len(vs)}")
    if wers:
        print(f" WER (كلمات، بعد التطبيع): متوسط {np.mean(wers):.1%} على {len(wers)} ملف")
    if lats:
        print(f" الكمون STT+NLU: متوسط {np.mean(lats):.0f}ms | p95 {np.percentile(lats, 95):.0f}ms")
    print(f" Whisper: device={pipe.stt.device} beam={pipe.stt.beam} retry={pipe.stt.retry_beam}")
    print("=" * 66)
    if fails:
        print("الفاشلة:")
        print("\n".join(fails))


def record_samples(cfg: PipelineConfig, intent: str, phrase: str, n: int,
                   out_dir: Optional[Path] = None, seconds: float = 3.0) -> None:
    """يسجّل n مقطع لجملة ما ويحفظها بصيغة جاهزة لـ --eval-audio (wav + txt بالنص الصحيح)."""
    if intent not in INTENT_TRAINING_DATA:
        raise ValueError(f"نية غير معروفة: {intent}. المتاح: {list(INTENT_TRAINING_DATA)}")
    sd = _lazy_import("sounddevice")
    out = Path(out_dir or cfg.audio_eval_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = hashlib.md5(phrase.encode("utf-8")).hexdigest()[:6]
    for _ in range(n):
        k = len(list(out.glob(f"{intent}__{slug}_*.wav"))) + 1
        input(f"[{k}] اضغط Enter ثم قل خلال {seconds:.0f} ثوانٍ: «{phrase}» ")
        rec = sd.rec(int(seconds * TARGET_SR), samplerate=TARGET_SR, channels=1,
                     dtype="float32", device=cfg.input_device)
        sd.wait()
        base = out / f"{intent}__{slug}_{k:02d}"
        write_wav_16k(base.with_suffix(".wav"), rec[:, 0])
        base.with_suffix(".txt").write_text(phrase, encoding="utf-8")
        print(f"   حُفظ: {base.name}.wav")


# --------------------------------------------------------------------------
# الطباعة و CLI
# --------------------------------------------------------------------------
def _print_result(r: IntentResult) -> None:
    tag = "🛑 EMERGENCY" if r.is_emergency else (
        "🤔 confirm?" if r.needs_confirmation else ("❓ unknown" if r.intent == UNKNOWN else "✅"))
    ents = f" {r.entities}" if r.entities else ""
    raw = f" | raw={r.raw_intent}" if r.intent == UNKNOWN and r.raw_intent and not r.needs_confirmation else ""
    print(f"\n{tag} | \"{r.text}\" -> {r.intent} ({r.confidence:.2f}) [{r.source}]{ents}\n"
          f"   audio={r.audio_s}s wait={r.queue_wait_ms}ms stt={r.stt_ms}ms"
          f"(conf={r.stt_confidence:.2f}{',2-pass' if r.retried else ''}) nlu={r.nlu_ms}ms "
          f"total={r.total_ms}ms margin={r.margin:.2f} sim={r.max_similarity:.2f}{raw}")
    if r.canonical:
        print(f"   ⇒ command={r.command_id} | \"{r.canonical}\"")
    elif r.needs_confirmation and r.suggested_canonical:
        print(f"   ⇒ هل تقصد: \"{r.suggested_canonical}\"؟ (قل: نعم / لا)")
    if r.confirmation:
        print(f"   ⇒ التأكيد: {r.confirmation}")


def _print_metrics(m: Dict[str, object]) -> None:
    if "report" not in m:
        print("لا توجد مقاييس (تم التدريب بدون تقييم).")
        return
    print("\n" + "=" * 70)
    print(f" CV ({m['cv_folds']}-fold, grouped) | best SVM: {m['best_params']}")
    print(f" raw accuracy={m['accuracy_raw']:.3f}  raw macro-F1={m['macro_f1_raw']:.3f}")
    print(f" threshold={m['threshold']:.2f}  margin={m['margin']:.2f}  sim_floor={m['sim_floor']:.3f}")
    print(f" precision(accepted)={m['precision_accepted']:.3f}  coverage={m['coverage']:.3f}")
    print(f" false-accept(unknown->command)={m['false_accept_unknown']:.3f}   <- أهم رقم للنتائج الغلط")
    print("=" * 70)
    print(m["report"])
    labels = m["confusion_labels"]
    print("Confusion matrix (الصفوف = الحقيقي، الأعمدة = المتوقع):")
    print("   " + " ".join(f"{l[:8]:>8}" for l in labels))
    for l, row in zip(labels, m["confusion"]):
        print(f"{l[:8]:>8} " + " ".join(f"{v:>8}" for v in row))
    if m.get("errors"):
        print("\nأخطاء الـ CV (النص، الحقيقي، المتوقع، الثقة) — راجعها وأضف عينات مشابهة:")
        for t, y, p, c in m["errors"]:
            print(f"  '{t}'  true={y}  pred={p}  p={c}")


def _on_emergency_demo(r: IntentResult) -> None:
    # استبدلها بإيقاف الحركة/تنبيه صوتي فوري عند فريقك
    print(f"\n!!! EMERGENCY TRIGGERED by '{r.matched_keyword or r.intent}' !!!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind assistant STT & intent pipeline")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", type=int, default=None, help="رقم جهاز الإدخال (المايك)")
    ap.add_argument("--min-rms", type=float, default=None, help="أدنى مستوى صوت مقبول (الافتراضي 0.004)")
    ap.add_argument("--model-size", default=None,
                    help="auto/tiny/base/small/medium/large-v3/large-v3-turbo")
    ap.add_argument("--whisper-device", default=None, choices=["auto", "cuda", "cpu"])
    ap.add_argument("--hotwords", default=None, help="كلمات تحفيز لـ Whisper (قِس تأثيرها أولاً)")
    ap.add_argument("--embed-model", default=None, help="اسم نموذج التضمين المجمّد")
    ap.add_argument("--threshold", type=float, default=None, help="تجاوز يدوي للعتبة المعايرة")
    ap.add_argument("--train", action="store_true", help="درّب SVM مع تقرير CV واحفظه ثم اخرج")
    ap.add_argument("--eval", action="store_true", help="تقرير CV فقط بدون حفظ")
    ap.add_argument("--add", type=str, default=None, help="أضف جملة للتدريب (مع --label)")
    ap.add_argument("--label", type=str, default=None, help="النية الصحيحة للجملة في --add")
    ap.add_argument("--text", type=str, default=None, help="اختبار NLU على نص بدون مايك")
    ap.add_argument("--selftest", action="store_true", help="جمل الاختبار + مخرجات Whisper من اللوج")
    ap.add_argument("--mic-test", action="store_true", help="اختبر المايك: الجهاز، مستوى الصوت، وماذا فهم Whisper")
    ap.add_argument("--diag", action="store_true", help="فحص GPU/CPU وسرعة Whisper وسبب أي بطء أو ضعف دقة")
    ap.add_argument("--eval-audio", type=str, default=None, metavar="DIR",
                    help="قيّم STT+NLU على ملفات wav (اسم الملف: النية__اسم.wav)")
    ap.add_argument("--record", type=str, default=None, metavar="INTENT",
                    help="سجّل عينات صوتية لنية (مع --phrase و --n)")
    ap.add_argument("--phrase", type=str, default=None, help="الجملة التي ستنطقها في --record")
    ap.add_argument("--n", type=int, default=3, help="عدد التسجيلات في --record")
    ap.add_argument("--ptt", action="store_true",
                    help="وضع اضغط-وتكلّم: Enter للبدء وEnter للإنهاء (بدون VAD)")
    ap.add_argument("--offline", action="store_true",
                    help="يمنع أي اتصال بـ HuggingFace (استعمله بعد تنزيل النماذج مرة واحدة)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    if not args.debug:      # يخفي ضجيج المكتبات (Processing audio / طلبات HuggingFace)
        for noisy in ("faster_whisper", "httpx", "httpx2", "httpcore",
                      "huggingface_hub", "sentence_transformers"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.offline:        # بعد أول تحميل: لا اتصال بالإنترنت إطلاقاً (أسرع إقلاعاً)
        os.environ["HF_HUB_OFFLINE"] = "1"

    if args.list_devices:
        print(_lazy_import("sounddevice").query_devices())
        return

    cfg = PipelineConfig(input_device=args.device)
    if args.min_rms is not None:
        cfg.min_rms = args.min_rms
    if args.model_size:
        cfg.whisper_size = args.model_size
    if args.whisper_device:
        cfg.whisper_device = args.whisper_device
    if args.hotwords is not None:
        cfg.hotwords = args.hotwords
    if args.embed_model:
        cfg.embed_model = args.embed_model
    if args.ptt:
        cfg.push_to_talk = True
    if args.threshold is not None:
        cfg.confidence_threshold = args.threshold

    if args.add:
        if not args.label:
            ap.error("--add يتطلب --label")
        add_extra_sample(cfg, args.add, args.label)
        print(f"تمت الإضافة: '{args.add}' -> {args.label}. شغّل --train لإعادة التدريب.")
        return

    if args.diag:
        run_diag(cfg)
        return
    if args.mic_test:
        run_mic_test(cfg)
        return

    if args.record:
        if not args.phrase:
            ap.error("--record يتطلب --phrase")
        record_samples(cfg, args.record, args.phrase, args.n)
        return

    if args.train or args.eval:
        norm = ArabicTextNormalizer()
        clf = IntentClassifier(cfg, norm)
        clf.masker = EntityExtractor(norm).mask      # same as the pipeline, else the saved model never matches
        _print_metrics(clf.train())
        if args.train:
            clf.save()
        return

    if args.text or args.selftest or args.eval_audio:
        # بدون مايك/VAD: NLU فقط، ومعه Whisper فقط عند تقييم الصوت
        pipe = BlindAssistantPipeline(cfg)
        pipe.load_nlu()
        if args.text:
            res = pipe.analyze_text(args.text)
            print(res.to_dict() if res else "نص فارغ")
        if args.selftest:
            run_selftest(pipe)
        if args.eval_audio:
            pipe.load_stt()
            evaluate_audio_dir(pipe, Path(args.eval_audio))
        return

    pipe = BlindAssistantPipeline(cfg, on_result=_print_result,
                                  on_emergency=_on_emergency_demo)
    try:
        pipe.start()
        if cfg.push_to_talk:
            print("\n🎙️  وضع اضغط-وتكلّم (Ctrl+C للخروج)\n")
            while True:
                input("⏺  اضغط Enter ثم تكلّم... ")
                pipe.ptt_start()
                input("⏹  أتكلّم الآن — اضغط Enter عند الانتهاء ")
                pipe.ptt_stop()
        else:
            print("\n🎙️  جاهز. تحدّث (Ctrl+C للخروج)...\n")
            for _ in pipe.results():     # النتائج تُطبع عبر الـ callbacks
                pass
    except KeyboardInterrupt:
        print("\nإيقاف...")
    except RuntimeError as exc:
        logger.error("%s", exc)
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
