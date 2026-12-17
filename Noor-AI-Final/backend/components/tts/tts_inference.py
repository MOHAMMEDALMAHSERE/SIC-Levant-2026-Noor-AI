"""
tts_inference.py — غلاف بسيط لتشغيل موديل XTTS العربي (العواطف عبر مقاطع مرجعية).

الاستخدام من الكود:
    from tts_inference import ArabicEmotionalTTS
    tts = ArabicEmotionalTTS("model", "refs")            # مرة واحدة عند تشغيل الخدمة
    wav, sr = tts.synthesize("انتبه، في درج قدامك.", "warning")     # صوت كامل (numpy float32، 24kHz)
    for chunk in tts.stream("دير بالك.", "warning"):                 # بث لحظي: أرسلي كل chunk للسماعة/السوكت
        ...

نغمات التنبيه — بتظهر **فقط إذا الجملة نفسها تحمل تحذير أو غضب** (كلمات مثل: انتبه، دير بالك، وقف، خطر، غاضب...):
    notice = نغمة وحدة هادئة (عائق ثابت)   |   urgent = ثلاث نغمات سريعة وصاعدة (خطر مباشر/متحرك)
    tts.synthesize("انتبه، في درج قدامك.", "calm")          # الجملة فيها "انتبه" => نغمة notice (حتى لو العاطفة calm)
    tts.synthesize("المكان هادي ومريح.", "warning")         # ما في تحذير بالجملة => بدون نغمة
    tts.synthesize("وقف! سيارة جاي.", "auto")               # "auto": العاطفة والنغمة بيتحددوا من نص الجملة
    tts.synthesize("في سلم نازل.", "warning", alert=True)   # فرض النغمة يدوياً (مثلاً من كاشف المشهد)، و alert=False لإلغائها
    tts.synthesize("...", "warning", level="urgent")        # فرض مستوى النغمة
    tts.analyze("وقف! سيارة جاي.")                          # بيرجّع {"emotion","alert","level"} لتشوفي شو قرّر قبل التوليد
    tts.alert("urgent")                                     # النغمة لحالها (numpy) لتشغيلها فوراً قبل ما الصوت يجهز
    ArabicEmotionalTTS(..., alert_trigger="text"|"emotion"|"either")   # مين بيحرّك النغمة: نص الجملة (الافتراضي) | العاطفة المطلوبة | الاثنين

من سطر الأوامر:
    python tts_inference.py --model_dir model --refs_dir refs --text "مرحبا" --emotion calm --out out.wav

المتطلبات: pip install coqui-tts soundfile  (ويفضّل GPU؛ على CPU بطيء جداً)
تنبيه ترخيص: XTTS v2 بترخيص CPML (غير تجاري). اقرئي README.md قبل أي استخدام خارج التجربة.
"""
import os, re, glob, argparse
import numpy as np
import torch

SAMPLE_RATE = 24000
DEFAULT_GEN = dict(temperature=0.6, top_k=30, top_p=0.8)   # أعلى temperature = تعبير أكثر وثبات أقل


# ---------------- نغمات التنبيه ----------------
def _beep(freq, dur, vol, sr=SAMPLE_RATE):
    t = np.arange(int(sr * dur)) / sr
    w = np.sin(2 * np.pi * freq * t) * vol
    n = int(0.008 * sr)                       # fade 8ms لإزالة الطقطقة
    w[:n] *= np.linspace(0, 1, n); w[-n:] *= np.linspace(1, 0, n)
    return w.astype(np.float32)

def _silence(dur, sr=SAMPLE_RATE):
    return np.zeros(int(sr * dur), dtype=np.float32)

# الترددات والعلو تقديرية: جرّبيها بالسماعة/بالشارع وعدّليها لحد ما يكون الفرق واضح بدون إزعاج
ALERTS = {
    "notice": np.concatenate([_beep(660, 0.15, 0.30), _silence(0.15)]),
    "urgent": np.concatenate([_beep(1000, 0.08, 0.5), _silence(0.05),
                              _beep(1200, 0.08, 0.5), _silence(0.05),
                              _beep(1400, 0.08, 0.5), _silence(0.15)]),
}

def get_alert(level):
    if level not in ALERTS:
        raise ValueError(f"مستوى غير معروف: {level}. المتاح: {sorted(ALERTS)}")
    return ALERTS[level].copy()

# اختيار المستوى بالكلمات المفتاحية = حل بسيط/احتياطي فقط. بالتطبيق الفعلي مرّري level صراحةً من كاشف المشهد.
_AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")

def _norm(s):
    s = _AR_DIAC.sub("", s)
    return re.sub("[إأآٱ]", "ا", s).replace("ة", "ه").replace("ى", "ي")

def _tokens(text):
    return re.findall(r"[\u0621-\u064A]+", _norm(text))

URGENT_WORDS = {_norm(w) for w in ["وقف", "قف", "سيارة", "دراجة", "شاحنة", "موتور", "جاي", "جاية", "خطر", "حاسب"]}
STATIC_WORDS = {_norm(w) for w in ["واقفة", "واقف", "مركونة", "متوقفة", "متوقف", "ثابتة", "ثابت"]}   # "سيارة واقفة" = عائق ثابت، مو خطر مباشر

def _variants(t):
    c = {t}
    if len(t) > 3 and t[0] in "وف":          # "وانتبه" => "انتبه"
        c.add(t[1:])
    for x in list(c):
        if x.startswith("ال") and len(x) > 4:  # "السيارة" => "سيارة"
            c.add(x[2:])
    return c

def _hit(tokens, words):
    return any(_variants(t) & words for t in tokens)

def pick_level(text, default="notice"):
    toks = _tokens(text)
    if _hit(toks, STATIC_WORDS): return "notice"
    if _hit(toks, URGENT_WORDS): return "urgent"
    return default


# ---------------- كشف المشاعر من نص الجملة (قوائم كلمات بسيطة = تقريبية) ----------------
def _words(*ws):
    return {_norm(w) for w in ws}

WARNING_WORDS = _words("انتبه", "انتبهي", "احذر", "احذري", "حاذر", "حاسب", "حاسبي", "وقف", "قف", "توقف",
                       "خطر", "خطير", "خطيرة", "تحذير", "حذار", "ابتعد", "ابعد", "ممنوع")
ANGER_WORDS   = _words("غضب", "غاضب", "غاضبة", "عصبي", "عصبية", "منزعج", "منزعجة")
WARNING_PHRASES = [_norm(p) for p in ("دير بالك", "خد بالك", "خذ بالك", "ما تتحرك", "لا تتحرك", "مهلك شوي")]
SAD_WORDS     = _words("للأسف", "حرام", "حزين", "حزينة", "حزن", "مؤسف", "أسف", "يعوض", "وجع")
CHEER_WORDS   = _words("مبروك", "فرح", "مبسوط", "مبسوطة", "بيجنن", "رايق", "أبشر", "أهلا", "هلا", "حلو", "حلوة", "جميل", "جميلة")

def _count(tokens, words):
    return sum(1 for t in tokens if _variants(t) & words)

def has_warning(text):
    """True إذا الجملة تحمل تحذيراً أو غضباً (قائمة كلمات/عبارات)."""
    toks = _tokens(text)
    joined = " " + " ".join(toks) + " "
    return bool(_count(toks, WARNING_WORDS | ANGER_WORDS)) or any(f" {p} " in joined for p in WARNING_PHRASES)

def detect_emotion(text, default="calm"):
    """warning | sad | cheerful | default. التحذير/الغضب له الأولوية دائماً (احتياط للسلامة)."""
    if has_warning(text):
        return "warning"
    toks = _tokens(text)
    sad, cheer = _count(toks, SAD_WORDS), _count(toks, CHEER_WORDS)
    if "يا سلام" in " ".join(toks) and not cheer: cheer = 1
    if sad > cheer: return "sad"
    if cheer > sad: return "cheerful"
    return default


class ArabicEmotionalTTS:
    def __init__(self, model_dir, refs_dir, device=None, gen=None, alerts=True, default_level="notice", alert_trigger="text"):
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            print("تحذير: لا يوجد GPU. التوليد على CPU بطيء جداً ولا يصلح للبث اللحظي.")
        self.gen = {**DEFAULT_GEN, **(gen or {})}
        self.alerts = alerts                 # False = بدون نغمات نهائياً
        self.default_level = default_level   # المستوى لما ما في كلمة مفتاحية
        if alert_trigger not in ("text", "emotion", "either"):
            raise ValueError("alert_trigger لازم يكون: text أو emotion أو either")
        self.alert_trigger = alert_trigger   # text = نص الجملة | emotion = العاطفة المطلوبة | either = الاثنين

        for f in ("model.pth", "config.json", "vocab.json"):
            if not os.path.exists(os.path.join(model_dir, f)):
                raise FileNotFoundError(f"ملف ناقص: {os.path.join(model_dir, f)}")

        cfg = XttsConfig()
        cfg.load_json(os.path.join(model_dir, "config.json"))
        model = Xtts(cfg)
        model.load_checkpoint(cfg, checkpoint_path=os.path.join(model_dir, "model.pth"),
                              vocab_path=os.path.join(model_dir, "vocab.json"), use_deepspeed=False)
        model.to(self.device)
        model.eval()
        self.model, self.cfg = model, cfg
        self.latents = self._load_latents(refs_dir)
        if not self.latents:
            raise RuntimeError(f"ما لقيت latents.pt ولا ref_*.wav داخل {refs_dir}")

    @property
    def emotions(self):
        return sorted(self.latents)

    def _load_latents(self, refs_dir):
        out = {}
        for emo_wav in sorted(glob.glob(os.path.join(refs_dir, "ref_*.wav"))):
            emo = os.path.basename(emo_wav)[len("ref_"):-len(".wav")]
            c, s = self.model.get_conditioning_latents(
                audio_path=[emo_wav], gpt_cond_len=self.cfg.gpt_cond_len,
                max_ref_length=self.cfg.max_ref_len, sound_norm_refs=self.cfg.sound_norm_refs)
            out[emo] = (c, s)
        if not out:   # بديل: latents جاهزة محفوظة
            p = os.path.join(refs_dir, "latents.pt")
            if os.path.exists(p):
                saved = torch.load(p, map_location=self.device)
                out = {e: (c.to(self.device), s.to(self.device)) for e, (c, s) in saved.items()}
        return out

    def _get(self, emotion):
        if emotion not in self.latents:
            raise KeyError(f"عاطفة غير معروفة: {emotion}. المتاح: {self.emotions}")
        return self.latents[emotion]

    @staticmethod
    def _post(wav):
        wav = np.asarray(wav, dtype=np.float32).copy()
        n = min(int(0.01 * SAMPLE_RATE), len(wav) // 2)
        if n > 0:   # fade قصير لإزالة طقطقة البداية والنهاية
            wav[:n] *= np.linspace(0, 1, n); wav[-n:] *= np.linspace(1, 0, n)
        return wav * min(1.0, 0.9 / (float(np.max(np.abs(wav))) + 1e-9))

    def alert(self, level):
        """النغمة لحالها (numpy float32، 24kHz)."""
        return get_alert(level)

    def _resolve_emotion(self, text, emotion):
        if emotion != "auto":
            return emotion
        e = detect_emotion(text)
        if e in self.latents:
            return e
        return "calm" if "calm" in self.latents else self.emotions[0]   # لو ما في مرجع للعاطفة المكتشفة

    def _use_alert(self, emotion, alert, text):
        if alert is not None:
            return bool(alert)
        if not self.alerts:
            return False
        by_text, by_emotion = has_warning(text), (emotion == "warning")
        return {"text": by_text, "emotion": by_emotion, "either": by_text or by_emotion}[self.alert_trigger]

    def analyze(self, text, emotion="auto", level=None, alert=None):
        """شو رح يقرر الغلاف لهالجملة (بدون توليد صوت)."""
        e = self._resolve_emotion(text, emotion)
        use = self._use_alert(e, alert, text)
        return {"emotion": e, "alert": use, "level": self._level(text, level) if use else None}

    def _level(self, text, level):
        if level is not None:
            if level not in ALERTS: raise ValueError(f"مستوى غير معروف: {level}")
            return level
        return pick_level(text, self.default_level)

    @torch.inference_mode()
    def synthesize(self, text, emotion="calm", level=None, alert=None, **gen):
        """ترجّع (wav, sr). إذا الجملة تحمل تحذير/غضب بتنضاف نغمة التنبيه قبل الكلام (alert=False لإلغائها، emotion="auto" لاكتشاف العاطفة من النص)."""
        emotion = self._resolve_emotion(text, emotion)
        c, s = self._get(emotion)
        out = self.model.inference(text, "ar", c, s, enable_text_splitting=True, **{**self.gen, **gen})
        wav = self._post(out["wav"])
        if self._use_alert(emotion, alert, text):
            wav = np.concatenate([get_alert(self._level(text, level)), wav])
        return wav, SAMPLE_RATE

    @torch.inference_mode()
    def stream(self, text, emotion="calm", chunk_size=20, level=None, alert=None, **gen):
        """مولّد (generator) يرجّع قطع صوت numpy float32 بتردد 24kHz. النغمة بتطلع فوراً قبل ما الموديل يجهز."""
        emotion = self._resolve_emotion(text, emotion)
        c, s = self._get(emotion)
        if self._use_alert(emotion, alert, text):
            yield get_alert(self._level(text, level))
        for ch in self.model.inference_stream(text, "ar", c, s, stream_chunk_size=chunk_size,
                                              enable_text_splitting=True, **{**self.gen, **gen}):
            yield ch.detach().cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="model")
    ap.add_argument("--refs_dir", default="refs")
    ap.add_argument("--text", required=True)
    ap.add_argument("--emotion", default="calm", help="calm|warning|cheerful|sad|auto")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--level", choices=["notice", "urgent"], default=None, help="مستوى النغمة (للـ warning)")
    ap.add_argument("--no-alert", action="store_true", help="بدون نغمة تنبيه")
    ap.add_argument("--alert-trigger", choices=["text", "emotion", "either"], default="text")
    a = ap.parse_args()
    tts = ArabicEmotionalTTS(a.model_dir, a.refs_dir, gen=({"temperature": a.temperature} if a.temperature else None),
                             alert_trigger=a.alert_trigger)
    wav, sr = tts.synthesize(a.text, a.emotion, level=a.level, alert=False if a.no_alert else None)
    sf.write(a.out, wav, sr)
    print(f"تم: {a.out} | {len(wav)/sr:.1f} ث | العواطف المتاحة: {tts.emotions}")
