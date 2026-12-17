from .errors import ApiProblem
from .schemas import Answer, Intent, Stage, StageError, Transcript, Vision, Warning


def warnings_for(module, result):
    codes = {"no_speech": ("NO_SPEECH", "لم يُلتقط كلام."),
             "no_detections": ("NO_OBJECTS_DETECTED", "لم تُرصد عناصر مدعومة في الصورة."),
             "needs_clarification": ("AMBIGUOUS_COMMAND", "يرجى توضيح الطلب."),
             "unsupported": ("UNSUPPORTED_COMMAND", "الطلب خارج النطاق المدعوم.")}
    if module == "sign_lookup" and result.missing_units:
        return [Warning(code="UNSUPPORTED_SIGN", message="بعض الوحدات لا يتوفر لها مقطع.", stage=module)]
    if result.status in codes:
        code, message = codes[result.status]
        return [Warning(code=code, message=message, stage=module)]
    return []


def ask(calls, text, audio, image):
    stt, nlp, vision = [Stage(stage=s) for s in ("stt", "intent", "vision")]
    transcript = None
    recognized = None
    evidence = None
    warnings = []

    def answer(status, message):
        return Answer(status=status, transcript=transcript, input_text=text, intent=recognized,
                      parameters={}, response_text=message, vision=evidence, stages=[stt, nlp, vision]), warnings

    if audio is not None:
        spoken = calls.run("stt", Transcript, audio)
        warnings.extend(warnings_for("stt", spoken))
        if spoken.status != "transcribed":
            stt.status = "needs_clarification"
            return answer("needs_clarification", "يرجى إعادة تسجيل الطلب أو كتابته.")
        stt.status = "completed"
        text = transcript = spoken.text

    understood = calls.run("intent", Intent, text)
    warnings.extend(warnings_for("intent", understood))
    if understood.status == "needs_clarification":
        nlp.status = "needs_clarification"
        return answer("needs_clarification", understood.clarification)
    if understood.status == "unsupported":
        nlp.status = "unsupported"
        return answer("unsupported", "يمكنك تجربة طلب وصف الصورة.")
    nlp.status = "completed"
    recognized = understood.intent
    if image is None:
        warnings.append(Warning(code="MISSING_IMAGE", message="شغّل الكاميرا لهذا الطلب.", stage="vision"))
        return answer("needs_clarification", "شغّل الكاميرا ثم أرسل طلب الوصف مجدداً.")
    # Snapshot a useful result before entering the potentially slow visual module.
    timeout_answer, prior_warnings = answer("partial", "فهمت طلب الوصف، وانتهت مهلة تحليل الصورة.")
    timeout_answer = timeout_answer.model_copy(deep=True)
    timeout_answer.stages[-1] = Stage(stage="vision", status="failed", error=StageError(
        code="INFERENCE_TIMEOUT", message="انتهت مهلة تحليل الصورة.", retryable=True))
    calls.timeout_result = (timeout_answer, [*prior_warnings, Warning(
        code="PARTIAL_RESULT", message=timeout_answer.response_text, stage="vision")])
    try:
        evidence = calls.run("vision", Vision, image)
    except ApiProblem as problem:
        vision.status = "failed"
        vision.error = StageError(code=problem.code, message=problem.message, retryable=problem.retryable)
        warnings.append(Warning(code="PARTIAL_RESULT", message=problem.message, stage="vision"))
        return answer("partial", "فهمت طلب الوصف، وتعذّر تحليل الصورة.")
    vision.status = "completed"
    warnings.extend(warnings_for("vision", evidence))
    labels = list(dict.fromkeys(item.display_text for item in evidence.detections))
    message = "العناصر المرصودة في الصورة: " + "، ".join(labels) if labels else "لم تُرصد عناصر مدعومة في الصورة."
    return answer("completed", message)

