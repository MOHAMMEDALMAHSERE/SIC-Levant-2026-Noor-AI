class ApiProblem(Exception):
    def __init__(self, status, code, message, *, field=None, reason=None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message
        self.details = [{"field": field, "reason": reason}] if reason else []
        self.retryable = status in (429, 503)


def invalid(field=None, reason="invalid_value", status=422):
    return ApiProblem(status, "INVALID_INPUT", "تعذرت قراءة المدخل. تحقّق من البيانات المرسلة.", field=field, reason=reason)


def unsupported(field):
    return ApiProblem(415, "UNSUPPORTED_FORMAT", "صيغة الملف أو الطلب غير مدعومة.", field=field, reason="unsupported_format")


def unavailable():
    return ApiProblem(503, "MODEL_UNAVAILABLE", "المكوّن المطلوب غير متاح الآن.")


def bad_output():
    return ApiProblem(500, "INVALID_MODEL_OUTPUT", "تعذرت قراءة نتيجة المكوّن.")


def failed():
    return ApiProblem(500, "INFERENCE_FAILED", "تعذّر تنفيذ المعالجة.")

