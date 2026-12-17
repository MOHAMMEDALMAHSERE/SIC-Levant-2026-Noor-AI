import { apiConfig, apiPaths } from './config'
import type { ApiSuccess, AssistantResult, Health, Intent, SignLookupData, SignRecognitionData, Transcript, Vision } from './contracts'

const invalid = () => new Error('تعذّرت قراءة استجابة الخدمة.')
const obj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const str = (v: unknown): v is string => typeof v === 'string'
const nullable = (v: unknown) => v === null || str(v)
const score = (v: unknown) => v == null || (typeof v === 'number' && Number.isFinite(v))
const oneOf = (v: unknown, ...values: string[]) => str(v) && values.includes(v)
const positive = (v: unknown) => typeof v === 'number' && Number.isInteger(v) && v > 0
const optionalStr = (v: unknown) => v === undefined || nullable(v)
const quality = (v: unknown) => v === undefined || v === null || obj(v) &&
  oneOf(v.status, 'classified', 'uncertain', 'unavailable') && (v.label === null || oneOf(v.label, 'usable', 'blurry', 'too_dark')) &&
  nullable(v.advice)

function vision(v: Record<string, unknown>) {
  return oneOf(v.status, 'analyzed', 'no_detections') && obj(v.image) && optionalStr(v.description) && quality(v.camera_quality) &&
    positive(v.image.width) && positive(v.image.height) && Array.isArray(v.detections) &&
    (v.status === 'analyzed') === Boolean(v.detections.length) &&
    v.detections.every(d => obj(d) && str(d.detection_id) && str(d.label_id) && str(d.display_text) &&
      score(d.score) && obj(d.bbox) && ['x', 'y'].every(axis => {
        if (!obj(d.bbox)) return false
        const lo = d.bbox[axis + '_min'], hi = d.bbox[axis + '_max']
        return typeof lo === 'number' && typeof hi === 'number' && 0 <= lo && lo < hi && hi <= 1
      }))
}

function lookup(v: Record<string, unknown>) {
  if (!str(v.normalized_text) || !str(v.sign_language_id) || !Array.isArray(v.items) || !Array.isArray(v.missing_units)) return false
  if (!v.items.every(a => obj(a) && str(a.asset_id) && str(a.asset_url) && str(a.mime_type) &&
    str(a.display_text) && str(a.label_id) && str(a.source_text))) return false
  if (!v.missing_units.every(u => obj(u) && str(u.source_text) && oneOf(u.reason, 'unsupported_sign', 'asset_unavailable'))) return false
  try { v.items.forEach(item => assetUrl(item.asset_url)) } catch { return false }
  const positions = [...v.items, ...v.missing_units].map(u => u.position).sort((a, b) => a - b)
  return positions.length > 0 && positions.every((p, i) => p === i) &&
    v.status === (v.items.length === 0 ? 'unsupported' : v.missing_units.length ? 'partial' : 'complete')
}

export function assetUrl(path: string) {
  const origin = new URL(apiConfig.baseUrl || window.location.origin)
  const asset = new URL(path, origin)
  if (asset.origin !== origin.origin || !asset.pathname.startsWith('/media/signs/')) throw invalid()
  return asset.href
}

async function request(path: string, init: RequestInit) {
  let response: Response
  const signal = import.meta.env.MODE === 'demo' ? AbortSignal.any([
    ...(init.signal ? [init.signal] : []), AbortSignal.timeout(85000),
  ]) : init.signal
  try {
    response = await fetch(apiConfig.baseUrl + path, {
      ...init, signal, credentials: import.meta.env.MODE === 'demo' ? 'same-origin' : 'omit', cache: 'no-store',
    })
  } catch (error) {
    if (init.signal?.aborted) throw error
    throw new Error('تعذّر الاتصال بخدمة نور. تحقّق من تشغيل الخادم ثم حاول مجدداً.')
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    if (obj(body) && obj(body.error) && str(body.error.message)) {
      throw new Error(body.error.message + (str(body.request_id) ? ' (' + body.request_id + ')' : ''))
    }
    throw new Error('تعذّر إكمال الطلب (' + response.status + ').')
  }
  return response
}

async function json<T>(path: string, init: RequestInit, valid: (v: Record<string, unknown>) => boolean): Promise<ApiSuccess<T>> {
  const res = await request(path, init)
  if (!res.headers.get('content-type')?.includes('application/json')) throw invalid()
  const body: unknown = await res.json()
  if (!obj(body) || !str(body.request_id) || !obj(body.data) || !valid(body.data) ||
      !obj(body.meta) || body.meta.contract_version !== apiConfig.contractReference ||
      !oneOf(body.meta.execution, 'mock', 'model', 'mixed', 'system') || !Array.isArray(body.warnings) ||
      !body.warnings.every(w => obj(w) && str(w.code) && str(w.message) && nullable(w.stage))) throw invalid()
  return body as unknown as ApiSuccess<T>
}

function payload(body: object, signal?: AbortSignal): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal }
}

function parts(values: Record<string, string | File | undefined>, signal?: AbortSignal): RequestInit {
  const body = new FormData()
  for (const [key, value] of Object.entries(values)) {
    if (value instanceof File && value.type === 'audio/x-wav') body.append(key, value.slice(0, value.size, 'audio/wav'), value.name)
    else if (value !== undefined) body.append(key, value)
  }
  return { method: 'POST', body, signal }
}

export const api = {
  recognize: (video: File, signal?: AbortSignal) => json<SignRecognitionData>(apiPaths.signRecognize,
    parts({ video, sign_language_id: 'asl' }, signal), v => str(v.sign_language_id) &&
    (v.status === 'unknown' ? v.prediction === null && oneOf(v.reason, 'low_confidence','unsupported_sign','no_hands','unrecognized') :
     v.status === 'recognized' && v.reason === null && obj(v.prediction) && str(v.prediction.label_id) && str(v.prediction.display_text) && score(v.prediction.score) && optionalStr(v.prediction.gloss))),
  lookup: (text: string, signal?: AbortSignal) => json<SignLookupData>(apiPaths.signLookup,
    payload({ text, language: 'ar', sign_language_id: 'asl' }, signal), lookup),
  transcribe: (audio: File, signal?: AbortSignal) => json<Transcript>(apiPaths.speechTranscribe, parts({audio}, signal),
    v => str(v.language) && score(v.score) && (v.status === 'transcribed' ? str(v.text) : oneOf(v.status,'no_speech','unintelligible') && v.text === null)),
  predict: (text: string, signal?: AbortSignal) => json<Intent>(apiPaths.intentPredict, payload({text}, signal),
    v => oneOf(v.status,'recognized','needs_clarification','unsupported') && nullable(v.intent) && obj(v.parameters) && nullable(v.clarification) && nullable(v.reason) && score(v.score)),
  analyze: (image: File, signal?: AbortSignal) => json<Vision>(apiPaths.visionAnalyze, parts({image}, signal), vision),
  ask: (values: { text?: string; audio?: File; image?: File }, signal?: AbortSignal) => json<AssistantResult>(
    apiPaths.assistantAsk, parts(values, signal), v => oneOf(v.status,'completed','needs_clarification','unsupported','partial') &&
    str(v.response_text) && nullable(v.transcript) && nullable(v.input_text) && nullable(v.intent) && obj(v.parameters) &&
    (v.vision === null || obj(v.vision) && vision(v.vision)) && quality(v.camera_quality) && optionalStr(v.response_source) &&
    Array.isArray(v.stages) && v.stages.every(s => obj(s) &&
      str(s.stage) && str(s.status) && (s.error === null || obj(s.error) && str(s.error.code) && str(s.error.message) && typeof s.error.retryable === 'boolean'))),
  health: (signal?: AbortSignal) => json<Health>(apiPaths.health, {signal}, v => v.status === 'ok' && v.service === 'noor-ai' &&
    typeof v.models_ready === 'boolean' && Array.isArray(v.components) && v.components.every(c => obj(c) && str(c.module) && oneOf(c.status,'ready','mock','loading','unavailable'))),
  async synthesize(text: string, signal?: AbortSignal, style: 'auto' | 'calm' | 'warning' | 'cheerful' | 'sad' = 'auto') {
    const response = await request(apiPaths.speechSynthesize, payload({text, language: 'ar', output_format: 'wav', style}, signal))
    const execution = response.headers.get('x-execution-mode')
    if (!oneOf(execution, 'mock', 'model') || !response.headers.get('x-request-id') ||
      response.headers.get('x-contract-version') !== apiConfig.contractReference ||
      response.headers.get('content-type')?.split(';')[0] !== 'audio/wav') throw invalid()
    const blob = await response.blob()
    if (blob.size <= 44) throw invalid()
    return { blob, execution }
  },
}

