/** Provisional subset of docs/api-contracts-v0.1.md. Not runtime validation. */
export type ExecutionMode = 'mock' | 'model' | 'mixed' | 'system'

export interface ApiWarning {
  code: string
  message: string
  stage: string | null
}

export interface ApiSuccess<TData> {
  request_id: string
  data: TData
  warnings: ApiWarning[]
  meta: { contract_version: string; execution: ExecutionMode }
}

export interface ApiError {
  request_id: string
  contract_version: string
  error: {
    code: string
    message: string
    details: { field: string | null; reason: string }[]
    retryable: boolean
  }
}

export interface SignPrediction {
  label_id: string
  display_text: string
  score?: number | null
  /** English ASL gloss of a recognised sign (real model). */
  gloss?: string | null
}

/** Gentle Camera Guide v0.3.0 advisory result. Never blocks analysis. */
export interface CameraQuality {
  status: 'classified' | 'uncertain' | 'unavailable'
  label: 'usable' | 'blurry' | 'too_dark' | null
  advice: string | null
}

export type SignRecognitionData = { sign_language_id: string } & (
  | { status: 'recognized'; prediction: SignPrediction; reason: null }
  | { status: 'unknown'; prediction: null; reason: 'low_confidence' | 'unsupported_sign' | 'no_hands' | 'unrecognized' }
)

export interface SignAssetItem {
  position: number
  source_text: string
  label_id: string
  display_text: string
  asset_id: string
  asset_url: string
  mime_type: string
}

export interface MissingUnit {
  position: number
  source_text: string
  reason: 'unsupported_sign' | 'asset_unavailable'
}

type NonEmpty<T> = [T, ...T[]]

export type SignLookupData = { sign_language_id: string; normalized_text: string } & (
  | { status: 'complete'; items: NonEmpty<SignAssetItem>; missing_units: [] }
  | { status: 'partial'; items: NonEmpty<SignAssetItem>; missing_units: NonEmpty<MissingUnit> }
  | { status: 'unsupported'; items: []; missing_units: NonEmpty<MissingUnit> }
)

export interface Transcript {
  status: 'transcribed' | 'no_speech' | 'unintelligible'
  text: string | null
  language: string
  score?: number | null
}

export interface Intent {
  status: 'recognized' | 'needs_clarification' | 'unsupported'
  intent: string | null
  parameters: Record<string, unknown>
  clarification: string | null
  reason: string | null
  score?: number | null
}

export interface Vision {
  status: 'analyzed' | 'no_detections'
  image: { width: number; height: number }
  detections: (SignPrediction & {
    detection_id: string
    bbox: { x_min: number; x_max: number; y_min: number; y_max: number }
    direction?: string | null
    proximity?: string | null
  })[]
  description?: string | null
  camera_quality?: CameraQuality | null
}

export interface AssistantResult {
  status: 'completed' | 'needs_clarification' | 'unsupported' | 'partial'
  response_text: string
  transcript: string | null
  input_text: string | null
  intent: string | null
  parameters: Record<string, unknown>
  vision: Vision | null
  stages: { stage: string; status: string; error: { code: string; message: string; retryable: boolean } | null }[]
  camera_quality?: CameraQuality | null
  response_source?: string | null
}

export interface Health {
  status: 'ok'
  service: 'noor-ai'
  models_ready: boolean
  components: { module: string; status: 'ready' | 'mock' | 'loading' | 'unavailable'; detail?: string | null }[]
}
