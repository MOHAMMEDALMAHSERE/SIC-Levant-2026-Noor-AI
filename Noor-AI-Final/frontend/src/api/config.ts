export const apiConfig = {
  baseUrl: import.meta.env.MODE === 'demo' ? '' :
    (import.meta.env.VITE_API_BASE_URL?.trim() || 'http://127.0.0.1:8000').replace(/\/+$/, ''),
  contractReference: '0.2',
} as const

export const apiPaths = {
  signRecognize: '/api/sign/recognize',
  signLookup: '/api/sign/lookup',
  speechTranscribe: '/api/speech/transcribe',
  intentPredict: '/api/intent/predict',
  visionAnalyze: '/api/vision/analyze',
  assistantAsk: '/api/assistant/ask',
  speechSynthesize: '/api/speech/synthesize',
  health: '/api/health',
} as const
