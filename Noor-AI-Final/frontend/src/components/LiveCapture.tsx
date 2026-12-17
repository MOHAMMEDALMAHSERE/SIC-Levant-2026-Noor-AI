import { useEffect, useRef, useState } from 'react'
import type { MutableRefObject, ReactNode } from 'react'
import { api } from '../api/client'
import { deviceError, record, recorderFormat, signClip, snapshot, speechWav, stopTracks, wait } from '../media/capture'
import { Button } from './Button'
import { SpeechPlayer } from './ApiInteraction'
import { CameraIcon, EyeIcon, InfoIcon, MicIcon, RecordDot, TextIcon } from './Icons'

const arabicDigits = (n: number) => String(n).replace(/\d/g, d => '٠١٢٣٤٥٦٧٨٩'.charAt(Number(d)))
import type { CameraQuality } from '../api/contracts'

const UNKNOWN_SIGN: Record<string, string> = {
  no_hands: 'لم تظهر اليدان بوضوح. اقترب من الكاميرا وأعد المحاولة.',
  low_confidence: 'لم يتعرّف النموذج على الإشارة بثقة كافية. أعد المحاولة.',
}
const HINT_GAP_MS = 15000

type Job = 'sign' | 'snapshot' | 'auto' | 'mic' | 'read'
/** frameRef: lets the page take a snapshot from the open camera for a typed request. */
type Props = { sign?: boolean; disabled: boolean; onActive: (active: boolean) => void; image?: File;
  frameRef?: MutableRefObject<(() => Promise<File | undefined>) | null>
  /** When given, results are shown in the page's «النتيجة» panel instead of under the buttons. */
  onResult?: (content: ReactNode | null) => void }

export function LiveCapture({ sign = false, disabled, onActive, image, frameRef, onResult }: Props) {
  const camera = useRef<MediaStream | undefined>(undefined)
  const pending = useRef<AbortController | null>(null)
  const job = useRef<AbortController | null>(null)
  const finish = useRef<AbortController | null>(null)
  const preview = useRef<HTMLVideoElement>(null)
  const [cameraState, setCameraState] = useState<'off' | 'starting' | 'on'>('off')
  const [mode, setMode] = useState<Job | null>(null)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState('')
  const [recording, setRecording] = useState(false)
  const [question, setQuestion] = useState('')
  const [gloss, setGloss] = useState('')
  const [count, setCount] = useState<number | null>(null)
  const [spoken, setSpoken] = useState<{ text: string; key: number } | null>(null)
  const [hint, setHint] = useState('')
  const lastHint = useRef<{ text: string; at: number }>({ text: '', at: 0 })

  // Gentle Camera Guide: show a hint only when quality is classified as poor (not when uncertain), and not the same hint again within 15 s.
  function showQuality(q?: CameraQuality | null) {
    const text = q && q.status === 'classified' && q.label !== 'usable' ? q.advice ?? '' : ''
    const now = Date.now()
    if (!text) { setHint(''); return }
    if (text === lastHint.current.text && now - lastHint.current.at < HINT_GAP_MS) return
    lastHint.current = { text, at: now }
    setHint(text)
  }

  useEffect(() => {
    if (!frameRef) return
    frameRef.current = async () => camera.current ? snapshot(preview.current) : undefined
    return () => { frameRef.current = null }
  }, [frameRef])

  useEffect(() => () => {
    pending.current?.abort()
    job.current?.abort()
    job.current = null
    stopTracks(camera.current)
  }, [])

  function cancelJob() {
    job.current?.abort()
    job.current = null
    finish.current = null
    setRecording(false)
    setMode(null)
    setStatus('')
    onActive(!!camera.current)
  }

  function stopCamera() {
    pending.current?.abort()
    pending.current = null
    stopTracks(camera.current)
    camera.current = undefined
    cancelJob()
    setCameraState('off')
  }

  async function startCamera() {
    if (pending.current || camera.current || job.current || disabled) return
    const owner = new AbortController()
    pending.current = owner
    setCameraState('starting')
    setError('')
    setResult('')
    onActive(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({video: { width: {ideal: 640, max: 1280}, height: {ideal: 480, max: 720}, frameRate: {ideal: 15, max: 30} }, audio: false})
      if (owner.signal.aborted) { stopTracks(stream); return }
      camera.current = stream
      stream.getVideoTracks()[0]?.addEventListener('ended', () => {
        if (camera.current === stream && !owner.signal.aborted) { stopCamera(); setError('انقطع اتصال الكاميرا.') }
      }, { once: true })
      setCameraState('on')
    } catch (e) {
      if (!owner.signal.aborted) { stopCamera(); setError(deviceError(e, 'video')) }
    }
  }

  async function start(which: Job) {
    if (job.current || disabled) return
    const owner = new AbortController()
    const signal = owner.signal
    job.current = owner
    setMode(which)
    setError('')
    setResult('')
    setQuestion('')
    setGloss('')
    setSpoken(null)
    onActive(true)
    const mockLabel = (execution: string) => execution === 'mock' ? 'محاكاة تجريبية — ' : execution === 'mixed' ? 'محاكاة جزئية  ' : ''
    // Timeout covers upload and response body. Manual cancellation is silent.
    const request = async <T,>(call: (s: AbortSignal) => Promise<T>) => {
      signal.throwIfAborted()
      const timeout = AbortSignal.timeout(80000)
      try {
        const value = await call(AbortSignal.any([signal, timeout]))
        signal.throwIfAborted()
        return value
      } catch (e) {
        if (timeout.aborted) throw new Error('انتهت مهلة الطلب. حاول مجدداً.')
        throw e
      }
    }
    try {
      if (which === 'mic') {
        const format = recorderFormat('audio')
        if (!format || typeof OfflineAudioContext === 'undefined') throw new Error('التسجيل غير مدعوم هنا. يمكنك كتابة الطلب أو رفع ملف WAV.')
        setStatus('بانتظار إذن الميكروفون…')
        let mic: MediaStream
        try { mic = await navigator.mediaDevices.getUserMedia({audio: true, video: false}) }
        catch (e) { throw new Error(deviceError(e, 'audio')) }
        const release = () => stopTracks(mic)
        const done = new AbortController()
        let blob: Blob
        try {
          signal.throwIfAborted()
          signal.addEventListener('abort', release, { once: true })
          mic.getAudioTracks()[0]?.addEventListener('ended', () => done.abort(), {once:true})
          finish.current = done
          setRecording(true)
          setStatus('جارٍ التسجيل… يتوقف تلقائياً بعد ٨ ثوانٍ.')
          blob = await record(mic, format, 8000, signal, done.signal)
        } finally {
          release()
          signal.removeEventListener('abort', release)
          if (job.current === owner) { finish.current = null; setRecording(false) }
        }
        signal.throwIfAborted()
        setStatus('جارٍ تحليل التسجيل…')
        const audio = await speechWav(blob)
        signal.throwIfAborted()
        const frame = camera.current ? await snapshot(preview.current) : image
        const reply = await request(s => api.ask({audio, image: frame}, s))
        setQuestion(reply.data.transcript ?? '')
        setResult(mockLabel(reply.meta.execution) + reply.data.response_text)
        showQuality(reply.data.camera_quality)
        if (reply.meta.execution === 'model') setSpoken({ text: reply.data.response_text, key: Date.now() })
      } else if (which === 'sign') {
        // One isolated sign per attempt: get ready (1 s), record 3 s, recognise once. Retry = press again.
        if (!camera.current) throw new Error('شغّل الكاميرا أولاً.')
        setStatus('استعد… يبدأ التسجيل بعد ثانية.')
        await wait(1000, signal)
        setRecording(true)
        setCount(3)
        const tick = window.setInterval(() => setCount(c => (c && c > 1 ? c - 1 : c)), 1000)
        setStatus('جارٍ تسجيل إشارة واحدة (٣ ثوانٍ)…')
        const clip = await signClip(camera.current, signal, 3000).finally(() => { window.clearInterval(tick); setCount(null); setRecording(false) })
        signal.throwIfAborted()
        setStatus('جارٍ التعرّف على الإشارة…')
        const response = await request(s => api.recognize(clip, s))
        const prediction = response.data.prediction
        setResult(mockLabel(response.meta.execution) + (prediction
          ? prediction.display_text : UNKNOWN_SIGN[response.data.reason ?? ''] ?? 'إشارة غير معروفة'))
        if (prediction?.gloss && prediction.gloss !== prediction.display_text) setGloss(prediction.gloss)
        if (prediction && response.meta.execution === 'model') setSpoken({ text: prediction.display_text, key: Date.now() })
      } else if (which === 'read') {
        setStatus('جارٍ قراءة النص…')
        const frame = await snapshot(preview.current)
        const reply = await request(s => api.ask({ text: 'اقرأ النص المكتوب', image: frame }, s))
        setResult(mockLabel(reply.meta.execution) + reply.data.response_text)
        showQuality(reply.data.camera_quality)
        if (reply.meta.execution === 'model') setSpoken({ text: reply.data.response_text, key: Date.now() })
      } else {
        for (let i = 0; i < (which === 'auto' ? 6 : 1); i++) {
          if (i) { setStatus('بانتظار اللقطة التالية…'); await wait(4000, signal) }
          setStatus('جارٍ تحليل الصورة…')
          const frame = await snapshot(preview.current)
          const response = await request(s => api.analyze(frame, s))
          const labels = [...new Set(response.data.detections.map(d => d.display_text))]
          const answer = response.data.description || labels.join('، ') || 'لم تُرصد عناصر مدعومة.'
          setResult(mockLabel(response.meta.execution) + answer)
          showQuality(response.data.camera_quality)
          if (which === 'snapshot' && response.meta.execution === 'model') setSpoken({ text: answer, key: Date.now() })
        }
      }
    } catch (e) {
      if (!signal.aborted) setError(e instanceof Error ? e.message : 'تعذّر إكمال الالتقاط.')
    } finally {
      if (job.current === owner) cancelJob()
    }
  }

  const output = result || hint || spoken ? <div className="interaction-result" aria-live="polite">
    {question && <p className="question-text">سؤالك: «{question}»</p>}
    {result && (sign ? <div className="sign-answer"><p className="big-result">{result}</p>
      {gloss && <p>الإشارة الأمريكية: <bdi lang="en">{gloss}</bdi></p>}</div> : <p className="answer-text">{result}</p>)}
    {hint && <p className="quality-hint" role="note"><InfoIcon/><span><strong>ملاحظة عن الصورة</strong>{hint}</span></p>}
    {spoken && <SpeechPlayer key={spoken.key} text={spoken.text} auto />}
  </div> : null

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { onResult?.(output) }, [result, hint, spoken])

  const busy = !!mode
  return <div className="live-capture">
    <div className="camera-stage">
      {cameraState === 'on' ? <video autoPlay playsInline muted aria-label="معاينة الكاميرا" ref={node => {
        preview.current = node
        if (node && node.srcObject !== camera.current) node.srcObject = camera.current ?? null
      }}/> : <div className="camera-placeholder"><CameraIcon/>
        <span>{cameraState === 'starting' ? 'بانتظار إذن الكاميرا…' : sign ? 'شغّل الكاميرا لتسجيل إشارة' : 'شغّل الكاميرا ليرى نور ما أمامك'}</span></div>}
      {cameraState === 'on' && (recording
        ? <span className="stage-pill stage-pill--rec">جارٍ التسجيل</span>
        : <span className="stage-pill">الكاميرا جاهزة</span>)}
      {count !== null && <span className="countdown" aria-hidden="true">{arabicDigits(count)}</span>}
    </div>
    {sign && cameraState === 'on' &&
      <Button className="button--hero" disabled={busy} onClick={() => void start('sign')}><span className="button-icon"><RecordDot/></span>سجّل إشارة</Button>}
    {!sign && (mode === 'mic' ? <Button className="button--hero" variant="outline" onClick={() => finish.current ? finish.current.abort() : cancelJob()}>
      {recording ? 'إيقاف التسجيل وإرسال الطلب' : 'إلغاء الطلب'}</Button> :
      <Button className="button--hero" disabled={disabled || busy || cameraState === 'starting'} onClick={() => void start('mic')}>
        <span className="button-icon"><MicIcon/></span>اضغط واسأل نور</Button>)}
    {!sign && cameraState === 'on' && <div className="capture-actions">
      <Button variant="outline" disabled={busy} onClick={() => void start('snapshot')}><EyeIcon/>صِف ما أمامي</Button>
      <Button variant="outline" disabled={busy} onClick={() => void start('read')}><TextIcon/>اقرأ النص المكتوب</Button>
      <Button className="button--wide" variant="outline" disabled={busy} onClick={() => void start('auto')}>تحليل تلقائي (٦ لقطات كحد أقصى)</Button>
    </div>}
    {busy && mode !== 'mic' && <Button variant="outline" onClick={cancelJob}>إيقاف التحليل</Button>}
    {cameraState === 'off' ? <Button variant="outline" disabled={disabled || busy} onClick={() => void startCamera()}>تشغيل الكاميرا</Button> :
      <Button variant="outline" onClick={stopCamera}>إيقاف الكاميرا</Button>}
    <p role="status">{status}</p>
    {!onResult && output}
    {error && <p role="alert">{error}</p>}
</div>
}
