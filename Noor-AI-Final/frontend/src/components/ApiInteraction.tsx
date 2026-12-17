import { useEffect, useRef, useState } from 'react'
import { useAction } from '../api/useAction'
import type { ReactNode } from 'react'
import type { ApiSuccess, CameraQuality } from '../api/contracts'
import { api } from '../api/client'
import { Button } from './Button'
import { StatusMessage } from './StatusMessage'
import { InfoIcon } from './Icons'

type FeedbackProps = { busy: boolean; error: string; result: ApiSuccess<unknown> | null; children?: ReactNode }

export function Feedback({ busy, error, result, children }: FeedbackProps) {
  if (busy) return <p role="status">جارٍ معالجة الطلب…</p>
  if (error) return <StatusMessage title="تعذّر إكمال الطلب" tone="error" announcement="assertive">{error}</StatusMessage>
  if (!result) return <p className="empty-state">لم يُرسل أي طلب بعد.</p>
  return <div className="interaction-result" aria-live="polite">
    {result.meta.execution === 'mock' && <strong className="mode-badge">محاكاة تجريبية</strong>}
    {result.meta.execution === 'mixed' && <strong className="mode-badge">نتيجة تتضمن مكوّنات محاكاة</strong>}
    {children}
    {result.warnings.filter(w => w.code !== 'CAMERA_QUALITY').map((w, i) => <p key={i}>{w.message}</p>)}
  </div>
}

/** Gentle Camera Guide hint: shown only when the guide classified the photo as blurry or too dark (an
 *  "uncertain" result gives the user nothing to act on, so it is not shown). Never blocks the answer. */
export function QualityHint({ quality }: { quality?: CameraQuality | null }) {
  if (!quality?.advice || quality.status !== 'classified' || quality.label === 'usable') return null
  return <p className="quality-hint" role="note"><InfoIcon/><span><strong>ملاحظة عن الصورة</strong>{quality.advice}</span></p>
}

// ---------------------------------------------------------------- speech output
type Spoken = Awaited<ReturnType<typeof api.synthesize>>
const cache = new Map<string, Spoken>()           // avoid generating the same answer twice in a session
const AUTO_KEY = 'noor-auto-voice'

function autoVoicePreferred() {
  try { return localStorage.getItem(AUTO_KEY) !== '0' } catch { return true }
}

export function AutoVoiceToggle() {
  const [on, setOn] = useState(autoVoicePreferred)
  return <label className="check-row">
    <input type="checkbox" checked={on} onChange={e => {
      setOn(e.target.checked)
      try { localStorage.setItem(AUTO_KEY, e.target.checked ? '1' : '0') } catch { /* private mode */ }
    }}/>
    قراءة الرد بصوت عربي تلقائياً
  </label>
}

const browserVoice = () => typeof window !== 'undefined' && 'speechSynthesis' in window

/**
 * Plays the answer with Noor's Arabic XTTS model. Auto-starts only for real-model results when the
 * user enabled automatic reading. The browser voice is an explicitly labelled fallback, never presented
 * as the team's model.
 */
export function SpeechPlayer({ text, auto = false }: { text: string; auto?: boolean }) {
  const action = useAction<Spoken>()
  const player = useRef<HTMLAudioElement>(null)
  const [fallback, setFallback] = useState(false)
  const started = useRef(false)

  function load() {
    const hit = cache.get(text)
    void action.run(async signal => {
      if (hit) return hit
      const spoken = await api.synthesize(text, signal)
      if (cache.size > 20) cache.delete(cache.keys().next().value!)
      cache.set(text, spoken)
      return spoken
    })
  }

  useEffect(() => {
    if (auto && !started.current && autoVoicePreferred()) { started.current = true; load() }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [auto, text])

  useEffect(() => {
    if (!action.result || !player.current) return
    const link = URL.createObjectURL(action.result.blob)
    player.current.src = link
    if (auto && action.result.execution === 'model') void player.current.play().catch(() => undefined)
    return () => URL.revokeObjectURL(link)
  }, [action.result, auto])

  useEffect(() => () => { if (browserVoice()) window.speechSynthesis.cancel() }, [])

  function stop() {
    player.current?.pause()
    if (player.current) player.current.currentTime = 0
    if (browserVoice()) window.speechSynthesis.cancel()
  }

  function speakWithBrowser() {
    if (!browserVoice()) return
    window.speechSynthesis.cancel()
    const u = new SpeechSynthesisUtterance(text)
    u.lang = 'ar'
    window.speechSynthesis.speak(u)
    setFallback(true)
  }

  return <div className="interaction-result speech-player">
    {!action.result && !action.busy && <Button variant="outline" onClick={load}>طلب الصوت</Button>}
    {action.busy && <p role="status">جارٍ تجهيز الصوت…</p>}
    {action.error && <>
      <p role="alert">{action.error}</p>
      {browserVoice() && <Button variant="outline" onClick={speakWithBrowser}>القراءة بصوت المتصفح (بديل)</Button>}
    </>}
    {fallback && <p className="small-note">يُستخدم صوت المتصفح البديل، وليس نموذج نور الصوتي.</p>}
    {action.result && <>
      <p className="small-note">{action.result.execution === 'mock' ? 'نغمة محاكاة لتجربة التشغيل.' : 'الرد بصوت نور العربي'}</p>
      <audio controls ref={player} aria-label="تشغيل الصوت" />
      <div className="button-row">
        <Button variant="outline" onClick={() => { if (player.current) { player.current.currentTime = 0; void player.current.play().catch(() => undefined) } }}>إعادة التشغيل</Button>
        <Button variant="outline" onClick={stop}>إيقاف الصوت</Button>
      </div>
    </>}
  </div>
}
