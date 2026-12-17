import { useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api } from '../api/client'
import { AutoVoiceToggle, Feedback, QualityHint, SpeechPlayer } from '../components/ApiInteraction'
import { useAction } from '../api/useAction'
import { Button } from '../components/Button'
import { FeaturePageShell } from '../components/FeaturePageShell'
import { LiveCapture } from '../components/LiveCapture'

export function AssistantPage() {
  const [mode, setMode] = useState('text')
  const [text, setText] = useState('')
  const [audio, setAudio] = useState<File>()
  const [cameraOn, setCameraOn] = useState(false)
  const frame = useRef<(() => Promise<File | undefined>) | null>(null)
  const [liveOut, setLiveOut] = useState<ReactNode | null>(null)
  const action = useAction<Awaited<ReturnType<typeof api.ask>>>()
  const result = action.result?.data
  return <FeaturePageShell title="المساعد الصوتي والبصري" description="وجّه الكاميرا، ثم اضغط الزر الكبير واسأل بصوتك."
    boundary="الإجابة مبنية على ما يرصده نموذج الرؤية في الصورة فقط، والمسافات تقريبية (قريب/بعيد). لا تعتمد عليها وحدها للتنقّل الآمن."
    result={liveOut ?? <Feedback {...action}>{result && <>
      {result.transcript && <p className="question-text">نص التسجيل: {result.transcript}</p>}
      {result.status === 'partial' && <strong>اكتمل جزء من الطلب</strong>}
      <p className="answer-text">{result.response_text}</p>
      <QualityHint quality={result.camera_quality}/>
      <SpeechPlayer key={action.result?.request_id} text={result.response_text} auto={action.result?.meta.execution === 'model'}/>
    </>}</Feedback>}>
    <AutoVoiceToggle/>
    <LiveCapture disabled={action.busy} onActive={setCameraOn} frameRef={frame} onResult={n => { setLiveOut(n); if (n) action.clear() }}/>
    <form onSubmit={e => { e.preventDefault(); setLiveOut(null); void action.run(async s => {
      // a typed or uploaded request uses a fresh snapshot from the open camera; empty text means "what is in front of me?"
      const image = await frame.current?.()
      const question = text.trim() || (image ? 'شو قدامي؟' : '')
      return api.ask(mode === 'audio' ? {audio, image} : {text: question, image}, s)
    }) }}>
      <label htmlFor="input-mode">طريقة إدخال الطلب</label>
      <select id="input-mode" value={mode} onChange={e => {action.clear(); setAudio(undefined); setMode(e.target.value)}}>
        <option value="text">كتابة</option><option value="audio">رفع تسجيل صوتي</option>
      </select>
      {mode === 'text' ? <><label htmlFor="ask-text">أو اكتب سؤالك</label>
        <textarea id="ask-text" required={!cameraOn} maxLength={500} value={text} placeholder="مثلاً: هل يوجد باب أمامي؟" onChange={e => {action.clear(); setText(e.target.value)}}/></> :
        <><label htmlFor="ask-audio">تسجيل WAV ‏(PCM16)، حتى عشر ثوانٍ</label>
        <input id="ask-audio" required type="file" accept=".wav,audio/wav" onChange={e => {action.clear(); setAudio(e.target.files?.[0])}}/></>}
      {cameraOn && <p className="small-note">يُرسل الطلب مع لقطة من الكاميرا المفتوحة.</p>}
      <Button type="submit" disabled={action.busy || (mode === 'text' ? !text.trim() && !cameraOn : !audio)}>إرسال الطلب</Button>
    </form>
  </FeaturePageShell>
}

