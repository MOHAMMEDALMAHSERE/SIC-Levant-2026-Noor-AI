import { useState } from 'react'
import type { ReactNode } from 'react'
import { api } from '../api/client'
import { Feedback, SpeechPlayer } from '../components/ApiInteraction'
import { useAction } from '../api/useAction'
import { Button } from '../components/Button'
import { FeaturePageShell } from '../components/FeaturePageShell'
import { LiveCapture } from '../components/LiveCapture'

const REASONS: Record<string, string> = {
  no_hands: 'لم تظهر اليدان بوضوح في التسجيل. اقترب من الكاميرا وأعد المحاولة.',
  low_confidence: 'لم يتعرّف النموذج على الإشارة بثقة كافية. جرّب تسجيلاً آخر.',
}

export function SignToTextPage() {
  const [video, setVideo] = useState<File>()
  const [live, setLive] = useState(false)
  const [liveOut, setLiveOut] = useState<ReactNode | null>(null)
  const action = useAction<Awaited<ReturnType<typeof api.recognize>>>()
  const prediction = action.result?.data.prediction
  const reason = action.result?.data.reason
  return <FeaturePageShell title="الإشارة إلى نص"
    description="شغّل الكاميرا واضغط «سجّل إشارة»، استعد ثانية، ثم أدِّ إشارة واحدة خلال ٣ ثوانٍ."
    boundary="يتعرّف النموذج على إشارة أمريكية (ASL) معزولة واحدة في كل مرة من مفردات محدودة، وليس جُملاً متصلة ولا لغة الإشارة العربية. الكلمة العربية ترجمة للعرض."
    result={liveOut ?? <Feedback {...action}>{prediction ? <>
      <div className="sign-answer"><p className="big-result">{prediction.display_text}</p>
      {prediction.gloss && prediction.gloss !== prediction.display_text && <p>الإشارة الأمريكية: <bdi lang="en">{prediction.gloss}</bdi></p>}</div>
      <SpeechPlayer key={action.result?.request_id} text={prediction.display_text}/></> :
      <p>{REASONS[reason ?? ''] ?? 'تعذّر التعرّف إلى الإشارة. يمكنك اختيار تسجيل آخر.'}</p>}</Feedback>}>
    <LiveCapture sign disabled={action.busy} onActive={setLive} onResult={n => { setLiveOut(n); if (n) action.clear() }}/>
    <form onSubmit={e => { e.preventDefault(); setLiveOut(null); if (!live && video) void action.run(s => api.recognize(video, s)) }}>
      <label htmlFor="sign-video">أو ارفع فيديو قصيراً (MP4، حتى ٥ ثوانٍ)</label>
      <input id="sign-video" type="file" accept="video/mp4,.mp4" required onChange={e => { action.clear(); setVideo(e.target.files?.[0]) }}/>
      <Button type="submit" disabled={live || action.busy || !video}>التعرّف إلى الإشارة</Button>
    </form>
  </FeaturePageShell>
}
