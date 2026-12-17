import { useEffect, useRef, useState } from 'react'
import { api, assetUrl } from '../api/client'
import { Feedback } from '../components/ApiInteraction'
import { useAction } from '../api/useAction'
import { Button } from '../components/Button'
import { FeaturePageShell } from '../components/FeaturePageShell'

/** Plays the clips one after another in sentence order. */
function Sequence({ urls }: { urls: { url: string; label: string }[] }) {
  const player = useRef<HTMLVideoElement>(null)
  const [index, setIndex] = useState(-1)
  useEffect(() => {
    if (index < 0 || !player.current) return
    player.current.src = urls[index]!.url
    player.current.muted = true
    void player.current.play().catch(() => undefined)
  }, [index, urls])
  if (urls.length < 2) return null
  return <div className="interaction-result">
    <Button variant="accent" onClick={() => setIndex(0)}>تشغيل الجملة بالترتيب</Button>
    {index >= 0 && <>
      <p role="status">المقطع {index + 1} من {urls.length}: {urls[index]!.label}</p>
      <video ref={player} playsInline aria-label="تشغيل المقاطع بالترتيب"
        onEnded={() => setIndex(i => (i + 1 < urls.length ? i + 1 : -1))}/>
    </>}
  </div>
}

export function TextToSignPage() {
  const [text, setText] = useState('')
  const action = useAction<Awaited<ReturnType<typeof api.lookup>>>()
  const data = action.result?.data
  const units = data ? [...data.items, ...data.missing_units].sort((a, b) => a.position - b.position) : []
  const playable = data ? data.items.slice().sort((a, b) => a.position - b.position)
    .map(i => ({ url: assetUrl(i.asset_url), label: i.display_text })) : []
  const missing = data?.missing_units ?? []
  return <FeaturePageShell stacked title="النص إلى إشارات" description="اكتب جملة بالعربية، ونعرض لك مقاطع الإشارات بترتيب الكلمات."
    boundary="المقاطع إشارات أمريكية (ASL) من مكتبة محدودة، يُختار لكل كلمة أقرب معنى متاح. تحتاج إلى مراجعة لغوية، ولا تُنشر خارج المشروع قبل التأكد من ترخيصها."
    result={<Feedback {...action}>{data && <>
      <p>{data.status === 'complete' ? 'يتوفر مقطع لكل الوحدات.' : data.status === 'partial' ? 'تغطية جزئية للنص.' : 'لا تتوفر مقاطع لهذا النص.'}</p>
      <Sequence urls={playable}/>
      <ol className="sign-sequence">{units.map(unit => 'asset_url' in unit ?
        <li key={unit.position}>{unit.source_text}
          {unit.display_text !== unit.source_text && <span className="clip-meaning">الإشارة: {unit.display_text}</span>}
          <video controls playsInline preload="metadata" aria-label={'مقطع ' + unit.display_text} src={assetUrl(unit.asset_url)}/></li> :
        <li key={unit.position} className="is-missing">{unit.source_text}
          <span className="clip-meaning">{unit.reason === 'asset_unavailable' ? ' (المقطع غير متاح)' : ' (غير مدعومة)'}</span>
          <span className="clip-missing" aria-hidden="true">لا يوجد مقطع</span></li>)}</ol>
      {missing.length > 0 && <p className="missing-list">كلمات بلا مقطع: {missing.map(m => m.source_text).join('، ')}</p>}
    </>}</Feedback>}>
    <form onSubmit={e => { e.preventDefault(); void action.run(s => api.lookup(text, s)) }}>
      <label htmlFor="lookup-text">النص العربي</label>
      <textarea id="lookup-text" maxLength={500} required value={text} placeholder="أريد تناول المثلجات" onChange={e => {action.clear(); setText(e.target.value)}}/>
      <Button type="submit" disabled={action.busy || !text.trim()}>عرض المقاطع</Button>
    </form>
  </FeaturePageShell>
}
