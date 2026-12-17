import { Link } from 'react-router'
import { FeatureCard } from '../components/FeatureCard'
import { EyeIcon, HandIcon, KeyboardIcon, MicIcon, PlayScreenIcon, ShieldIcon, WaveIcon } from '../components/Icons'

export function HomePage() {
  return (
    <div className="page-width page-content">
      <section className="hero" aria-labelledby="page-title">
        <div className="hero-text">
          <p className="eyebrow">مساعد عربي للتواصل والرؤية</p>
          <h1 id="page-title" tabIndex={-1}>نور يقرّب المسافة بينك وبين العالم</h1>
          <p className="lead">اسأل بصوتك عمّا أمامك، حوّل الإشارة إلى نص، أو شاهد كلماتك بلغة الإشارة. كل شيء بخطوة واحدة.</p>
          <div className="hero-actions">
            <Link className="button button--accent" to="/assistant"><MicIcon size={26}/>ابدأ بالمساعد</Link>
            <a className="button button--ghost" href="#features-title">كل الخدمات</a>
          </div>
        </div>
        <div className="hero-art" aria-hidden="true"><div className="hero-sun"><span><span/></span></div></div>
      </section>
      <section aria-labelledby="features-title" className="features-section">
        <div className="section-heading"><h2 id="features-title">ماذا تريد أن تفعل؟</h2></div>
        <div className="feature-grid">
          <FeatureCard title="الإشارة إلى نص" path="/sign-to-text" icon={<HandIcon/>}
            description="أدِّ إشارة واحدة أمام الكاميرا، ونكتبها لك ونقرؤها بصوت عربي." />
          <FeatureCard title="النص إلى إشارات" path="/text-to-sign" icon={<PlayScreenIcon/>}
            description="اكتب جملة بالعربية، وشاهد مقاطع الإشارات بترتيب كلماتها." />
          <FeatureCard title="المساعد الصوتي والبصري" path="/assistant" amber icon={<EyeIcon size={38} color="#7A5600"/>}
            description="وجّه الكاميرا واسأل بصوتك: ماذا أمامي؟ ماذا كُتب هنا؟" />
        </div>
      </section>
      <ul className="trust-row" aria-label="ما يجب أن تعرفه" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
        <li className="trust-item"><ShieldIcon/>لا نحفظ الصور ولا التسجيلات.</li>
        <li className="trust-item"><WaveIcon/>كل رد يمكن سماعه بصوت عربي.</li>
        <li className="trust-item"><KeyboardIcon/>يعمل بلوحة المفاتيح وقارئ الشاشة.</li>
      </ul>
    </div>
  )
}
