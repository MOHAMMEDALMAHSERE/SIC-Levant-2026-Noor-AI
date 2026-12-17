import { useEffect, useRef } from 'react'
import { Route, Routes, useLocation } from 'react-router'
import { SiteHeader } from '../components/SiteHeader'
import { SiteFooter } from '../components/SiteFooter'
import { HomePage } from '../pages/HomePage'
import { SignToTextPage } from '../pages/SignToTextPage'
import { TextToSignPage } from '../pages/TextToSignPage'
import { AssistantPage } from '../pages/AssistantPage'
import { NotFoundPage } from '../pages/NotFoundPage'
import { navigationItems } from './navigation'

export function App() {
  const { pathname } = useLocation()
  const previousPath = useRef(pathname)

  useEffect(() => {
    const title = navigationItems.find((item) => item.path === pathname)?.label ?? 'الصفحة غير موجودة'
    document.title = `${title} | نور AI`
    // On in-app route changes, announce the new heading through real focus.
    // Leave first-load focus alone so the skip link remains the first Tab stop.
    if (previousPath.current !== pathname) {
      document.getElementById('page-title')?.focus({ preventScroll: true })
      window.scrollTo({ top: 0, behavior: 'instant' })
      previousPath.current = pathname
    }
  }, [pathname])

  return (
    <div className="site-shell">
      <a className="skip-link" href="#main-content">تجاوز إلى المحتوى</a>
      <SiteHeader key={pathname} />
      <main id="main-content" tabIndex={-1} className="site-main">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/sign-to-text" element={<SignToTextPage />} />
          <Route path="/text-to-sign" element={<TextToSignPage />} />
          <Route path="/assistant" element={<AssistantPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>
      <SiteFooter />
    </div>
  )
}
