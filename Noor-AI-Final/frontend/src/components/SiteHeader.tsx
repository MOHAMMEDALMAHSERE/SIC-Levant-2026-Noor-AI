import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { Link } from 'react-router'
import { Button } from './Button'
import { Navigation } from './Navigation'
import { ContrastIcon, SunIcon } from './Icons'

/** Remembered per browser; storage may be unavailable (private mode), then it lasts for the visit. */
function usePreference(key: string, cls: string) {
  const [on, setOn] = useState(() => { try { return localStorage.getItem(key) === '1' } catch { return false } })
  useEffect(() => {
    document.documentElement.classList.toggle(cls, on)
    try { localStorage.setItem(key, on ? '1' : '0') } catch { /* not stored */ }
  }, [on, key, cls])
  return [on, setOn] as const
}

export function SiteHeader() {
  const [isOpen, setIsOpen] = useState(false)
  const toggle = useRef<HTMLButtonElement>(null)
  const [large, setLarge] = usePreference('noor-text-large', 'text-large')
  const [contrast, setContrast] = usePreference('noor-high-contrast', 'high-contrast')

  function closeMenu() {
    setIsOpen(false)
    toggle.current?.focus()
  }

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key === 'Escape' && isOpen) {
      event.preventDefault()
      closeMenu()
    }
  }

  return (
    <header className="site-header" onKeyDown={handleKeyDown}>
      <div className="header-inner page-width">
        <Link className="brand" to="/" aria-label="نور AI، الرئيسية"><span className="brand-mark"><SunIcon/></span>نور <bdi lang="en">AI</bdi></Link>
        <Navigation className="desktop-navigation" />
        <Button ref={toggle} className="mobile-menu-toggle" variant="outline"
          aria-expanded={isOpen} aria-controls="mobile-navigation" onClick={() => setIsOpen(!isOpen)}>
          {isOpen ? 'إغلاق القائمة' : 'القائمة'}
        </Button>
        <div className="mobile-navigation-container" hidden={!isOpen}>
          <Navigation id="mobile-navigation" onNavigate={closeMenu} />
        </div>
        <div className="header-tools">
          <button type="button" className="tool-button" aria-pressed={large} onClick={() => setLarge(!large)}
            aria-label="تكبير الخط" title="تكبير الخط">أ+</button>
          <button type="button" className="tool-button" aria-pressed={contrast} onClick={() => setContrast(!contrast)}
            aria-label="تباين عالٍ" title="تباين عالٍ"><ContrastIcon/></button>
        </div>
      </div>
    </header>
  )
}
