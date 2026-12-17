import type { ReactNode } from 'react'
import { Link } from 'react-router'
import type { AppPath } from '../app/navigation'

type FeatureCardProps = { title: string; description: string; path: Exclude<AppPath, '/'>; icon: ReactNode; amber?: boolean }

export function FeatureCard({ title, description, path, icon, amber = false }: FeatureCardProps) {
  return (
    <article className="feature-card">
      <span className={'feature-icon' + (amber ? ' feature-icon--amber' : '')}>{icon}</span>
      <h3>{title}</h3>
      <p>{description}</p>
      <Link className="feature-link" to={path} aria-label={`استكشف ${title}`}>ابدأ<span aria-hidden="true">&nbsp;←</span></Link>
    </article>
  )
}
