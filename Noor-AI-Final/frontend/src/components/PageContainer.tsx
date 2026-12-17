import type { ReactNode } from 'react'

type PageContainerProps = { title: string; description: string; children: ReactNode; eyebrow?: string }

export function PageContainer({ title, description, children, eyebrow }: PageContainerProps) {
  return (
    <div className="page-width page-content">
      <div className="page-intro">
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1 id="page-title" tabIndex={-1}>{title}</h1>
        <p className="lead">{description}</p>
      </div>
      {children}
    </div>
  )
}
