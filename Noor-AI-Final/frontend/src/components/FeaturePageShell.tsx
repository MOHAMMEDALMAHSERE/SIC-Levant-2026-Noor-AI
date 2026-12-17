import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { PageContainer } from './PageContainer'
import { StatusMessage } from './StatusMessage'

type FeaturePageShellProps = {
  title: string
  description: string
  children: ReactNode
  boundary: string
  result: ReactNode
  /** One column: the form on top, a wide result underneath (text to sign). */
  stacked?: boolean
}

export function FeaturePageShell({ title, description, children, boundary, result, stacked = false }: FeaturePageShellProps) {
  return <PageContainer title={title} description={description}>
    <div className={'feature-workspace' + (stacked ? ' feature-workspace--stacked' : '')}>
      <section className="surface-panel" aria-labelledby="workflow-title">
        <h2 id="workflow-title">إرسال طلب</h2>{children}
      </section>
      <section className="surface-panel result-shell" aria-labelledby="result-title">
        <h2 id="result-title">النتيجة</h2>{result}
      </section>
    </div>
    <StatusMessage tone="info" title="حدود الميزة"><p>{boundary}</p></StatusMessage>
    <Link to="/" className="text-link back-link">العودة إلى الرئيسية</Link>
  </PageContainer>
}

