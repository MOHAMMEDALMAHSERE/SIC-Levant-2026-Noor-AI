import type { ReactNode } from 'react'

type StatusMessageProps = {
  title: string
  children: ReactNode
  tone?: 'info' | 'success' | 'warning' | 'error'
  /** Static guidance is not a live announcement. Opt in for future changing results. */
  announcement?: 'off' | 'polite' | 'assertive'
}

export function StatusMessage({ title, children, tone = 'info', announcement = 'off' }: StatusMessageProps) {
  return (
    <div className={`status-message status-message--${tone}`}
      role={announcement === 'assertive' ? 'alert' : announcement === 'polite' ? 'status' : undefined}
      aria-atomic={announcement === 'off' ? undefined : true}>
      <p className="status-title">{title}</p>
      <div>{children}</div>
    </div>
  )
}
