import type { ComponentPropsWithRef, ReactNode } from 'react'

type ButtonProps = ComponentPropsWithRef<'button'> & {
  variant?: 'primary' | 'outline' | 'accent' | 'dark'
  children: ReactNode
}

export function Button({ variant = 'primary', type = 'button', className = '', children, ...props }: ButtonProps) {
  return <button {...props} type={type} className={`button button--${variant} ${className}`}>{children}</button>
}
