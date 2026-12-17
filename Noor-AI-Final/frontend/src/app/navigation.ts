export const navigationItems = [
  { path: '/', label: 'الرئيسية' },
  { path: '/sign-to-text', label: 'الإشارة إلى نص' },
  { path: '/text-to-sign', label: 'النص إلى إشارات' },
  { path: '/assistant', label: 'المساعد الصوتي والبصري' },
] as const

export type AppPath = (typeof navigationItems)[number]['path']
