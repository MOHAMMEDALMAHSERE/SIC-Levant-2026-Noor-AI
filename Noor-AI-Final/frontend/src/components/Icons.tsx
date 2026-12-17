/** Decorative stroke icons (always aria-hidden: buttons and links carry the text). */
type IconProps = { size?: number; color?: string }
const base = (size: number, color: string) => ({ width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: color,
  strokeWidth: 2, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, 'aria-hidden': true, focusable: false })

export const SunIcon = ({ size = 28, color = '#F2B300' }: IconProps) => <svg {...base(size, color)}>
  <circle cx="12" cy="12" r="4.5"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/></svg>
export const MicIcon = ({ size = 28, color = '#0D1B2A' }: IconProps) => <svg {...base(size, color)}>
  <rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>
export const EyeIcon = ({ size = 24, color = 'currentColor' }: IconProps) => <svg {...base(size, color)}>
  <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>
export const TextIcon = ({ size = 24, color = 'currentColor' }: IconProps) => <svg {...base(size, color)}><path d="M4 6h16M4 12h10M4 18h13"/></svg>
export const CameraIcon = ({ size = 52, color = '#C8D6E3' }: IconProps) => <svg {...base(size, color)} strokeWidth={1.6}>
  <path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>
export const HandIcon = ({ size = 38, color = '#0B4F8A' }: IconProps) => <svg {...base(size, color)}>
  <path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12M11 11V4a1.5 1.5 0 0 1 3 0v7M14 11V5.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-7 7h-.5A6.5 6.5 0 0 1 4 16l-1-3a1.5 1.5 0 0 1 2.7-1.3L8 15"/></svg>
export const PlayScreenIcon = ({ size = 38, color = '#0B4F8A' }: IconProps) => <svg {...base(size, color)}>
  <rect x="3" y="4" width="18" height="13" rx="3"/><path d="M10 8.5v5l4-2.5z"/><path d="M8 21h8"/></svg>
export const ShieldIcon = ({ size = 26, color = '#0F7B4D' }: IconProps) => <svg {...base(size, color)}>
  <path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/></svg>
export const WaveIcon = ({ size = 26, color = '#0B4F8A' }: IconProps) => <svg {...base(size, color)}><path d="M4 10v4M8 7v10M12 4v16M16 7v10M20 10v4"/></svg>
export const KeyboardIcon = ({ size = 26, color = '#0B4F8A' }: IconProps) => <svg {...base(size, color)}>
  <rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h.01M11 10h.01M15 10h.01M7 14h10"/></svg>
export const InfoIcon = ({ size = 26, color = '#6B4A00' }: IconProps) => <svg {...base(size, color)}>
  <circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5h.01"/></svg>
export const ContrastIcon = ({ size = 22 }: IconProps) => <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" focusable="false">
  <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/></svg>
export const RecordDot = () => <span aria-hidden="true" style={{ inlineSize: 22, blockSize: 22, borderRadius: '50%', background: '#B3261E', display: 'inline-block' }}/>
