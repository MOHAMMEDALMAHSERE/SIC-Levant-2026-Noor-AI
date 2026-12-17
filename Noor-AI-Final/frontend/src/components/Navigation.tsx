import { NavLink } from 'react-router'
import { navigationItems } from '../app/navigation'

type NavigationProps = { id?: string; className?: string; onNavigate?: () => void }

export function Navigation({ id, className = '', onNavigate }: NavigationProps) {
  return (
    <nav id={id} className={className} aria-label="التنقل الرئيسي">
      <ul className="navigation-list">
        {navigationItems.map(({ path, label }) => (
          <li key={path}>
            <NavLink to={path} end={path === '/'} onClick={onNavigate}
              className={({ isActive }) => `navigation-link${isActive ? ' is-active' : ''}`}>
              {label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  )
}
