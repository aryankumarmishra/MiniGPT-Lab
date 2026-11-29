import { Box, ChevronRight, Cpu, GitFork, Menu, PanelLeftClose, PanelLeftOpen, X } from 'lucide-react'
import { useRef, useState, type ReactNode } from 'react'
import { repository, routes, type Route } from '../navigation'

type Status = 'loading' | 'ready' | 'error' | 'offline'
const statusLabel: Record<Status, string> = {
  loading: 'Loading model', ready: 'Model available', error: 'Model unavailable', offline: 'Offline',
}

export function Shell({ route, status, children }: { route: Route; status: Status; children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('minigpt-sidebar') === 'collapsed')
  const dialog = useRef<HTMLDialogElement>(null)
  const active = routes.find((item) => item.id === route)

  function toggle() {
    setCollapsed((value) => {
      localStorage.setItem('minigpt-sidebar', value ? 'expanded' : 'collapsed')
      return !value
    })
  }

  function navigation(compact: boolean) {
    const groups = [routes.slice(0, 3), routes.slice(3, 6), routes.slice(6)]
    const labels = ['Workspace', 'Research', 'Resources']
    return (
      <nav className="side-navigation" aria-label="Main navigation">
        {groups.map((group, index) => (
          <div className="nav-group" key={labels[index]}>
            {compact ? <hr /> : <div className="nav-label">{labels[index]}</div>}
            {group.map(({ id, label, icon: Icon }) => (
              <a href={`#/${id}`} key={id} className="nav-link" aria-current={route === id ? 'page' : undefined}
                title={compact ? label : undefined} aria-label={compact ? label : undefined}>
                <Icon size={17} strokeWidth={1.75} aria-hidden="true" />
                {!compact && <span>{label}</span>}
              </a>
            ))}
          </div>
        ))}
      </nav>
    )
  }

  function brand(compact: boolean) {
    return (
      <a className="brand" href="#/overview" aria-label={compact ? "minigpt. Research workspace" : undefined}>
        <span className="brand-mark"><Box size={22} strokeWidth={1.7} aria-hidden="true" /></span>
        {!compact && <span>minigpt<span className="brand-dot">.</span><small>Research workspace</small></span>}
      </a>
    )
  }

  function runtime(compact: boolean) {
    return (
      <div className="sidebar-footer" title="Inference runs on this device">
        <div className="runtime-icon"><Cpu size={17} strokeWidth={1.7} aria-hidden="true" /></div>
        {!compact && <div><strong>Local runtime</strong><span>Browser CPU</span></div>}
      </div>
    )
  }

  return (
    <div className={collapsed ? 'app-shell rail-collapsed' : 'app-shell'}>
      <a href="#main-content" className="skip-link" onClick={(event) => {
        event.preventDefault()
        document.getElementById('main-content')?.focus()
      }}>Skip to content</a>
      <aside className="desktop-sidebar">
        <div className="brand-line">{brand(collapsed)}</div>
        {navigation(collapsed)}
        {runtime(collapsed)}
      </aside>
      <dialog className="mobile-drawer" aria-label="Navigation" ref={dialog} onClick={(event) => {
        if (event.target === event.currentTarget) event.currentTarget.close()
      }}>
        <div className="drawer-content">
          <div className="brand-line">{brand(false)}
            <button className="btn btn-icon" type="button" aria-label="Close navigation" onClick={() => dialog.current?.close()}><X size={20} /></button>
          </div>
          <div className="drawer-navigation" onClick={(event) => {
            if (event.target instanceof Element && event.target.closest('a')) dialog.current?.close()
          }}>{navigation(false)}</div>
          {runtime(false)}
        </div>
      </dialog>
      <div className="app-column">
        <header className="topbar">
          <div className="topbar-left">
            <button type="button" className="btn btn-icon desktop-toggle" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={toggle}>
              {collapsed ? <PanelLeftOpen size={19} /> : <PanelLeftClose size={19} />}
            </button>
            <button type="button" className="btn btn-icon mobile-toggle" aria-label="Open navigation" onClick={() => dialog.current?.showModal()}><Menu size={22} /></button>
            <span className="topbar-divider" />
            <nav className="breadcrumb" aria-label="Breadcrumb">
              <a href="#/overview">Lab</a><ChevronRight size={14} aria-hidden="true" /><span aria-current="page">{active?.label}</span>
            </nav>
          </div>
          <div className="topbar-right">
            <span className={`model-status model-status-${status}`} role="status"><i aria-hidden="true" />{statusLabel[status]}</span>
            <span className="topbar-divider repo-divider" />
            {repository
              ? <a className="btn btn-quiet github-link" href={repository} target="_blank" rel="noreferrer" aria-label="GitHub repository"><GitFork size={17} /> <span>GitHub</span></a>
              : <a className="btn btn-quiet github-link" href="#/documentation" aria-label="Source and repository information" title="Source and repository information"><GitFork size={17} /> <span>Source</span></a>}
          </div>
        </header>
        <main id="main-content" className="main-content" tabIndex={-1}>{children}</main>
      </div>
    </div>
  )
}
