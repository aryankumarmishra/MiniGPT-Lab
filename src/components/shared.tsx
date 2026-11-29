import { AlertTriangle, ArrowUpRight, Clipboard, ClipboardCheck, type LucideIcon } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { Run } from '../model/types'

export const displayInt = (value: number) => new Intl.NumberFormat('en-US').format(value)
export const displayDecimal = (value: number, decimals = 2) => value.toFixed(decimals)

export function PageIntro({ icon: Icon, title, description, action }: {
  icon: LucideIcon; title: string; description: string; action?: ReactNode
}) {
  return (
    <header className="page-intro">
      <span className="page-icon"><Icon size={23} strokeWidth={1.7} aria-hidden="true" /></span>
      <div className="intro-text">
        <h1 tabIndex={-1}>{title}</h1>
        <p>{description}</p>
      </div>
      {action && <div className="intro-action">{action}</div>}
    </header>
  )
}

export function PanelTitle({ icon: Icon, title, action }: { icon: LucideIcon; title: string; action?: ReactNode }) {
  return (
    <div className="panel-heading">
      <h2><Icon size={17} strokeWidth={1.75} aria-hidden="true" /> {title}</h2>
      {action}
    </div>
  )
}

export function Notice({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return <div className="notice" role="status"><AlertTriangle size={17} aria-hidden="true" /><div>{children}</div>{action}</div>
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setError(false)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      setError(true)
    }
  }
  return (
    <span className="copy-control">
      <button type="button" className="btn btn-quiet" disabled={!text} onClick={() => void copy()}>
        {copied ? <ClipboardCheck size={15} /> : <Clipboard size={15} />}
        {copied ? 'Copied' : label}
      </button>
      {error && <span role="status" className="copy-error">Clipboard unavailable. Select the text to copy it.</span>}
    </span>
  )
}

export function CheckpointSelect({ runs, value, onChange, disabled = false, id }: {
  runs: Run[]; value: string; onChange: (id: string) => void; disabled?: boolean; id?: string
}) {
  return (
    <select id={id} className="select" aria-label={id ? undefined : 'Model checkpoint'} value={value} disabled={disabled || !runs.length} onChange={(event) => onChange(event.target.value)}>
      {!runs.length && <option value="">No checkpoints</option>}
      {runs.map((run) => <option key={run.id} value={run.id}>{run.name}</option>)}
    </select>
  )
}

export function ExternalLink({ href, children }: { href: string; children: ReactNode }) {
  return <a className="text-link" href={href} target="_blank" rel="noreferrer">{children} <ArrowUpRight size={14} aria-hidden="true" /></a>
}
