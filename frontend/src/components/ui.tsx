import type { ReactNode } from 'react'
import { AlertCircle, ArrowDownRight, LoaderCircle } from 'lucide-react'

export function Heading({ kicker, title, description }: { kicker: string; title: string; description: string }) {
  return <header className="page-heading"><div className="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></header>
}

export function SectionTitle({ kicker, title, children }: { kicker: string; title: string; children?: ReactNode }) {
  return <div className="section-title"><p className="eyebrow">{kicker}</p><h2>{title}</h2>{children}</div>
}

export function State({ title, children, error = false }: { title: string; children?: ReactNode; error?: boolean }) {
  const Icon = error ? AlertCircle : ArrowDownRight
  return <div className={`state ${error ? 'error' : ''}`} role={error ? 'alert' : undefined}>
    <Icon aria-hidden size={23}/><div><h3>{title}</h3>{children && <div>{children}</div>}</div>
  </div>
}

export function Loading({ text = 'Loading research data…' }: { text?: string }) {
  return <p className="loading" role="status"><LoaderCircle size={18} aria-hidden/>{text}</p>
}
