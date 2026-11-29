import { Activity, BookOpen, Boxes, FlaskConical, Info, LayoutGrid, ScanText, Terminal } from 'lucide-react'

export const routes = [
  { id: 'overview', label: 'Overview', icon: LayoutGrid },
  { id: 'playground', label: 'Playground', icon: Terminal },
  { id: 'tokenizer', label: 'Tokenizer', icon: ScanText },
  { id: 'architecture', label: 'Architecture', icon: Boxes },
  { id: 'training', label: 'Training Runs', icon: Activity },
  { id: 'evaluation', label: 'Evaluation', icon: FlaskConical },
  { id: 'documentation', label: 'Documentation', icon: BookOpen },
  { id: 'about', label: 'About', icon: Info },
] as const

export type Route = (typeof routes)[number]['id']

export function currentRoute(): Route {
  const route = window.location.hash.replace(/^#\/?/, '').split(/[?/]/)[0]
  return routes.find((item) => item.id === route)?.id ?? 'playground'
}

export const repository = import.meta.env.VITE_REPOSITORY_URL || 'https://github.com/aryankumarmishra/MiniGPT-Lab'
