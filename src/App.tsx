import { motion, useReducedMotion } from 'framer-motion'
import { lazy, Suspense, useEffect, useState } from 'react'
import { Architecture } from './components/Architecture'
import { Playground } from './components/Playground'
import { About, Documentation, Overview } from './components/Resources'
import { Notice } from './components/shared'
import { Shell } from './components/Shell'
import { TokenizerPage } from './components/TokenizerPage'
import { ModelClient } from './model/client'
import type { Manifest, Run } from './model/types'
import { currentRoute, routes } from './navigation'

const Training = lazy(() => import('./components/Experiments').then((module) => ({ default: module.Training })))
const Evaluation = lazy(() => import('./components/Experiments').then((module) => ({ default: module.Evaluation })))

type Load = { run: string; ready: boolean; error: string }
const emptyRuns: Run[] = []

function validateManifest(value: unknown): Manifest {
  const manifest = value as Manifest
  if (manifest?.version !== 1 || !Array.isArray(manifest.runs) || !manifest.runs.length ||
      manifest.runs.some((run) => !run.id || !run.checkpoint || !run.tokenizer || !Array.isArray(run.metrics))) {
    throw new Error('The model manifest is missing or invalid.')
  }
  return manifest
}

export default function App() {
  const [route, setRoute] = useState(currentRoute)
  const [client] = useState(() => new ModelClient())
  const [manifest, setManifest] = useState<Manifest | null>(null)
  const [manifestError, setManifestError] = useState('')
  const [selectedId, setSelectedId] = useState('bpe')
  const [loading, setLoading] = useState<Load | null>(null)
  const [online, setOnline] = useState(navigator.onLine)
  const [revision, setRevision] = useState(0)
  const reduced = useReducedMotion()
  const runs = manifest?.runs ?? emptyRuns
  const run = runs.find((entry) => entry.id === selectedId) ?? runs[0]
  const currentLoad = loading?.run === run?.id ? loading : null
  const error = manifestError || currentLoad?.error
  const ready = currentLoad?.ready === true

  useEffect(() => {
    const updateRoute = () => setRoute(currentRoute())
    const updateNetwork = () => setOnline(navigator.onLine)
    window.addEventListener('hashchange', updateRoute)
    window.addEventListener('online', updateNetwork)
    window.addEventListener('offline', updateNetwork)
    return () => {
      window.removeEventListener('hashchange', updateRoute)
      window.removeEventListener('online', updateNetwork)
      window.removeEventListener('offline', updateNetwork)
      client.dispose()
    }
  }, [client])

  useEffect(() => {
    document.title = `${routes.find((entry) => entry.id === route)?.label} · MiniGPT Lab`
    window.scrollTo(0, 0)
  }, [route])

  useEffect(() => {
    const controller = new AbortController()
    const url = new URL('checkpoints/manifest.json', document.baseURI)
    void fetch(url, { signal: controller.signal }).then(async (response) => {
      if (!response.ok) throw new Error(`Model information could not load (${response.status}).`)
      const value = validateManifest(await response.json())
      if (!controller.signal.aborted) {
        setManifest(value)
        setManifestError('')
      }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setManifestError(reason instanceof Error ? reason.message : 'Model information could not load.')
    })
    return () => controller.abort()
  }, [revision])

  useEffect(() => {
    if (!run) return
    let active = true
    void client.load(run).then(() => {
      if (active) setLoading({ run: run.id, ready: true, error: '' })
    }, (reason: unknown) => {
      if (active) setLoading({ run: run.id, ready: false, error: reason instanceof Error ? reason.message : 'The checkpoint could not load.' })
    })
    return () => { active = false }
  }, [run, revision, client])

  function selectRun(id: string) {
    if (id !== selectedId) {
      setLoading(null)
      setSelectedId(id)
    }
  }

  function retry() {
    setManifestError('')
    setLoading(null)
    setRevision((value) => value + 1)
  }

  const status = !online ? 'offline' : error ? 'error' : ready ? 'ready' : 'loading'
  return (
    <Shell route={route} status={status}>
      <div className="content-wrap">
        {!online && <Notice>{ready ? 'Offline. The loaded model is available on this device.' : 'Offline. Reconnect to load a checkpoint.'}</Notice>}
        {error && <Notice action={<button type="button" className="btn btn-secondary" onClick={retry}>Retry</button>}>{error}</Notice>}
        <div hidden={route !== 'playground'} className="page-stack">
          <Playground client={client} run={run} runs={runs} ready={ready} onSelect={selectRun} />
        </div>
        {route !== 'playground' && <motion.div key={route} className="page-stack"
          initial={reduced ? false : { opacity: 0.6, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : 0.18 }}>
          {route === 'overview' && <Overview manifest={manifest} run={run} />}
          {route === 'tokenizer' && <TokenizerPage runs={runs} />}
          {route === 'architecture' && <Architecture client={client} runs={runs} run={run} onSelect={selectRun} />}
          {(route === 'training' || route === 'evaluation') && <Suspense fallback={<Notice>Loading experiment data…</Notice>}>
            {route === 'training' ? <Training runs={runs} run={run} onSelect={selectRun} /> : <Evaluation runs={runs} />}
          </Suspense>}
          {route === 'documentation' && <Documentation />}
          {route === 'about' && <About manifest={manifest} />}
        </motion.div>}
      </div>
    </Shell>
  )
}
