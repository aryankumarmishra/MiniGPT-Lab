import { Activity, ChevronDown, CircleHelp, Clock3, Cpu, Dice5, Gauge, Hash, Play, RotateCcw, SlidersHorizontal, Square, Terminal, TextCursorInput, Timer, Zap } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import type { ModelClient } from '../model/client'
import { Tokenizer } from '../model/tokenizer'
import type { GenerationStats, Run, Sampling } from '../model/types'
import { CheckpointSelect, CopyButton, displayDecimal, displayInt, Notice, PageIntro, PanelTitle } from './shared'

export const examples = [
  { label: 'Shakespeare', text: 'ROMEO:\nBut, soft! what light through yonder window breaks?' },
  { label: 'Scene opening', text: 'ACT I\n\nSCENE I. A street in Verona.\n\nEnter two Gentlemen.\n' },
  { label: 'Dialogue', text: 'KING HENRY:\nWhat news, my lord?\n\nMESSENGER:\n' },
]
export const initialPrompt = examples[0].text
const defaults: Sampling = { temperature: 0.8, topK: 40, topP: 0.95, maxTokens: 96, penalty: 1.1, seed: null }

type Slider = { field: Exclude<keyof Sampling, 'seed'>; label: string; description: string; min: number; max: number; step: number; places: number }
const sliders: Slider[] = [
  { field: 'temperature', label: 'Temperature', description: 'Higher values flatten the probability distribution.', min: 0.1, max: 2, step: 0.05, places: 2 },
  { field: 'topK', label: 'Top-k', description: 'Keep only the k highest-scoring tokens. 0 keeps all.', min: 0, max: 128, step: 1, places: 0 },
  { field: 'topP', label: 'Top-p', description: 'Keep the smallest set of tokens with this probability mass.', min: 0.05, max: 1, step: 0.01, places: 2 },
  { field: 'maxTokens', label: 'Maximum new tokens', description: 'Limit the number of tokens in the continuation.', min: 1, max: 256, step: 1, places: 0 },
  { field: 'penalty', label: 'Repetition penalty', description: 'Reduce the likelihood of recent tokens. 1 is neutral.', min: 1, max: 2, step: 0.05, places: 2 },
]

function SliderControl({ slider, value, onChange, disabled }: { slider: Slider; value: number; onChange: (value: number) => void; disabled: boolean }) {
  const { field, label, description, min, max, step, places } = slider
  return (
    <div className="slider-control">
      <div className="slider-label">
        <label htmlFor={field}>{label}</label>
        <output htmlFor={field}>{value.toFixed(places)}</output>
      </div>
      <input id={field} type="range" disabled={disabled} min={min} max={max} step={step} value={value}
        aria-describedby={field + '-tip'} style={{ '--range-fill': `${100 * (value - min) / (max - min)}%` } as React.CSSProperties}
        onChange={(event) => onChange(Number(event.target.value))} />
      <small id={field + '-tip'}>{description}</small>
    </div>
  )
}

function GenerationMetrics({ stats }: { stats: GenerationStats | null }) {
  const duration = stats ? stats.milliseconds / 1000 : 0
  const items = [
    { icon: Hash, label: 'Generated tokens', value: stats ? displayInt(stats.tokens) : '—', unit: '' },
    { icon: Gauge, label: 'Throughput', value: stats && duration >= 0.001 ? displayDecimal(stats.tokens / duration, 1) : '—', unit: 'tok/s' },
    { icon: Zap, label: 'First token', value: stats?.firstToken != null ? String(Math.round(stats.firstToken)) : '—', unit: 'ms' },
    { icon: Timer, label: 'Elapsed time', value: stats ? displayDecimal(duration, 2) : '—', unit: 's' },
  ]
  return (
    <section className="metrics-panel" aria-label="Generation performance">
      {items.map(({ icon: Icon, label, value, unit }) => (
        <div className="generation-metric" key={label}>
          <span><Icon size={14} aria-hidden="true" /> {label}</span>
          <strong>{value} {value !== '—' && unit && <small>{unit}</small>}</strong>
        </div>
      ))}
    </section>
  )
}

interface Props {
  client: ModelClient
  runs: Run[]
  run: Run | undefined
  ready: boolean
  onSelect: (id: string) => void
}

export function Playground({ client, runs, run, ready, onSelect }: Props) {
  const [prompt, setPrompt] = useState(initialPrompt)
  const [settings, setSettings] = useState(defaults)
  const [result, setResult] = useState('')
  const [stats, setStats] = useState<GenerationStats | null>(null)
  const [phase, setPhase] = useState<'idle' | 'running' | 'stopping' | 'stopped' | 'done' | 'error'>('idle')
  const [error, setError] = useState('')
  const [parameterOpen, setParameterOpen] = useState(false)
  const operation = useRef<{ stop: () => void } | null>(null)
  const active = phase === 'running' || phase === 'stopping'
  const available = !active && ready && !!run && prompt.trim().length > 0
  const promptTokens = useMemo(() => run ? new Tokenizer(run.tokenizer).encode(prompt).ids.length : 0, [prompt, run])
  const topKLIMIT = Math.min(128, run?.vocabSize ?? 128)

  useEffect(() => () => operation.current?.stop(), [])

  function update<K extends keyof Sampling>(field: K, value: Sampling[K]) {
    setSettings((previous) => ({ ...previous, [field]: value }))
  }

  function reset() {
    setPrompt(initialPrompt)
    setStats(null)
    setResult('')
    setPhase('idle')
    setError('')
  }

  async function generate(event?: FormEvent) {
    event?.preventDefault()
    if (!available || !run || operation.current) return
    setResult('')
    setStats(null)
    setError('')
    setPhase('running')
    const request = client.generate(run, prompt, { ...settings, topK: Math.min(settings.topK, topKLIMIT) }, (text, measurements) => {
      setResult((previous) => previous + text)
      setStats(measurements)
    })
    operation.current = request
    try {
      const completion = await request.complete
      setStats(completion.stats)
      setPhase(completion.stopped ? 'stopped' : 'done')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Generation failed.')
      setPhase('error')
    } finally {
      operation.current = null
    }
  }

  function stop() {
    if (!operation.current) return
    setPhase('stopping')
    operation.current.stop()
  }

  function keyDown(event: KeyboardEvent<HTMLFormElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void generate()
    }
  }

  const phaseLabel = { idle: 'Idle', running: 'Generating', stopping: 'Stopping', stopped: 'Stopped', done: 'Complete', error: 'Failed' }[phase]

  return (
    <>
      <PageIntro icon={Terminal} title="Model playground" description="Run a trained miniature transformer and tune its sampling in real time."
        action={<a className="btn btn-secondary" href="#/documentation"><CircleHelp size={16} /> Playground guide</a>} />
      <div className="workspace-grid">
        <form className="panel prompt-panel" onSubmit={(event) => void generate(event)} onKeyDown={keyDown}>
          <PanelTitle icon={TextCursorInput} title="Prompt" action={<span className="panel-meta">{run ? `${displayInt(promptTokens)} tokens` : 'Text input'}</span>} />
          <div className="prompt-content">
            <label htmlFor="prompt" className="sr-only">Prompt text</label>
            <textarea className="editor prompt-input" id="prompt" spellCheck={false} rows={4} maxLength={12000}
              placeholder="Enter text to continue…" value={prompt} onChange={(event) => setPrompt(event.target.value)} disabled={active}
              aria-describedby={promptTokens > (run?.context ?? Infinity) ? 'prompt-window' : undefined} />
            {run && promptTokens > run.context && <p className="subtle-text prompt-window" id="prompt-window">Generation starts with the last {run.context} tokens.</p>}
            <div className="examples">
              <span>Examples</span>
              {examples.map(({ label, text }) => (
                <button className="btn btn-example" type="button" key={label} disabled={active}
                  aria-pressed={prompt === text} onClick={() => setPrompt(text)}>{label}</button>
              ))}
            </div>
          </div>
          <div className="prompt-actions">
            <div className="action-buttons">
              <button className="btn btn-primary" type="submit" disabled={!available}><Play size={16} fill="currentColor" /> Generate</button>
              <button className="btn btn-secondary" type="button" disabled={phase !== 'running'} onClick={stop}><Square size={15} /> Stop</button>
              <button className="btn btn-quiet" type="button" disabled={active} onClick={reset}><RotateCcw size={15} /> Reset</button>
            </div>
            <span className="shortcut"><kbd>Ctrl</kbd><kbd>↵</kbd></span>
          </div>
        </form>

        <section className={`panel parameters-panel ${parameterOpen ? 'parameters-open' : ''}`} aria-label="Generation parameters">
          <div className="desktop-parameter-title">
            <PanelTitle icon={SlidersHorizontal} title="Parameters"
              action={<button className="btn btn-icon" type="button" title="Reset parameters" aria-label="Reset parameters" disabled={active} onClick={() => setSettings(defaults)}><RotateCcw size={15} /></button>} />
          </div>
          <button type="button" className="mobile-parameters" aria-expanded={parameterOpen} aria-controls="parameters-content" onClick={() => setParameterOpen((open) => !open)}>
            <span><SlidersHorizontal size={17} /> Parameters</span><ChevronDown size={17} />
          </button>
          <div className="parameters-content" id="parameters-content">
            <div className="checkpoint-section">
              <label className="field-label" htmlFor="checkpoint"><Cpu size={15} /> Model checkpoint</label>
              <CheckpointSelect id="checkpoint" runs={runs} value={run?.id ?? ''} disabled={active} onChange={onSelect} />
              {run && <div className="checkpoint-detail"><span>{displayInt(run.parameterCount)} params</span><span aria-hidden="true">·</span><span>{run.context} context</span></div>}
            </div>
            <div className="sampling-section">
              <h3><Activity size={14} /> Sampling</h3>
              {sliders.map((slider) => {
                const spec = slider.field === 'topK' ? { ...slider, max: topKLIMIT } : slider
                return <SliderControl key={spec.field} slider={spec} value={Math.min(settings[spec.field], spec.max)} disabled={active}
                  onChange={(value) => update(spec.field, value)} />
              })}
              <div className="seed-control">
                <label htmlFor="random-seed">Random seed</label>
                <div className="seed-row">
                  <input type="number" className="input mono" id="random-seed" min={0} max={4294967295} step={1} disabled={active}
                    value={settings.seed ?? ''} placeholder="Random" aria-describedby="seed-tip"
                    onChange={(event) => update('seed', event.target.value === '' ? null : Math.min(4294967295, Math.max(0, Math.trunc(event.target.valueAsNumber || 0))))} />
                  <button type="button" className="btn btn-secondary btn-icon" aria-label="Choose a random seed" title="Choose a random seed" disabled={active}
                    onClick={() => update('seed', crypto.getRandomValues(new Uint32Array(1))[0])}><Dice5 size={16} /></button>
                </div>
                <small id="seed-tip">Use a fixed seed to repeat a run.</small>
              </div>
              <button className="btn btn-quiet mobile-parameter-reset" type="button" disabled={active} onClick={() => setSettings(defaults)}><RotateCcw size={15} /> Reset parameters</button>
            </div>
          </div>
        </section>

        <section className="panel output-panel" aria-label="Generated output">
          <PanelTitle icon={Terminal} title="Output" action={<div className="output-actions">
            <span className={`output-status ${active ? 'is-active' : ''}`} role="status"><i aria-hidden="true" />{phaseLabel}</span>
            <CopyButton text={result} label="Copy" />
          </div>} />
          {error && <div className="output-error"><Notice>{error}</Notice></div>}
          {result || active ? (
            <pre className="output-text" tabIndex={0} aria-label="Generated text">{result || 'Waiting for the first token…'}{active && <span className="typing-cursor" aria-hidden="true" />}</pre>
          ) : (
            <div className="empty-output">
              <div className="terminal-mark"><Terminal size={24} strokeWidth={1.65} aria-hidden="true" /></div>
              <strong>{phase === 'stopped' ? 'Generation stopped' : 'No output yet'}</strong>
              <p>Generate a continuation to see the model’s output here.</p>
            </div>
          )}
          {stats && <div className="output-foot"><span>Used seed <code>{stats.seed}</code></span><span><Clock3 size={13} /> Measured on this device</span></div>}
        </section>
        <GenerationMetrics stats={stats} />
      </div>
    </>
  )
}
