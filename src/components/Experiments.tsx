import { Activity, FileDown, FlaskConical, Gauge, Layers3 } from 'lucide-react'
import { useState } from 'react'
import { useReducedMotion } from 'framer-motion'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { MetricPoint, Run } from '../model/types'
import { CheckpointSelect, displayDecimal, displayInt, Notice, PageIntro, PanelTitle } from './shared'

const chartModes = [
  { id: 'loss', label: 'Loss' },
  { id: 'perplexity', label: 'Perplexity' },
  { id: 'learningRate', label: 'Learning rate' },
  { id: 'tokensPerSecond', label: 'Throughput' },
] as const

type ChartMode = (typeof chartModes)[number]['id']
type Series = { key: keyof MetricPoint; name: string; color: string; dash?: string }
const series: Record<ChartMode, Series[]> = {
  loss: [
    { key: 'trainLoss', name: 'Training loss', color: 'var(--accent)' },
    { key: 'valLoss', name: 'Validation loss', color: 'var(--platinum)', dash: '5 5' },
  ],
  perplexity: [{ key: 'perplexity', name: 'Validation perplexity', color: 'var(--platinum)' }],
  learningRate: [{ key: 'learningRate', name: 'Learning rate', color: 'var(--accent)' }],
  tokensPerSecond: [{ key: 'tokensPerSecond', name: 'Training tokens/s', color: 'var(--accent)' }],
}

function RunChart({ run }: { run: Run }) {
  const [mode, setMode] = useState<ChartMode>('loss')
  const reducedMotion = useReducedMotion()
  const format = (value: number) => mode === 'learningRate' ? value.toExponential(2) : mode === 'tokensPerSecond' ? displayInt(Math.round(value)) : displayDecimal(value)
  const label = chartModes.find(({ id }) => id === mode)?.label
  return (
    <section className="panel">
      <PanelTitle icon={Activity} title="Training curves" action={
        <div className="segmented chart-tabs" role="group" aria-label="Training chart metric">
          {chartModes.map(({ id, label }) => <button type="button" aria-pressed={mode === id} key={id} onClick={() => setMode(id)}>{label}</button>)}
        </div>
      } />
      <div className="chart-area">
        <span className="chart-label">{label}{mode === 'loss' ? ' (nats/token)' : mode === 'tokensPerSecond' ? ' (tokens/s)' : ''}</span>
        <ResponsiveContainer width="100%" height={284} minWidth={0}>
          <LineChart data={run.metrics} margin={{ top: 8, right: 16, left: 4, bottom: 8 }} accessibilityLayer>
            <CartesianGrid stroke="var(--line)" vertical={false} strokeDasharray="3 4" />
            <XAxis dataKey="step" type="number" domain={['dataMin', 'dataMax']} stroke="var(--muted)" tickLine={false} tickMargin={8}
              tick={{ fontSize: 11, fontFamily: 'var(--font-code)' }} tickFormatter={(step: number) => displayInt(step)} minTickGap={20} />
            <YAxis tick={{ fontSize: 11, fontFamily: 'var(--font-code)' }} width={mode === 'learningRate' ? 76 : 50}
              domain={['auto', 'auto']} stroke="var(--muted)" tickLine={false} tickFormatter={format} />
            <Tooltip labelFormatter={(step) => `Step ${step}`} formatter={(value) => typeof value === 'number' ? format(value) : '—'}
              cursor={{ stroke: 'var(--line-strong)', strokeDasharray: '4 4' }} contentStyle={{ background: 'var(--oxford)', border: '1px solid var(--line-strong)', color: 'var(--white)', borderRadius: 6, fontSize: 13 }}
              labelStyle={{ color: 'var(--white)' }} />
            <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
            {series[mode].map(({ key, name, color, dash }) =>
              <Line key={key} dataKey={key} name={name} type="linear" stroke={color} strokeWidth={2} strokeDasharray={dash}
                dot={false} activeDot={{ r: 4, stroke: 'var(--black)', strokeWidth: 1 }}
                isAnimationActive={!reducedMotion} animationDuration={200} />)}
          </LineChart>
        </ResponsiveContainer>
        <p className="chart-axis-title">Training step</p>
      </div>
      <details className="disclosure training-values">
        <summary>Recorded metric values</summary>
        <div className="table-scroll" tabIndex={0} aria-label="Recorded metrics by training step">
          <table>
            <thead><tr><th scope="col">Step</th><th scope="col">Train loss</th><th scope="col">Validation loss</th><th scope="col">Perplexity</th><th scope="col">Learning rate</th><th scope="col">Tokens/s</th></tr></thead>
            <tbody>{run.metrics.map((point) => <tr key={point.step}>
              <th className="mono" scope="row">{displayInt(point.step)}</th>
              <td className="mono">{point.trainLoss.toFixed(4)}</td><td className="mono">{point.valLoss.toFixed(4)}</td><td className="mono">{point.perplexity.toFixed(2)}</td>
              <td className="mono">{point.learningRate.toExponential(3)}</td>
              <td className="mono">{point.tokensPerSecond === null ? '—' : displayInt(Math.round(point.tokensPerSecond))}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>
    </section>
  )
}

export function Training({ runs, run, onSelect }: { runs: Run[]; run?: Run; onSelect: (id: string) => void }) {
  const final = run?.metrics.at(-1)
  const checkpointURL = run ? new URL(`checkpoints/${run.checkpoint}`, document.baseURI).href : ''
  return <>
    <PageIntro icon={Activity} title="Training runs" description="Compare recorded training curves and inspect checkpoint metadata."
      action={<CheckpointSelect runs={runs} value={run?.id ?? ''} onChange={onSelect} />} />
    {!run || !final ? <Notice>No recorded training runs are available.</Notice> : <>
      <section className="metrics-panel experiment-metrics" aria-label="Final recorded training metrics">
        {[
          ['Training loss', final.trainLoss.toFixed(3)], ['Validation loss', final.valLoss.toFixed(3)], ['Validation perplexity', final.perplexity.toFixed(2)],
          ['Training throughput', final.tokensPerSecond === null ? '—' : `${displayInt(Math.round(final.tokensPerSecond))} tok/s`], ['Model parameters', displayInt(run.parameterCount)],
        ].map(([label, value]) => <div className="generation-metric" key={label}><span>{label}</span><strong>{value}</strong></div>)}
      </section>
      <RunChart run={run} />
      <div className="content-grid">
        <section className="panel">
          <PanelTitle icon={Gauge} title="Training progress" action={<span className="panel-meta">{final.step === run.steps ? 'Complete' : 'In progress'}</span>} />
          <div className="panel-body stack">
            <div className="split-line"><span>Optimizer updates</span><code>{displayInt(final.step)} / {displayInt(run.steps)}</code></div>
            <progress aria-label="Training progress" value={final.step} max={run.steps} />
            <dl className="facts"><div><dt>Batch size</dt><dd>{run.batchSize}</dd></div><div><dt>Final learning rate</dt><dd>{final.learningRate.toExponential(3)}</dd></div>
              <div><dt>Training wall time</dt><dd>{run.trainSeconds.toFixed(2)} s</dd></div></dl>
          </div>
        </section>
        <section className="panel">
          <PanelTitle icon={Layers3} title="Checkpoint"
            action={<a className="btn btn-quiet" href={checkpointURL} download><FileDown size={15} /> Weights</a>} />
          <div className="panel-body">
            <dl className="facts">
              <div><dt>Artifact</dt><dd>{run.checkpoint}</dd></div><div><dt>Storage</dt><dd>{(run.bytes / 1024).toFixed(1)} KiB · Float32</dd></div>
              <div><dt>Training seed</dt><dd>{run.seed}</dd></div><div><dt>SHA-256</dt><dd className="checksum">{run.sha256}</dd></div>
            </dl>
          </div>
        </section>
      </div>

      <section className="panel">
        <PanelTitle icon={Layers3} title="Experiment comparison" />
        <div className="table-scroll" tabIndex={0} aria-label="Experiment comparison">
          <table className="experiment-table">
            <thead><tr><th scope="col">Experiment</th><th scope="col">Parameters</th><th scope="col">Steps</th><th scope="col">Train loss</th><th scope="col">Val. loss</th><th scope="col">Val. perplexity</th><th scope="col">Final learning rate</th></tr></thead>
            <tbody>{runs.map((candidate) => {
              const point = candidate.metrics.at(-1)
              return <tr key={candidate.id} data-selected={candidate.id === run.id}>
                <th scope="row"><button className="table-link" aria-pressed={candidate.id === run.id} type="button" onClick={() => onSelect(candidate.id)}>{candidate.name}</button></th>
                <td className="mono">{displayInt(candidate.parameterCount)}</td><td className="mono">{point ? displayInt(point.step) : '—'}</td>
                <td className="mono">{point ? point.trainLoss.toFixed(3) : '—'}</td><td className="mono">{point ? point.valLoss.toFixed(3) : '—'}</td>
                <td className="mono">{point ? point.perplexity.toFixed(2) : '—'}</td><td className="mono">{point ? point.learningRate.toExponential(3) : '—'}</td>
              </tr>
            })}</tbody>
          </table>
        </div>
      </section>
    </>}
  </>
}

export function Evaluation({ runs }: { runs: Run[] }) {
  return <>
    <PageIntro icon={FlaskConical} title="Evaluation" description="Inspect final checkpoint performance on held-out Shakespeare text." />
    {runs.length ? <section className="panel">
      <PanelTitle icon={FlaskConical} title="Held-out results" />
      <div className="table-scroll" tabIndex={0} aria-label="Held-out evaluation results">
        <table className="experiment-table">
          <thead><tr><th scope="col">Checkpoint</th><th scope="col">Tokenizer</th><th scope="col">Target tokens</th><th scope="col">Cross-entropy</th><th scope="col">Perplexity</th></tr></thead>
          <tbody>{runs.map((run) => <tr key={run.id}><th scope="row">{run.name}</th>
            <td>{run.kind === 'bpe' ? 'Byte-pair' : 'Character'}</td><td className="mono">{displayInt(run.evaluation.tokens)}</td>
            <td className="mono">{run.evaluation.loss.toFixed(4)}</td><td className="mono">{run.evaluation.perplexity.toFixed(3)}</td></tr>)}</tbody>
        </table>
      </div>
    </section> : <Notice>No held-out evaluation records are available.</Notice>}
    <section className="panel">
      <PanelTitle icon={FlaskConical} title="Evaluation protocol" />
      <div className="panel-body prose">
        <p>The corpus was split chronologically before fitting either tokenizer. The first 90% was used for training. Final evaluation used every predicted token in the held-out 10%, with positions reset for each context window.</p>
        <p>Cross-entropy is reported in nats per token. Perplexity is the exponential of cross-entropy. BPE and character tokenizers use different units, so their raw perplexities should be interpreted within their own tokenization schemes.</p>
        <p>Training curves use fixed sampled batches from each split. The held-out results above aggregate the full validation split.</p>
      </div>
    </section>
  </>
}
