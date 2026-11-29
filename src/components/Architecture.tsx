import { ArrowDown, Boxes, GitFork, Network, ScanLine } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import type { ModelClient } from '../model/client'
import { Tokenizer, visibleToken } from '../model/tokenizer'
import type { Inspection, Run } from '../model/types'
import { initialPrompt } from './Playground'
import { CheckpointSelect, Notice, PageIntro, PanelTitle } from './shared'

const nodes = [
  { id: 'tokens', title: 'Input tokens', note: 'The checkpoint tokenizer converts the prompt to integer IDs. The browser uses the last context window.' },
  { id: 'token', title: 'Token embeddings', note: 'Each token ID looks up a learned vector in the embedding table.' },
  { id: 'position', title: 'Positional embeddings', note: 'A learned position vector is added to the token embedding at each position in the context window.' },
  { id: 'attentionNorm', title: 'Layer norm', note: 'Pre-normalization scales each position across embedding channels before the query, key and value projections.' },
  { id: 'q', title: 'Query', note: 'Query vectors represent the information each position can retrieve.' },
  { id: 'k', title: 'Key', note: 'Key vectors are compared with queries to produce attention scores.' },
  { id: 'v', title: 'Value', note: 'Attention weights are used to compute a weighted sum of the value vectors.' },
  { id: 'causal', title: 'Causal self-attention', note: 'Each query scores visible keys with a scaled dot product. Softmax normalizes the allowed scores. Future positions receive zero weight.' },
  { id: 'heads', title: 'Multi-head output', note: 'Independent head outputs are concatenated and projected back to the embedding width.' },
  { id: 'attentionResidual', title: 'Residual addition', note: 'The attention projection is added to the block’s original input.' },
  { id: 'ffNorm', title: 'Layer norm', note: 'The attention residual is normalized again before the feed-forward network.' },
  { id: 'mlp', title: 'Feed-forward network', note: 'A linear layer expands the width fourfold. GELU is applied before projecting back to the original width.' },
  { id: 'mlpResidual', title: 'Residual addition', note: 'The feed-forward output is added to its residual stream, then passed to the next transformer block.' },
  { id: 'final', title: 'Final layer norm', note: 'The final block output is normalized before projection into vocabulary space.' },
  { id: 'prob', title: 'Output probabilities', note: 'The model reuses the token embedding weights to produce logits. Softmax converts the logits to next-token probabilities.' },
] as const

type NodeId = (typeof nodes)[number]['id']

function Diagram({ run }: { run: Run }) {
  const [selected, setSelected] = useState<NodeId>('causal')
  const active = nodes.find(({ id }) => id === selected)!
  const dimensions: Record<NodeId, string> = {
    tokens: '[T]', token: `[T, ${run.width}]`, position: `[T, ${run.width}]`, attentionNorm: `[T, ${run.width}]`,
    q: `[${run.heads}, T, ${run.width / run.heads}]`, k: `[${run.heads}, T, ${run.width / run.heads}]`, v: `[${run.heads}, T, ${run.width / run.heads}]`,
    causal: `[${run.heads}, T, T]`, heads: `[T, ${run.width}]`, attentionResidual: `[T, ${run.width}]`,
    ffNorm: `[T, ${run.width}]`, mlp: `[T, ${run.width * 4}] → [T, ${run.width}]`, mlpResidual: `[T, ${run.width}]`,
    final: `[T, ${run.width}]`, prob: `[T, ${run.vocabSize}]`,
  }
  const group = (ids: NodeId[]) => <div className="diagram-row">{ids.map((id) => (
    <button type="button" key={id} className="diagram-node" aria-pressed={selected === id} onClick={() => setSelected(id)}>{nodes.find((node) => node.id === id)?.title}</button>
  ))}</div>
  const arrow = <ArrowDown size={15} className="diagram-arrow" aria-hidden="true" />
  return (
    <section className="panel">
      <PanelTitle icon={Network} title="Transformer data flow" action={<span className="panel-meta">{run.layers} layers · {run.heads} heads</span>} />
      <div className="diagram-layout">
        <div className="diagram" aria-label="Select a component to inspect its tensor shape">
          {group(['tokens'])}{arrow}{group(['token', 'position'])}{arrow}
          <div className="block-group">
            <span className="block-label">Transformer block <code>×{run.layers}</code></span>
            {group(['attentionNorm'])}{arrow}{group(['q', 'k', 'v'])}{arrow}{group(['causal'])}{arrow}
            {group(['heads'])}{arrow}{group(['attentionResidual'])}{arrow}
            {group(['ffNorm'])}{arrow}{group(['mlp'])}{arrow}{group(['mlpResidual'])}
          </div>
          {arrow}{group(['final'])}{arrow}{group(['prob'])}
        </div>
        <div className="diagram-details" aria-live="polite">
          <span className="label"><GitFork size={15} /> Selected component</span>
          <h3>{active.title}</h3>
          <code>{dimensions[selected]}</code>
          <p>{active.note}</p>
          <p className="subtle-text">T is the number of tokens in the active context, up to {run.context}.</p>
        </div>
      </div>
    </section>
  )
}

function Heatmap({ result, tokenizer }: { result: Inspection; tokenizer: Tokenizer }) {
  const words = result.ids.map((id) => visibleToken(tokenizer.piece(id)))
  return <>
    {result.omitted > 0 && <p className="subtle-text">Showing the active context. {result.omitted} earlier tokens were omitted.</p>}
    <div className="heatmap-heading"><span>Rows are query positions. Columns are key positions.</span>
      <div className="heatmap-legend" aria-label="Attention weight scale from zero to one">
        <span>0</span><i /><span>1</span>
      </div>
    </div>
    <div className="table-scroll heatmap-scroll" tabIndex={0} aria-label="Attention matrix">
      <table className="heatmap">
        <caption className="sr-only">Actual attention weights. A dot denotes a masked future key.</caption>
        <thead><tr><th scope="col">Q / K</th>{words.map((word, index) => <th key={index} scope="col" title={`Position ${index + 1}: ${word}`}>{index + 1}</th>)}</tr></thead>
        <tbody>{result.matrix.map((row, query) => <tr key={query}>
          <th scope="row" title={words[query]}>{query + 1} <span>{words[query]}</span></th>
          {words.map((_, key) => {
            const weight = row[key]
            return <td key={key} className={weight === undefined ? 'heatmap-masked' : weight >= 0.626 ? 'heatmap-high' : ''}
              style={weight === undefined ? undefined : { '--weight': String(weight) } as React.CSSProperties}
              title={weight === undefined ? 'Future key masked' : `Q${query + 1} → K${key + 1}: ${weight.toFixed(6)}`}>{weight === undefined ? '·' : weight.toFixed(2)}</td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
  </>
}

export function Architecture({ runs, run, onSelect, client }: { runs: Run[]; run?: Run; onSelect: (id: string) => void; client: ModelClient }) {
  const [prompt, setPrompt] = useState('ROMEO:\nBut, soft! what light')
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState(0)
  const [snapshot, setSnapshot] = useState<{ result: Inspection; run: string; layer: number; head: number } | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  async function inspect(event: FormEvent) {
    event.preventDefault()
    if (!run || !prompt.trim() || pending) return
    setPending(true)
    setError('')
    const activeLayer = Math.min(layer, run.layers - 1)
    const activeHead = Math.min(head, run.heads - 1)
    try {
      const result = await client.inspect(run, prompt, activeLayer, activeHead)
      setSnapshot({ result, run: run.id, layer: activeLayer, head: activeHead })
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not inspect attention.')
    } finally {
      setPending(false)
    }
  }

  const result = run && snapshot?.run === run.id ? snapshot.result : null
  const tokenizer = run ? new Tokenizer(run.tokenizer) : null
  return (
    <>
      <PageIntro icon={Boxes} title="Architecture" description="Trace the decoder stack and inspect attention computed by a loaded checkpoint."
        action={<CheckpointSelect runs={runs} value={run?.id ?? ''} onChange={onSelect} disabled={pending} />} />
      {!run ? <Notice>Load a checkpoint to view its architecture.</Notice> : <>
        <Diagram run={run} />
        <section className="panel">
          <PanelTitle icon={ScanLine} title="Attention inspector" action={result && snapshot && <span className="panel-meta">Layer {snapshot.layer + 1} · Head {snapshot.head + 1}</span>} />
          <form className="panel-body stack" onSubmit={(event) => void inspect(event)}>
            <label className="field-label" htmlFor="inspect-prompt">Input text</label>
            <textarea className="editor" rows={3} id="inspect-prompt" spellCheck={false} maxLength={12000} value={prompt} disabled={pending} onChange={(event) => setPrompt(event.target.value)} />
            <div className="inspect-actions">
              <div className="field-inline"><label htmlFor="layer-select">Layer</label><select id="layer-select" className="select" value={Math.min(layer, run.layers - 1)} disabled={pending} onChange={(event) => setLayer(Number(event.target.value))}>
                {Array.from({ length: run.layers }, (_, index) => <option key={index} value={index}>{index + 1}</option>)}
              </select></div>
              <div className="field-inline"><label htmlFor="head-select">Head</label><select id="head-select" className="select" value={Math.min(head, run.heads - 1)} disabled={pending} onChange={(event) => setHead(Number(event.target.value))}>
                {Array.from({ length: run.heads }, (_, index) => <option key={index} value={index}>{index + 1}</option>)}
              </select></div>
              <button className="btn btn-primary" type="submit" disabled={pending || !prompt.trim()}>{pending ? 'Computing…' : 'Inspect attention'}</button>
              <button className="btn btn-quiet" disabled={pending} type="button" onClick={() => setPrompt(initialPrompt)}>Load playground example</button>
            </div>
            {error && <Notice>{error}</Notice>}
          </form>
          {result && tokenizer ? <div className="panel-body stack panel-body-divider">
            <Heatmap result={result} tokenizer={tokenizer} />
            <h3>Next-token probabilities</h3>
            <ul className="predictions" aria-label="Eight most probable next tokens">
              {result.predictions.map(({ id, probability }) => <li key={id}><code>{visibleToken(tokenizer.piece(id))}</code><span>#{id}</span><strong>{(probability * 100).toFixed(2)}%</strong></li>)}
            </ul>
          </div> : <p className="panel-body subtle-text panel-body-divider">Inspect a prompt to see real attention weights from the selected layer and head.</p>}
        </section>
      </>}
    </>
  )
}
