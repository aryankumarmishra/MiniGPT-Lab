import { Braces, GitMerge, ListOrdered, ScanText, TextCursorInput } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Tokenizer, visibleToken, type EncodedText } from '../model/tokenizer'
import type { Run } from '../model/types'
import { CopyButton, displayInt, Notice, PageIntro, PanelTitle } from './shared'

const sample = 'To be, or not to be, that is the question.'
const modes = [{ id: 'compare', label: 'Compare' }, { id: 'bpe', label: 'BPE' }, { id: 'character', label: 'Character' }] as const

function TokenStrip({ run, tokenizer, encoded }: { run: Run; tokenizer: Tokenizer; encoded: EncodedText }) {
  const [expanded, setExpanded] = useState(false)
  const shown = expanded ? encoded.ids : encoded.ids.slice(0, 160)
  return (
    <section className="panel token-panel">
      <PanelTitle icon={ListOrdered} title={run.kind === 'bpe' ? 'Byte-pair encoding' : 'Character encoding'}
        action={<CopyButton text={encoded.ids.join(', ')} label="Copy IDs" />} />
      <div className="token-panel-body">
        <p className="token-summary"><code>{displayInt(encoded.ids.length)}</code> tokens <span>·</span> <code>{displayInt(run.vocabSize)}</code> vocabulary entries</p>
        {encoded.unknown > 0 && <p className="subtle-text">{encoded.unknown} code point{encoded.unknown === 1 ? '' : 's'} mapped to the unknown token <code>0</code>.</p>}
        {encoded.ids.length ? (
          <ol className="tokens" aria-label="Token boundaries and IDs">
            {shown.map((id, index) => <li key={index} className="token" title={`Position ${index}, token ID ${id}`}><span>{visibleToken(tokenizer.piece(id))}</span><small>{id}</small></li>)}
          </ol>
        ) : <p className="muted">Enter text to see token boundaries.</p>}
        {encoded.ids.length > 160 && <button type="button" className="btn btn-secondary" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? 'Show fewer tokens' : `Show all ${displayInt(encoded.ids.length)} tokens`}
        </button>}
      </div>
    </section>
  )
}

function Decoder({ tokenizer }: { tokenizer: Tokenizer }) {
  const [input, setInput] = useState('')
  const parts = input.trim() ? input.trim().split(/[\s,]+/) : []
  const ids = parts.map(Number)
  const invalid = parts.some((value, index) => !/^\d+$/.test(value) || !Number.isSafeInteger(ids[index]) || ids[index] >= tokenizer.size)
  const decoded = !invalid ? tokenizer.decode(ids) : ''
  return (
    <section className="panel">
      <PanelTitle icon={Braces} title="Decode token IDs" action={<CopyButton text={decoded} label="Copy text" />} />
      <div className="panel-body stack">
        <label className="field-label" htmlFor="decode-ids">Token IDs <span className="subtle-text">· comma or space separated</span></label>
        <textarea className="editor" id="decode-ids" rows={3} maxLength={12000} value={input} placeholder="Enter token IDs…" onChange={(event) => setInput(event.target.value)} aria-invalid={invalid} />
        {invalid ? <Notice>Use whole token IDs between 0 and {tokenizer.size - 1}.</Notice> :
          <pre className="decoded-text" aria-label="Decoded text">{input.trim() ? decoded : 'Decoded text appears here.'}</pre>}
      </div>
    </section>
  )
}

export function TokenizerPage({ runs }: { runs: Run[] }) {
  const [text, setText] = useState(sample)
  const [mode, setMode] = useState<(typeof modes)[number]['id']>('compare')
  const [decodeKind, setDecodeKind] = useState<Run['kind']>('bpe')
  const tokenizers = useMemo(() => runs.map((run) => ({ run, tokenizer: new Tokenizer(run.tokenizer) })), [runs])
  const encoded = useMemo(() => tokenizers.map(({ run, tokenizer }) => ({ run, tokenizer, encoded: tokenizer.encode(text, true) })), [text, tokenizers])
  const bpe = encoded.find(({ run }) => run.kind === 'bpe')
  const decoder = tokenizers.find(({ run }) => run.kind === (mode === 'compare' ? decodeKind : mode))

  return (
    <>
      <PageIntro icon={ScanText} title="Tokenizer" description="Inspect token boundaries and IDs using the vocabularies shipped with the checkpoints." />
      {!runs.length ? <Notice>Checkpoint vocabularies are loading or unavailable.</Notice> : <>
        <section className="panel">
          <PanelTitle icon={TextCursorInput} title="Encode text" action={
            <div className="segmented" role="group" aria-label="Encoding mode">
              {modes.map(({ id, label }) => <button type="button" key={id} aria-pressed={id === mode} onClick={() => setMode(id)}>{label}</button>)}
            </div>
          } />
          <div className="panel-body stack">
            <label className="sr-only" htmlFor="tokenizer-input">Text to tokenize</label>
            <textarea className="editor" id="tokenizer-input" spellCheck={false} maxLength={6000} rows={4} value={text} onChange={(event) => setText(event.target.value)} placeholder="Enter text to tokenize…" />
            <div className="split-line">
              <span className="subtle-text"><code>{displayInt([...text].length)}</code> Unicode code points</span>
              <button type="button" className="btn btn-secondary" onClick={() => setText(sample)}>Load example</button>
            </div>
          </div>
        </section>

        <div className={mode === 'compare' ? 'content-grid' : 'stack-lg'}>
          {encoded.filter(({ run }) => mode === 'compare' || mode === run.kind).map((value) => <TokenStrip key={value.run.id} {...value} />)}
        </div>

        {bpe && mode !== 'character' && <section className="panel">
          <PanelTitle icon={GitMerge} title="BPE merge operations" action={<span className="panel-meta">{bpe.encoded.applied.length} applied rules</span>} />
          <div className="panel-body stack">
            <p className="muted">Rules are applied in training order. A pair can merge more than once in the same input.</p>
            {bpe.encoded.applied.length ? <div className="table-scroll" tabIndex={0} aria-label="BPE merges">
              <table>
                <thead><tr><th scope="col">Left token</th><th scope="col">Right token</th><th scope="col">Merged token</th><th scope="col">Occurrences</th></tr></thead>
                <tbody>{bpe.encoded.applied.map(({ left, right, result, occurrences }) => (
                  <tr key={result}>{[left, right, result].map((id, index) => <td key={index}><code>{visibleToken(bpe.tokenizer.piece(id))}</code> <span className="subtle-text">#{id}</span></td>)}<td className="mono">{occurrences}</td></tr>
                ))}</tbody>
              </table>
            </div> : <p className="subtle-text">The current input has no learned pairs to merge.</p>}
            <details className="disclosure">
              <summary>View all {bpe.run.tokenizer.kind === 'bpe' ? bpe.run.tokenizer.merges.length : 0} learned merge rules</summary>
              {bpe.run.tokenizer.kind === 'bpe' && <div className="rule-list" tabIndex={0} aria-label="All learned BPE rules">
                {bpe.run.tokenizer.merges.map(([left, right, result]) => <div key={result}><code>{left} + {right} → {result}</code><span>{visibleToken(bpe.tokenizer.piece(result))}</span></div>)}
              </div>}
            </details>
          </div>
        </section>}

        {decoder && <div className="stack">
          {mode === 'compare' && <div className="field-inline">
            <label htmlFor="decode-vocab">Decoding vocabulary</label>
            <select className="select" id="decode-vocab" value={decodeKind} onChange={(event) => setDecodeKind(event.target.value as Run['kind'])}>
              <option value="bpe">Byte-pair encoding</option><option value="character">Character encoding</option>
            </select>
          </div>}
          <Decoder key={decoder.run.id} tokenizer={decoder.tokenizer} />
        </div>}
      </>}
    </>
  )
}
