import { Activity, BookOpen, Boxes, Braces, Cpu, FlaskConical, Info, LayoutGrid, ScanText, Terminal } from 'lucide-react'
import { motion, useReducedMotion } from 'framer-motion'
import { repository } from '../navigation'
import type { Manifest, Run } from '../model/types'
import { displayInt, ExternalLink, PageIntro, PanelTitle } from './shared'

export function Overview({ manifest, run }: { manifest: Manifest | null; run?: Run }) {
  const tools = [
    { icon: Terminal, label: 'Playground', route: 'playground', text: 'Stream continuations and tune sampling.' },
    { icon: ScanText, label: 'Tokenizer', route: 'tokenizer', text: 'Compare BPE and character token boundaries.' },
    { icon: Boxes, label: 'Architecture', route: 'architecture', text: 'Trace the model and inspect attention weights.' },
    { icon: Activity, label: 'Training Runs', route: 'training', text: 'Review recorded losses, speed and checkpoints.' },
    { icon: FlaskConical, label: 'Evaluation', route: 'evaluation', text: 'Measure performance on the held-out split.' },
    { icon: BookOpen, label: 'Documentation', route: 'documentation', text: 'Learn the controls and reproduce the checkpoints.' },
  ]
  return <>
    <PageIntro icon={LayoutGrid} title="Overview" description="Explore a miniature decoder-only transformer from training to next-token prediction." />
    <section className="panel">
      <PanelTitle icon={Cpu} title="Current checkpoint" action={<a className="btn btn-primary" href="#/playground"><Terminal size={16} /> Open playground</a>} />
      <div className="panel-body prose">
        <h3>{run?.name ?? 'Loading checkpoint metadata'}</h3>
        {run && <p>Trained on {manifest?.corpus}. The decoder runs locally in a browser worker.</p>}
      </div>
      {run && <div className="metrics-panel overview-metrics">
        {[
          ['Parameters', displayInt(run.parameterCount)], ['Context window', `${run.context} tokens`],
          ['Vocabulary', displayInt(run.vocabSize)], ['Transformer stack', `${run.layers} layers · ${run.heads} heads`],
        ].map(([label, value]) => <div className="generation-metric" key={label}><span>{label}</span><strong>{value}</strong></div>)}
      </div>}
    </section>
    <section className="panel">
      <PanelTitle icon={LayoutGrid} title="Workspace tools" />
      <div className="tool-list">
        {tools.map(({ icon: Icon, label, route, text }) => <a key={route} href={`#/${route}`}>
          <span className="tool-icon"><Icon size={20} strokeWidth={1.75} /></span><span><strong>{label}</strong><small>{text}</small></span>
        </a>)}
      </div>
    </section>
  </>
}

const guides = [
  ['Generate a continuation', 'Choose a checkpoint, edit or load a prompt and select Generate. Ctrl+Enter or Command+Enter also runs generation from the prompt editor. Use Stop to keep a partial continuation. The displayed seed can reproduce sampling on the same checkpoint and settings.'],
  ['Understand the sampling controls', 'Temperature scales the logits. Repetition penalty applies to tokens in the active window. Top-k trims low-scoring tokens first, and top-p then keeps the smallest set reaching the configured probability mass. The model samples from that set using the displayed seed.'],
  ['Compare tokenizers', 'BPE starts from UTF-8 bytes and applies learned merges in their training order. The character vocabulary contains Unicode code points seen in the training split. An out-of-vocabulary character maps to token 0.'],
  ['Read the attention heatmap', 'A row is a query position and a column is a key position. Every unmasked row sums to one before display rounding. Masked cells correspond to future keys. Next-token probabilities use the final prompt position and are shown before sampling filters.'],
  ['Read the training and evaluation metrics', 'Training and validation traces use fixed diagnostic batches. The held-out evaluation aggregates every predicted token in the validation split. Training throughput measures optimizer work and excludes evaluation time. Playground throughput measures local generation time.'],
  ['Reproduce the checkpoints', 'Run the PyTorch trainer with Python 3.12 and the CPU dependencies listed in the README. The trainer verifies the corpus checksum, learns the vocabulary on the training split, trains both checkpoints, and exports weights, metrics and reference logits.'],
]

export function Documentation() {
  const reduced = useReducedMotion()
  return <>
    <PageIntro icon={BookOpen} title="Documentation" description="Run the lab and interpret the model’s inputs, outputs and measurements." />
    <section className="panel">
      <PanelTitle icon={BookOpen} title="Using MiniGPT Lab" />
      <div className="guide-list">
        {guides.map(([title, text]) => <details className="disclosure" key={title}>
          <summary>{title}</summary>
          <motion.p initial={reduced ? false : { opacity: 0.65 }} animate={{ opacity: 1 }} transition={{ duration: reduced ? 0 : 0.17 }}>{text}</motion.p>
        </details>)}
      </div>
    </section>
    <section className="panel">
      <PanelTitle icon={Braces} title="Source and reproducibility" />
      <div className="panel-body prose">
        {repository && <ExternalLink href={repository}>View the GitHub repository</ExternalLink>}
        <p>The served checkpoint manifest includes model dimensions, tokenizers, recorded losses, evaluation and artifact checksums.</p>
        <a className="text-link" href={new URL('checkpoints/manifest.json', document.baseURI).href} target="_blank" rel="noreferrer">Open the checkpoint manifest</a>
      </div>
    </section>
  </>
}

export function About({ manifest }: { manifest: Manifest | null }) {
  return <>
    <PageIntro icon={Info} title="About" description="MiniGPT Lab is a research workspace for studying small language models." />
    <section className="panel">
      <PanelTitle icon={Cpu} title="Model and runtime" />
      <div className="panel-body prose">
        <p>The app includes two decoder-only transformers trained from scratch on {manifest?.corpus ?? 'Tiny Shakespeare'}. The checkpoints use learned token and position embeddings, pre-normalization, multi-head causal attention and a tied output projection.</p>
        <p>Generation and attention inspection run in a dedicated browser worker. Prompts and generated text stay on your device. The models are small, so their continuations can be repetitive or grammatically inconsistent.</p>
        <p>The application can continue generating with a loaded checkpoint if the device goes offline. Loading a new checkpoint requires its weights to be available to the browser.</p>
      </div>
    </section>
    <section className="panel">
      <PanelTitle icon={BookOpen} title="Corpus and dependencies" />
      <div className="panel-body prose">
        <p>Tiny Shakespeare is a collection of public-domain Shakespeare text distributed with the char-rnn example dataset.</p>
        {manifest && <ExternalLink href={manifest.corpusUrl}>View the training corpus</ExternalLink>}
        <p>The frontend uses React, TypeScript, Tailwind CSS, Lucide, Framer Motion and Recharts. Model training and reference verification use PyTorch.</p>
      </div>
    </section>
  </>
}
