import { Tokenizer } from './tokenizer'
import { sampleToken, seededRandom, Transformer, verifyCheckpoint } from './transformer'
import type { GenerationStats, Run, WorkerRequest, WorkerResponse } from './types'

const scope = self as unknown as DedicatedWorkerGlobalScope
const models = new Map<string, Promise<Transformer>>()
let activeGeneration: number | null = null

const send = (message: WorkerResponse) => scope.postMessage(message)
const pause = () => new Promise<void>((resolve) => setTimeout(resolve, 0))

function load(run: Run, base: string) {
  const key = run.sha256
  const existing = models.get(key)
  if (existing) return existing
  const pending = (async () => {
    const response = await fetch(new URL(run.checkpoint, base))
    if (!response.ok) throw new Error(`Checkpoint download failed (${response.status}).`)
    return new Transformer(run, await verifyCheckpoint(await response.arrayBuffer(), run))
  })()
  models.set(key, pending)
  void pending.catch(() => models.delete(key))
  return pending
}

async function generate(message: Extract<WorkerRequest, { type: 'generate' }>, model: Transformer) {
  const { run, sampling, id } = message
  const tokenizer = new Tokenizer(run.tokenizer)
  const ids = tokenizer.encode(message.prompt).ids.slice(-run.context)
  if (!ids.length) throw new Error('Enter a prompt before generating.')
  const decoder = tokenizer.streamDecoder()
  const seed = sampling.seed ?? crypto.getRandomValues(new Uint32Array(1))[0]
  const random = seededRandom(seed)
  const started = performance.now()
  let session = model.session()
  let tokens = 0
  let firstToken: number | null = null
  const stats = (): GenerationStats => ({ tokens, milliseconds: performance.now() - started, firstToken, seed })
  if (activeGeneration !== id) {
    send({ type: 'done', id, stopped: true, stats: stats() })
    return
  }
  let logits = session.prefill(ids)

  while (tokens < sampling.maxTokens && activeGeneration === id) {
    const next = sampleToken(logits, ids, sampling, random)
    tokens += 1
    firstToken ??= performance.now() - started
    send({ type: 'chunk', id, text: decoder.push(next), stats: stats() })
    if (tokens === sampling.maxTokens) break
    await pause()
    if (activeGeneration !== id) break
    if (ids.length === run.context) {
      ids.shift()
      ids.push(next)
      session = model.session()
      logits = session.prefill(ids)
    } else {
      ids.push(next)
      logits = session.append(next, true)
    }
  }

  const tail = decoder.finish()
  if (tail) send({ type: 'chunk', id, text: tail, stats: stats() })
  const stopped = activeGeneration !== id
  if (!stopped) activeGeneration = null
  send({ type: 'done', id, stopped, stats: stats() })
}

async function process(message: Exclude<WorkerRequest, { type: 'stop' }>) {
  if (message.type === 'generate') activeGeneration = message.id
  try {
    const model = await load(message.run, message.base)
    if (message.type === 'load') {
      send({ type: 'loaded', id: message.id })
    } else if (message.type === 'generate') {
      await generate(message, model)
    } else {
      const { run, prompt, layer, head, id } = message
      const ids = new Tokenizer(run.tokenizer).encode(prompt).ids
      send({ type: 'inspection', id, result: model.inspect(ids, layer, head) })
    }
  } catch (error) {
    if (activeGeneration === message.id) activeGeneration = null
    send({ type: 'error', id: message.id, message: error instanceof Error ? error.message : 'The model operation failed.' })
  }
}

scope.onmessage = ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.type === 'stop') {
    if (activeGeneration === data.id) activeGeneration = null
  } else {
    void process(data)
  }
}
