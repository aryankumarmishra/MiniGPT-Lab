import type { GenerationStats, Inspection, Run, Sampling, WorkerRequest, WorkerResponse } from './types'

type Request = Exclude<WorkerRequest, { type: 'stop' }>
const base = () => new URL('checkpoints/', document.baseURI).href

export class ModelClient {
  private worker: Worker | null = null
  private sequence = 0
  private listeners = new Map<number, (event: WorkerResponse) => void>()

  private start() {
    if (this.worker) return this.worker
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => this.listeners.get(data.id)?.(data)
    worker.onerror = () => {
      for (const [id, listener] of this.listeners) {
        listener({ type: 'error', id, message: 'The local model worker stopped unexpectedly. Try again.' })
      }
      this.dispose()
    }
    this.worker = worker
    return worker
  }

  private post(request: Request, receive: (response: WorkerResponse) => void) {
    const worker = this.start()
    this.listeners.set(request.id, (message) => {
      if (message.type !== 'chunk') this.listeners.delete(request.id)
      receive(message)
    })
    try {
      worker.postMessage(request)
    } catch (error) {
      this.listeners.delete(request.id)
      throw error
    }
  }

  load(run: Run) {
    return new Promise<void>((resolve, reject) => {
      this.post({ type: 'load', run, base: base(), id: ++this.sequence }, (message) => {
        if (message.type === 'loaded') resolve()
        if (message.type === 'error') reject(new Error(message.message))
      })
    })
  }

  inspect(run: Run, prompt: string, layer: number, head: number) {
    return new Promise<Inspection>((resolve, reject) => {
      this.post({ type: 'inspect', run, base: base(), id: ++this.sequence, prompt, layer, head }, (message) => {
        if (message.type === 'inspection') resolve(message.result)
        if (message.type === 'error') reject(new Error(message.message))
      })
    })
  }

  generate(run: Run, prompt: string, sampling: Sampling, chunk: (text: string, stats: GenerationStats) => void) {
    const id = ++this.sequence
    const complete = new Promise<{ stopped: boolean; stats: GenerationStats }>((resolve, reject) => {
      this.post({ type: 'generate', id, run, base: base(), prompt, sampling }, (message) => {
        if (message.type === 'chunk') chunk(message.text, message.stats)
        if (message.type === 'done') resolve({ stopped: message.stopped, stats: message.stats })
        if (message.type === 'error') reject(new Error(message.message))
      })
    })
    return { complete, stop: () => this.worker?.postMessage({ type: 'stop', id } satisfies WorkerRequest) }
  }

  dispose() {
    this.worker?.terminate()
    this.worker = null
    this.listeners.clear()
  }
}
