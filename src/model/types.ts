export type Merge = [left: number, right: number, result: number]

export type TokenizerSpec =
  | { kind: 'bpe'; merges: Merge[] }
  | { kind: 'character'; symbols: string[] }

export interface MetricPoint {
  step: number
  trainLoss: number
  valLoss: number
  perplexity: number
  learningRate: number
  tokensPerSecond: number | null
}

export interface Run {
  id: string
  name: string
  kind: TokenizerSpec['kind']
  width: number
  layers: number
  heads: number
  steps: number
  learningRate: number
  checkpoint: string
  sha256: string
  bytes: number
  parameterCount: number
  vocabSize: number
  context: number
  seed: number
  tokenizer: TokenizerSpec
  metrics: MetricPoint[]
  trainTokens: number
  validationTokens: number
  batchSize: number
  trainSeconds: number
  evaluation: { loss: number; perplexity: number; tokens: number }
}

export interface Manifest {
  version: number
  corpus: string
  corpusUrl: string
  corpusSha256: string
  runs: Run[]
}

export interface Sampling {
  temperature: number
  topK: number
  topP: number
  maxTokens: number
  penalty: number
  seed: number | null
}

export interface GenerationStats {
  tokens: number
  milliseconds: number
  firstToken: number | null
  seed: number
}

export interface Inspection {
  ids: number[]
  omitted: number
  matrix: number[][]
  predictions: { id: number; probability: number }[]
}

export type WorkerRequest =
  | { type: 'load'; run: Run; base: string; id: number }
  | { type: 'generate'; run: Run; base: string; id: number; prompt: string; sampling: Sampling }
  | { type: 'inspect'; run: Run; base: string; id: number; prompt: string; layer: number; head: number }
  | { type: 'stop'; id: number }

export type WorkerResponse =
  | { type: 'loaded'; id: number }
  | { type: 'chunk'; id: number; text: string; stats: GenerationStats }
  | { type: 'done'; id: number; stopped: boolean; stats: GenerationStats }
  | { type: 'inspection'; id: number; result: Inspection }
  | { type: 'error'; id: number; message: string }
