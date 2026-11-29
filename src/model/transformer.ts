import type { Inspection, Run, Sampling } from './types'

interface Affine {
  weights: Float32Array
  bias: Float32Array
}

interface Layer {
  norm1: Affine
  qkv: Affine
  attentionOut: Affine
  norm2: Affine
  expand: Affine
  contract: Affine
}

function linear(input: Float32Array, params: Affine, output: Float32Array) {
  const { weights, bias } = params
  const width = input.length
  for (let row = 0; row < output.length; row += 1) {
    let sum = bias[row] ?? 0
    const offset = row * width
    for (let col = 0; col < width; col += 1) sum += input[col] * weights[offset + col]
    output[row] = sum
  }
}

function normalize(input: Float32Array, params: Affine, output: Float32Array) {
  const width = input.length
  let sum = 0
  for (let index = 0; index < width; index += 1) sum += input[index]
  const mean = sum / width
  let squared = 0
  for (let index = 0; index < width; index += 1) squared += (input[index] - mean) ** 2
  const scale = 1 / Math.sqrt(squared / width + 1e-5)
  for (let index = 0; index < width; index += 1) {
    output[index] = (input[index] - mean) * scale * params.weights[index] + params.bias[index]
  }
}

function add(target: Float32Array, residual: Float32Array) {
  for (let index = 0; index < target.length; index += 1) target[index] += residual[index]
}

function gelu(value: number) {
  return 0.5 * value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)))
}

function softmax(values: Float32Array) {
  const maximum = Math.max(...values)
  const weights = Array.from(values, (value) => Math.exp(value - maximum))
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return weights.map((weight) => weight / total)
}

export class Transformer {
  private readonly tokens: Float32Array
  private readonly positions: Float32Array
  private readonly blocks: Layer[]
  private readonly norm: Affine
  private readonly output: Affine

  constructor(readonly run: Run, values: Float32Array) {
    if (values.length !== run.parameterCount) throw new Error('Checkpoint length does not match the model.')
    let offset = 0
    const next = (size: number) => {
      const view = values.subarray(offset, offset + size)
      offset += size
      return view
    }
    const width = run.width
    const affine = (input: number, output: number) => ({ weights: next(input * output), bias: next(output) })
    const norm = () => ({ weights: next(width), bias: next(width) })
    this.tokens = next(run.vocabSize * width)
    this.positions = next(run.context * width)
    this.blocks = Array.from({ length: run.layers }, () => ({
      norm1: norm(), qkv: affine(width, width * 3), attentionOut: affine(width, width),
      norm2: norm(), expand: affine(width, width * 4), contract: affine(width * 4, width),
    }))
    this.norm = norm()
    this.output = { weights: this.tokens, bias: new Float32Array(run.vocabSize) }
    if (offset !== values.length) throw new Error('Checkpoint architecture does not match its weights.')
  }

  session(selected?: { layer: number; head: number; matrix: number[][] }) {
    const { width, context, heads, vocabSize } = this.run
    const headWidth = width / heads
    const scale = 1 / Math.sqrt(headWidth)
    const keyCache = this.blocks.map(() => new Float32Array(context * width))
    const valueCache = this.blocks.map(() => new Float32Array(context * width))
    const hidden = new Float32Array(width)
    const normalized = new Float32Array(width)
    const projected = new Float32Array(width)
    const qkv = new Float32Array(width * 3)
    const joined = new Float32Array(width)
    const expanded = new Float32Array(width * 4)
    const scores = new Float64Array(context)
    const logits = new Float32Array(vocabSize)
    let position = 0

    const append = (id: number, predict: boolean) => {
      if (position >= context || !Number.isInteger(id) || id < 0 || id >= vocabSize) throw new Error('Token or context is outside the model range.')
      for (let index = 0; index < width; index += 1) {
        hidden[index] = this.tokens[id * width + index] + this.positions[position * width + index]
      }

      for (const [layerIndex, block] of this.blocks.entries()) {
        normalize(hidden, block.norm1, normalized)
        linear(normalized, block.qkv, qkv)
        const keys = keyCache[layerIndex]
        const values = valueCache[layerIndex]
        keys.set(qkv.subarray(width, width * 2), position * width)
        values.set(qkv.subarray(width * 2), position * width)
        joined.fill(0)

        for (let head = 0; head < heads; head += 1) {
          const start = head * headWidth
          const end = start + headWidth
          let maximum = -Infinity
          for (let key = 0; key <= position; key += 1) {
            let dot = 0
            for (let channel = start; channel < end; channel += 1) {
              dot += qkv[channel] * keys[key * width + channel]
            }
            scores[key] = dot * scale
            maximum = Math.max(maximum, scores[key])
          }
          let total = 0
          for (let key = 0; key <= position; key += 1) {
            scores[key] = Math.exp(scores[key] - maximum)
            total += scores[key]
          }
          for (let key = 0; key <= position; key += 1) {
            scores[key] /= total
            for (let channel = start; channel < end; channel += 1) {
              joined[channel] += scores[key] * values[key * width + channel]
            }
          }
          if (selected?.layer === layerIndex && selected.head === head) {
            selected.matrix.push(Array.from({ length: selected.matrix.length + 1 }, (_, key) => scores[key]))
          }
        }

        linear(joined, block.attentionOut, projected)
        add(hidden, projected)
        normalize(hidden, block.norm2, normalized)
        linear(normalized, block.expand, expanded)
        for (let index = 0; index < expanded.length; index += 1) expanded[index] = gelu(expanded[index])
        linear(expanded, block.contract, projected)
        add(hidden, projected)
      }

      position += 1
      if (predict) {
        normalize(hidden, this.norm, normalized)
        linear(normalized, this.output, logits)
      }
      return logits
    }

    return {
      append,
      prefill(ids: number[]) {
        if (ids.length === 0 || ids.length > context) throw new Error('The prompt has an invalid context length.')
        for (const [index, id] of ids.entries()) append(id, index === ids.length - 1)
        return logits
      },
    }
  }

  inspect(ids: number[], layer: number, head: number): Inspection {
    if (!Number.isInteger(layer) || layer < 0 || layer >= this.run.layers ||
        !Number.isInteger(head) || head < 0 || head >= this.run.heads) {
      throw new Error('Layer or head is outside the model range.')
    }
    const window = ids.slice(-this.run.context)
    const matrix: number[][] = []
    const logits = this.session({ layer, head, matrix }).prefill(window)
    const predictions = softmax(logits).map((probability, id) => ({ id, probability }))
      .sort((a, b) => b.probability - a.probability).slice(0, 8)
    return { ids: window, omitted: ids.length - window.length, matrix, predictions }
  }
}

export function seededRandom(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let mixed = Math.imul(state ^ (state >>> 15), state | 1)
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61)
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296
  }
}

export function sampleToken(logits: Float32Array, recent: number[], settings: Sampling, random: () => number) {
  const seen = new Set(recent)
  const ordered = Array.from(logits, (logit, id) => {
    const adjusted = seen.has(id) ? (logit < 0 ? logit * settings.penalty : logit / settings.penalty) : logit
    return { id, score: adjusted / settings.temperature }
  }).sort((a, b) => b.score - a.score)
  const pool = settings.topK > 0 ? ordered.slice(0, settings.topK) : ordered
  const weights = softmax(Float32Array.from(pool, ({ score }) => score))
  let mass = weights[0]
  let end = 1
  while (end < weights.length && mass < settings.topP) {
    mass += weights[end]
    end += 1
  }
  let draw = random() * mass
  for (let index = 0; index < end - 1; index += 1) {
    draw -= weights[index]
    if (draw < 0) return pool[index].id
  }
  return pool[end - 1].id
}

export async function verifyCheckpoint(buffer: ArrayBuffer, run: Run) {
  if (buffer.byteLength !== run.bytes || buffer.byteLength !== run.parameterCount * 4) {
    throw new Error('Checkpoint size is incorrect. Reload the model and try again.')
  }
  if (globalThis.crypto?.subtle) {
    const hash = await globalThis.crypto.subtle.digest('SHA-256', buffer)
    const hex = Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, '0')).join('')
    if (hex !== run.sha256) throw new Error('Checkpoint checksum does not match. Reload the model and try again.')
  }
  const values = new Float32Array(buffer)
  if (!values.every(Number.isFinite)) throw new Error('Checkpoint contains invalid weights.')
  return values
}
