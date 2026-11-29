import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { Tokenizer } from '../src/model/tokenizer'
import { sampleToken, seededRandom, Transformer, verifyCheckpoint } from '../src/model/transformer'
import type { Manifest, Run, Sampling } from '../src/model/types'

const read = (name: string) => readFileSync(new URL(name, import.meta.url))
const manifest = JSON.parse(read('../public/checkpoints/manifest.json').toString()) as Manifest
const load = async (run: Run) => {
  const raw = read(`../public/checkpoints/${run.checkpoint}`)
  return new Transformer(run, await verifyCheckpoint(Uint8Array.from(raw).buffer, run))
}
const sampling: Sampling = { temperature: 1, topK: 0, topP: 1, maxTokens: 10, penalty: 1, seed: 33 }

describe.each(manifest.runs)('$name', (run) => {
  it('matches saved PyTorch next-token logits and validates checkpoint integrity', async () => {
    const model = await load(run)
    const fixture = JSON.parse(read(`./fixtures/${run.id}-pytorch.json`).toString()) as { ids: number[]; logits: number[] }
    const logits = model.session().prefill(fixture.ids)
    expect(logits.length).toBe(run.vocabSize)
    const error = Math.max(...logits.map((logit, index) => Math.abs(logit - fixture.logits[index])))
    expect(error).toBeLessThan(0.00012)
    const corrupt = Uint8Array.from(read(`../public/checkpoints/${run.checkpoint}`))
    corrupt[0] ^= 1
    await expect(verifyCheckpoint(corrupt.buffer, run)).rejects.toThrow(/checksum/)
  })

  it('extracts normalized causal attention and real next-token probabilities', async () => {
    const model = await load(run)
    const ids = new Tokenizer(run.tokenizer).encode('To be or not to be').ids
    const result = model.inspect(ids, run.layers - 1, run.heads - 1)
    expect(result.ids).toEqual(ids)
    expect(result.matrix).toHaveLength(ids.length)
    result.matrix.forEach((row, index) => {
      expect(row).toHaveLength(index + 1)
      expect(row.reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(1, 10)
      expect(row.every((weight) => weight >= 0 && weight <= 1)).toBe(true)
    })
    expect(result.predictions).toHaveLength(8)
    expect(result.predictions[0].probability).toBeGreaterThan(result.predictions.at(-1)!.probability)
    const otherHead = model.inspect(ids, run.layers - 1, 0)
    expect(otherHead.matrix.at(-1)).not.toEqual(result.matrix.at(-1))
  })

  it('uses a reproducible seed and respects the selected vocabulary', async () => {
    const model = await load(run)
    const ids = new Tokenizer(run.tokenizer).encode('ROMEO:').ids
    const generate = () => {
      const context = [...ids]
      const session = model.session()
      const random = seededRandom(42)
      let logits = session.prefill(ids)
      return Array.from({ length: 15 }, () => {
        const id = sampleToken(logits, context, { ...sampling, topK: 25, topP: 0.92 }, random)
        context.push(id)
        logits = session.append(id, true)
        return id
      })
    }
    const generated = generate()
    expect(generated).toEqual(generate())
    expect(generated.every((id) => id >= 0 && id < run.vocabSize)).toBe(true)
  })

  it('ships final measured training and held-out statistics', () => {
    expect(run.metrics[0].step).toBe(0)
    expect(run.metrics[0].tokensPerSecond).toBeNull()
    expect(run.metrics.at(-1)?.step).toBe(run.steps)
    expect(run.metrics.at(-1)?.tokensPerSecond).toBeGreaterThan(0)
    expect(run.evaluation.tokens).toBe(run.validationTokens - 1)
    expect(run.evaluation.perplexity).toBeCloseTo(Math.exp(run.evaluation.loss), 10)
  })
})

it('round-trips Unicode through BPE and names the unknown character in the character model', () => {
  const bpe = new Tokenizer(manifest.runs.find((run) => run.kind === 'bpe')!.tokenizer)
  const character = new Tokenizer(manifest.runs.find((run) => run.kind === 'character')!.tokenizer)
  const text = 'To be or not to be🦋'
  const bpeResult = bpe.encode(text, true)
  expect(bpeResult.applied.length).toBeGreaterThan(0)
  expect(bpe.decode(bpeResult.ids)).toBe(text)
  expect(bpe.decode(bpe.encode('\uFEFF' + text).ids)).toBe('\uFEFF' + text)
  const chars = character.encode(text)
  expect(chars.unknown).toBe(1)
  expect(character.decode(chars.ids)).toBe('To be or not to be�')
})

it('applies top-k, nucleus and logit repetition controls independently', () => {
  const logits = Float32Array.from([5, 3, 2])
  expect(sampleToken(logits, [], { ...sampling, topK: 1 }, () => 0.99)).toBe(0)
  expect(sampleToken(logits, [], { ...sampling, topP: 0.5 }, () => 0.99)).toBe(0)
  expect(sampleToken(logits, [0], { ...sampling, topK: 1, penalty: 2 }, () => 0)).toBe(1)
})
