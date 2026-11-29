import type { Merge, TokenizerSpec } from './types'

const byteEncoder = new TextEncoder()

export interface EncodedText {
  ids: number[]
  applied: { left: number; right: number; result: number; occurrences: number }[]
  unknown: number
}

export class Tokenizer {
  private readonly symbols = new Map<string, number>()
  private readonly expansions = new Map<number, Uint8Array>()
  readonly size: number

  constructor(readonly spec: TokenizerSpec) {
    if (spec.kind === 'character') {
      spec.symbols.forEach((symbol, id) => this.symbols.set(symbol, id))
      this.size = spec.symbols.length
    } else {
      spec.merges.forEach(([left, right, result]) => {
        this.expansions.set(result, Uint8Array.from([...this.bytes(left), ...this.bytes(right)]))
      })
      this.size = 256 + spec.merges.length
    }
  }

  encode(text: string, trace = false): EncodedText {
    if (this.spec.kind === 'character') {
      const ids = Array.from(text, (symbol) => this.symbols.get(symbol) ?? 0)
      return { ids, applied: [], unknown: ids.filter((id) => id === 0).length }
    }

    let ids = Array.from(byteEncoder.encode(text))
    const applied: EncodedText['applied'] = []
    for (const rule of this.spec.merges) {
      const { tokens, occurrences } = this.applyMerge(ids, rule)
      if (occurrences > 0) {
        ids = tokens
        if (trace) applied.push({ left: rule[0], right: rule[1], result: rule[2], occurrences })
      }
    }
    return { ids, applied, unknown: 0 }
  }

  private applyMerge(ids: number[], [left, right, result]: Merge) {
    const tokens: number[] = []
    let occurrences = 0
    for (let index = 0; index < ids.length; index += 1) {
      if (ids[index] === left && ids[index + 1] === right) {
        tokens.push(result)
        occurrences += 1
        index += 1
      } else {
        tokens.push(ids[index])
      }
    }
    return { tokens, occurrences }
  }

  private bytes(id: number) {
    return this.expansions.get(id) ?? Uint8Array.of(id)
  }

  piece(id: number) {
    if (this.spec.kind === 'character') return this.spec.symbols[id] ?? '�'
    try {
      return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(this.bytes(id))
    } catch {
      return Array.from(this.bytes(id), (byte) => '0x' + byte.toString(16).padStart(2, '0')).join(' ')
    }
  }

  decode(ids: number[]) {
    if (this.spec.kind === 'character') return ids.map((id) => this.piece(id)).join('')
    const decoder = this.streamDecoder()
    return ids.map((id) => decoder.push(id)).join('') + decoder.finish()
  }

  streamDecoder() {
    if (this.spec.kind === 'character') return { push: (id: number) => this.piece(id), finish: () => '' }
    const decoder = new TextDecoder('utf-8', { ignoreBOM: true })
    return {
      push: (id: number) => decoder.decode(this.bytes(id), { stream: true }),
      finish: () => decoder.decode(),
    }
  }
}

export const visibleToken = (token: string) => token.replaceAll(' ', '␣').replaceAll('\n', '↵').replaceAll('\t', '⇥').replaceAll('\r', '␍')
