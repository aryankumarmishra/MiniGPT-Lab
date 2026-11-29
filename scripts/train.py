#!/usr/bin/env python3
"""Train the reference checkpoints and export the exact weights used by the browser."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import torch
from torch import nn
import torch.nn.functional as F

SOURCE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SOURCE_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
CONTEXT = 64
BATCH = 24
SEED = 22

RUNS = (
    {"id": "bpe", "name": "Shakespeare · BPE", "kind": "bpe", "width": 96,
     "layers": 3, "heads": 4, "steps": 1500, "learningRate": 0.0012},
    {"id": "character", "name": "Shakespeare · Character", "kind": "character", "width": 64,
     "layers": 2, "heads": 4, "steps": 950, "learningRate": 0.0014},
)


def replace_pair(tokens, pair, replacement):
    merged = []
    index = 0
    while index < len(tokens):
        if tokens[index] == pair[0] and index + 1 < len(tokens) and tokens[index + 1] == pair[1]:
            merged.append(replacement)
            index += 2
        else:
            merged.append(tokens[index])
            index += 1
    return merged


def bpe_data(train, valid):
    sample = list(train[:160_000])
    train_ids, valid_ids = list(train), list(valid)
    merges = []
    for token in range(256, 384):
        counts = Counter(zip(sample, sample[1:]))
        pair, count = counts.most_common(1)[0]
        if count < 2:
            break
        merges.append([*pair, token])
        sample = replace_pair(sample, pair, token)
        train_ids = replace_pair(train_ids, pair, token)
        valid_ids = replace_pair(valid_ids, pair, token)
    return {"kind": "bpe", "merges": merges}, train_ids, valid_ids, 256 + len(merges)


def character_data(train, valid):
    symbols = ["�", *sorted(set(train.decode("utf-8")))]
    ids = {symbol: index for index, symbol in enumerate(symbols)}
    return (
        {"kind": "character", "symbols": symbols},
        [ids[symbol] for symbol in train.decode("utf-8")],
        [ids.get(symbol, 0) for symbol in valid.decode("utf-8")],
        len(symbols),
    )


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * 4)
        self.contract = nn.Linear(width * 4, width)

    def forward(self, hidden):
        batch, length, width = hidden.shape
        qkv = self.qkv(self.norm1(hidden)).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        hidden = hidden + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.contract(F.gelu(self.expand(self.norm2(hidden)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, vocab, width, layers, heads):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(CONTEXT, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        hidden = self.token(ids) + self.position(torch.arange(ids.size(1)))
        for block in self.blocks:
            hidden = block(hidden)
        return F.linear(self.norm(hidden), self.token.weight)


def batch(tokens, generator):
    starts = torch.randint(tokens.numel() - CONTEXT, (BATCH,), generator=generator)
    offsets = starts[:, None] + torch.arange(CONTEXT + 1)
    chunks = tokens[offsets]
    return chunks[:, :-1], chunks[:, 1:]


def loss(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.inference_mode()
def estimate(model, source, batches, seed):
    generator = torch.Generator().manual_seed(seed)
    return sum(loss(model, *batch(source, generator)).item() for _ in range(batches)) / batches


@torch.inference_mode()
def evaluate(model, valid):
    # Consecutive non-overlapping target windows cover the entire held-out split.
    starts = torch.arange(0, valid.numel() - 1, CONTEXT)
    full = starts[starts + CONTEXT < valid.numel()]
    total = 0.0
    for group in full.split(BATCH):
        chunks = valid[group[:, None] + torch.arange(CONTEXT + 1)]
        total += loss(model, chunks[:, :-1], chunks[:, 1:]).item() * group.numel() * CONTEXT
    covered = full.numel() * CONTEXT
    remainder = valid[covered:]
    if remainder.numel() > 1:
        total += loss(model, remainder[None, :-1], remainder[None, 1:]).item() * (remainder.numel() - 1)
    return total / (valid.numel() - 1)


def export_weights(model, base):
    with base.open("wb") as output:
        for parameter in model.parameters():
            output.write(parameter.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
    return hashlib.sha256(base.read_bytes()).hexdigest()


def train_run(config, train, valid, output, fixture_path):
    tokenizer, train_ids, valid_ids, vocab = (bpe_data if config["kind"] == "bpe" else character_data)(train, valid)
    train_tokens = torch.tensor(train_ids)
    valid_tokens = torch.tensor(valid_ids)
    torch.manual_seed(SEED)
    model = GPT(vocab, config["width"], config["layers"], config["heads"])
    params = sum(parameter.numel() for parameter in model.parameters())
    steps = config["steps"]
    print(f'{config["id"]} | {params:,} parameters | {steps} steps', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learningRate"], fused=True)
    generator = torch.Generator().manual_seed(SEED + 1)
    metrics = []
    train_seconds = 0.0
    for step in range(steps + 1):
        learning_rate = config["learningRate"] * (0.15 + 0.85 * (1 + math.cos(math.pi * step / steps)) / 2)
        if step == 0 or step % 75 == 0 or step == steps:
            train_loss = estimate(model, train_tokens, 8, SEED + 2)
            val_loss = estimate(model, valid_tokens, 12, SEED + 3)
            metrics.append({
                "step": step, "trainLoss": train_loss, "valLoss": val_loss,
                "perplexity": math.exp(val_loss), "learningRate": optimizer.param_groups[0]["lr"],
                "tokensPerSecond": step * CONTEXT * BATCH / train_seconds if step else None,
            })
            print(f'  {step:4}/{steps} | train {train_loss:.3f} | valid {val_loss:.3f}', flush=True)
        if step == steps:
            break
        started = perf_counter()
        optimizer.param_groups[0]["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss(model, *batch(train_tokens, generator)).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_seconds += perf_counter() - started

    eval_loss = evaluate(model, valid_tokens)
    checkpoint = f'{config["id"]}.f32'
    digest = export_weights(model, output / checkpoint)
    fixture_ids = valid_tokens[:12].tolist()
    with torch.no_grad():
        fixture_logits = model(torch.tensor([fixture_ids]))[0, -1].tolist()
    print(f'  held-out loss {eval_loss:.3f} | {train_seconds:.1f}s training', flush=True)
    fixture_path.write_text(json.dumps({"checkpoint": config["id"], "ids": fixture_ids, "logits": fixture_logits}, indent=2) + "\n")
    return {
        **config, "checkpoint": checkpoint, "sha256": digest, "bytes": params * 4,
        "parameterCount": params, "vocabSize": vocab, "context": CONTEXT, "seed": SEED,
        "tokenizer": tokenizer, "metrics": metrics, "trainTokens": len(train_ids),
        "validationTokens": len(valid_ids), "batchSize": BATCH, "trainSeconds": train_seconds,
        "evaluation": {"loss": eval_loss, "perplexity": math.exp(eval_loss), "tokens": len(valid_ids) - 1},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path(".cache/tinyshakespeare.txt"))
    parser.add_argument("--output", type=Path, default=Path("public/checkpoints"))
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.corpus.exists():
        args.corpus.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(SOURCE, args.corpus)
    corpus = args.corpus.read_bytes()
    if hashlib.sha256(corpus).hexdigest() != SOURCE_SHA:
        raise ValueError("Tiny Shakespeare corpus checksum does not match")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # The corpus is ASCII. Split chronologically, before fitting either tokenizer.
    cutoff = int(len(corpus) * 0.9)
    args.output.mkdir(parents=True, exist_ok=True)
    args.fixtures.mkdir(parents=True, exist_ok=True)
    runs = []
    for config in RUNS:
        fixture_path = args.fixtures / f'{config["id"]}-pytorch.json'
        runs.append(train_run(config, corpus[:cutoff], corpus[cutoff:], args.output, fixture_path))
    manifest = {"version": 1, "corpus": "Tiny Shakespeare", "corpusUrl": SOURCE, "corpusSha256": SOURCE_SHA, "runs": runs}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
