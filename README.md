# MiniGPT Lab

MiniGPT Lab is a research workspace for running miniature GPT checkpoints and inspecting how they tokenize, attend, and predict. Generation runs in a browser worker. The app ships two decoder-only transformers trained with PyTorch on Tiny Shakespeare.

[Open the live lab](https://minigpt-lab.candygecko256.chatgpt.site/)

![MiniGPT Lab playground on desktop](docs/screenshots/playground-desktop.png)

[Mobile playground](docs/screenshots/playground-mobile.png) · [Training dashboard](docs/screenshots/training-desktop.png)

## Run locally

Use Node.js 22.12 or newer.

```sh
npm ci
npm run dev
```

Open the URL printed by Vite. Trained weights and measurements are included, so running the lab requires only Node.js and a browser. Open the playground, select a checkpoint, and click **Generate**. Press **Ctrl+Enter** or **Command+Enter** from the prompt to generate with the keyboard.

## Checkpoints

| Checkpoint | Parameters | Layers | Heads | Context | Vocabulary | Training updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shakespeare · BPE | 378,720 | 3 | 4 | 64 | 384 | 1,500 |
| Shakespeare · Character | 108,416 | 2 | 4 | 64 | 66 | 950 |

The checkpoint manifest records the corpus checksum, vocabularies, model dimensions, optimizer settings, learning curves, and held-out evaluation. Binary checkpoints contain the exact little-endian Float32 parameters exported by PyTorch. The worker checks checkpoint size and verifies the SHA‑256 hash when browser Web Crypto is available.

The source corpus is [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), a public-domain Shakespeare excerpt distributed by char-rnn. Tokenizers learn from the first 90% of the corpus. The final 10% is held out. Training charts use fixed diagnostic batches. The evaluation table covers the full held-out split, predicting each target token once with positions reset per context chunk. Loss is reported in nats per token. Perplexity uses each checkpoint’s tokenization unit.

Generation maintains key and value caches inside its 64-token window. The worker rebuilds the context with new positions as the window slides. It applies temperature, repetition penalty, top-k, and then nucleus sampling to the final-position logits. The attention inspector reports pre-sampling probabilities and the actual normalized causal matrix for the chosen layer and head.

## Reproduce training

The shipped checkpoints were produced with Python 3.12, CPU PyTorch 2.15.0, NumPy 2.5.4, and two CPU threads. The trainer downloads the corpus, verifies its checksum, fits the tokenizers on the training partition, and exports weights, training records, and reference logits. Exact throughput depends on local hardware.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'numpy==2.5.4'
python scripts/train.py
```

Pass `--corpus /path/to/input.txt` to use a previously downloaded copy. The checksum must match the manifest.

## Verify and build

```sh
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

The unit tests compare browser runtime logits against saved PyTorch logits and exercise tokenizer round trips, sampling, attention normalization, and checkpoint integrity. The browser suite tests seeded generation, Stop, Copy, reset, navigation, chart and attention controls, error recovery, offline generation, responsive layout, and automated WCAG checks.

To run the browser tests against a hosted build, set `LAB_URL` to its origin. Use `LAB_CHROMIUM` to select a local Chromium executable. Set `LAB_CAPTURE=1` while running the suite to refresh the README screenshots.

## Hosting

Serve `dist/` over HTTPS with its `checkpoints/` and `assets/` directories intact. The app uses hash navigation so it can run on static hosting. Set `VITE_REPOSITORY_URL` before building a fork to point the header and documentation to the fork’s repository. The app keeps prompts, generated output, and computations in the browser.
