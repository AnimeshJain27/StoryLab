# StoryLab

**[Try the live demo](https://storylab-demo-omega.vercel.app)** · [Architecture](#architecture) · [Training](#training) · [Results](#results-and-limitations) · [Run locally](#run-locally)

StoryLab is a **5.48-million-parameter Transformer** trained from scratch on TinyStories. Write a story opening and watch a decoder built in PyTorch turn it into a continuation, one token at a time. The FastAPI demo shows the first prediction, time to first token, and decoding speed.

Try *Mira found a key inside a loaf of bread.* Set temperature to zero to get a repeatable continuation. Then try temperature 0.8 and top-p 0.9 a few times. Which stories explain what the key unlocks?

## Architecture

The [decoder](src/model.py) processes up to **256 tokens** at once. Each position starts as a vector of 256 numbers. Six independently trained blocks refine those vectors while preserving their shape.

```mermaid
flowchart TD
    A["Story opening"] --> B["Byte-level BPE • 4,096 tokens in vocabulary"]
    B --> C["Token embedding • 256 features per position"]
    C --> D["6 decoder blocks"]
    D --> E["Final RMSNorm"]
    E --> F["Output projection • 4,096 logits per position"]
    C -. "shared weight matrix" .-> F
    F --> G["Training • score every position"]
    F --> H["Generation • use the last position"]
    G --> I["Cross-entropy against the next token"]
    H --> J["Greedy choice or top-p sampling"]
    J --> K["Append token and repeat until EOS or limit"]
```

The embedding table doubles as the output projection. Reading a token looks up a row. Predicting a token compares the final vector with every row to produce scores called **logits**. Sharing this matrix saves 1,048,576 parameters.

### Inside one decoder block

Each [block](src/decoder.py) has two residual connections. The first adds information from the preceding context. The second transforms each position independently. The arrows that bypass each branch carry its input directly to the addition.

```mermaid
flowchart TD
    X["Block input • width 256"] --> N["RMSNorm"]
    N --> Q["4 query heads • RoPE"]
    N --> K["2 key heads • RoPE"]
    N --> V["2 value heads"]
    Q --> A["Causal grouped-query attention"]
    K --> A
    V --> A
    A --> O["Merge heads and project to 256"]
    O --> R1((Add))
    X --> R1
    R1 --> M["RMSNorm"]
    M --> G["Gate • 256 to 704 • SiLU"]
    M --> U["Up projection • 256 to 704"]
    G --> P["Elementwise product"]
    U --> P
    P --> W["Down projection • 704 to 256"]
    W --> R2((Add))
    R1 --> R2
    R2 --> Y["Block output • width 256"]
```

| Component | What it does |
|---|---|
| RMSNorm | Rescales each vector by its root mean square and applies learned gains before each branch and once after the stack. |
| [Grouped-query attention](src/attention.py) | Each head has 64 features. Query heads 1 and 2 share one key/value pair, and heads 3 and 4 share the other. This halves the stored keys and values compared with four independent pairs. |
| Rotary position embeddings (RoPE) | Rotate queries and keys by position so their dot products reflect relative distance. Values stay unchanged. |
| Causal mask | Lets a position attend to itself and earlier tokens. This keeps the answer hidden when training on many positions at once. |
| SwiGLU | Multiplies a SiLU-activated gate by a second projection, then projects the 704 features back to 256. |

**Parameter count** = 1,048,576 shared embedding weights + 6 × 737,792 per block + 256 final normalization gains = **5,475,584**.

## Generation

- **Temperature and top-p** control how the app picks tokens. Temperature 0 always chooses the highest-scoring token. Higher temperatures give lower-ranked tokens more chance, and top-p samples from the smallest group of tokens whose probabilities reach the chosen threshold.
- **The probability chart** uses the first-step logits before top-p filtering. In greedy mode, it shows the model probabilities at temperature 1 and marks the selected token. Moving the slider redraws the chart for the last opening.
- **The KV cache** stores the attention keys and values from earlier tokens. The model processes the whole opening for the first prediction, then can reuse those tensors and process one new token at a time.

## Training

StoryLab was trained on TinyStories by Ronen Eldan and Yuanzhi Li. The [data configuration](scripts/data_config.json) pins the dataset revision and tokenizer settings. The preparation script removes duplicate stories, reserves 2,000 stories for validation, and uses TinyStories’ official validation split as the held-out test set. [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)

The [training loop](src/train.py) shifts each input window by one token to form its targets. For example, given token IDs `[420, 439, 259, 391]`, the model receives `[420, 439, 259]` and learns to predict `[439, 259, 391]`. Cross-entropy measures how much probability it gave each correct next token.

- **AdamW** uses β₁ = 0.9 and β₂ = 0.95. Weight decay is 0.1 for matrices and zero for normalization gains.
- **Gradient accumulation** combines four microbatches of four 256-token windows, giving 4,096 next-token targets per update. The loop clips the gradient norm to 1.0 before each optimizer step.
- **Checkpointing** saves the latest training state for resuming and keeps the best validation checkpoint separately. Each extension carries forward the optimizer state.

### Training progress

All three stages used the same tokenizer and validation split. Each stage processed 20.48 million next-token targets. The second stage reused the first set of stories, and the third introduced fresh stories.

| Data | Cumulative updates | Learning rate schedule | End validation loss ↓ |
|---|---:|---|---:|
| Original stories | 5,000 | 250-step warmup to 3e-4, cosine decay to 3e-5 | 2.3477 |
| Original stories again | 10,000 | Cosine decay from 3e-5 to 1e-5 | 2.2727 |
| Fresh stories | 15,000 | 250-step warmup from 1e-5 to 1e-4, cosine decay to 1e-5 | **2.1542** |

The demo uses the best checkpoint from `main-fresh`. Validation loss fell by 0.0750 on the repeated data and by another 0.1185 in the fresh stage. The learning rate also changed, so this comparison cannot isolate the effect of fresh data.

## Results and limitations

| Metric | StoryLab | Bigram baseline |
|---|---:|---:|
| Held-out test loss, nats per token | **2.1344** | 3.6772 |
| Held-out test perplexity | **8.452** | 39.534 |

Both models scored the same 4,888,547 test targets. StoryLab’s selected checkpoint reached **51.79% exact next-token accuracy** on the project’s validation split.

| Prompt length | Decode without cache | Decode with cache | Speedup |
|---:|---:|---:|---:|
| 32 tokens | 805 tokens/s | 1,046 tokens/s | **1.30×** |
| 96 tokens | 611 tokens/s | 1,054 tokens/s | **1.72×** |
| 192 tokens | 397 tokens/s | 1,083 tokens/s | **2.73×** |

These local MPS measurements are separate from the hosted CPU demo. Throughput is the median of 10 trials per mode, using the same forced continuation and timing the 31 predictions after the first token. Median first-token latency was about 1.5–2.5 ms in both modes.

The model is useful for experimenting with text generation. It sometimes drops the opening’s premise, changes a character’s name, or repeats sentences. In a blind review of 20 greedy completions, the selected checkpoint developed the premise on 6 openings.

## Run locally

The local server listens at [http://localhost:8000](http://localhost:8000). Use the CPU Docker image or run natively with Apple MPS. Both use the same inference bundle, which contains the weights, tokenizer, model configuration, and a checksum manifest.

### Docker on CPU

Point the volume mount at an exported bundle.

```sh
docker build -t storylab .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "/absolute/path/to/bundle:/model:ro" storylab
```

### Native Python

After setting up the training environment, export the selected checkpoint once and start the server. See [Reproduce training](#reproduce-training) for the commands that produce the checkpoint.

```sh
source scripts/ssd-env.sh
python -m pip install -r requirements-app.lock
python -m scripts.export_bundle --run main-fresh --output "$LAB/release/main-fresh-v1"
STORYLAB_BUNDLE="$LAB/release/main-fresh-v1" \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Set `STORYLAB_DEVICE=cpu` to force CPU execution. The service exposes readiness at `GET /health` and accepts generation requests at `POST /generate`. A request can ask for up to 64 new tokens, with a shared budget of 256 tokens for the opening and completion.

### Reproduce training

To use the included macOS arm64 dependency lock, start from a checkout on your mounted training drive and use Python 3.12. If the drive name differs from the default, set `STORYLAB_DRIVE` to its mount path before sourcing the setup script.

```sh
source scripts/ssd-env.sh
python3.12 -m venv --copies "$LAB/venv"
source scripts/ssd-env.sh
python -m pip install -r requirements-macos-arm64.lock

USE_TORCH=0 python scripts/prepare_data.py holdouts
USE_TORCH=0 python scripts/prepare_data.py tokens
python -m src.train --run main --steps 5000
python -m src.train --extend-from main --run main-epoch2 --steps 5000
USE_TORCH=0 python scripts/prepare_data.py fresh
python -m src.train --extend-from main-epoch2 --run main-fresh --fresh-data --steps 5000
```

## Code and checks

- [Model and training](src/) contains the decoder, attention, training loop, and inference code.
- [App](app/) contains the FastAPI service and browser interface.
- [Scripts](scripts/) contains data preparation, bundle export, and the API check.

[GitHub Actions](https://github.com/AnimeshJain27/StoryLab/actions) builds the CPU image on pushes and pull requests. It uses a small random-weight model to verify generation, cache agreement, input validation, and missing-model handling.
