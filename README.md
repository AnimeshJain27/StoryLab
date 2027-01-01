# StoryLab

StoryLab is a 5.48-million-parameter language model trained from scratch to continue short stories. It pairs a PyTorch decoder with a local FastAPI app where you can write an opening, generate a continuation, and inspect how the model chose its first token.

Try an opening such as *Mira found a key inside a loaf of bread.* The demo shows the completion, first-token latency, decoding speed, and the top five candidates for the first token. It also shows the probability mass assigned to the rest of the vocabulary.

## Run StoryLab

The app runs locally at [http://localhost:8000](http://localhost:8000). Use the CPU Docker image or run natively with Apple MPS. Both use the same inference bundle, which contains the weights, tokenizer, model configuration, and a checksum manifest.

### Docker on CPU

Point the volume mount at an exported bundle.

```sh
docker build -t storylab .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "/absolute/path/to/bundle:/model:ro" storylab
```

### Native on Apple Silicon

In the project’s Apple Silicon Python environment, export the selected checkpoint once and start the server. See [Training](#training) for the commands that produce the checkpoint.

```sh
source scripts/ssd-env.sh
python -m pip install -r requirements-app.lock
python -m scripts.export_bundle --run main-fresh --output "$LAB/release/main-fresh-v1"
STORYLAB_BUNDLE="$LAB/release/main-fresh-v1" \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Set `STORYLAB_DEVICE=cpu` to force CPU execution. The service exposes readiness at `GET /health` and accepts generation requests at `POST /generate`. A request can ask for up to 64 new tokens, with a shared budget of 256 tokens for the opening and completion.

## How it works

A 4,096-entry byte-level BPE tokenizer converts text into token IDs. A decoder with six blocks and width 256 predicts the next token from the preceding tokens. The blocks use causal grouped-query attention with four query heads and two key/value heads, rotary position embeddings (RoPE), RMSNorm, and SwiGLU. The input embeddings and output projection share weights.

- **Temperature and top-p** control how the app picks tokens. Temperature 0 always chooses the highest-scoring token. Higher temperatures give lower-ranked tokens more chance, and top-p samples from the smallest group of tokens whose probabilities reach the chosen threshold.
- **The probability chart** uses the first-step logits before top-p filtering. In greedy mode, it shows the model probabilities at temperature 1 and marks the selected token. Moving the slider redraws the chart for the last opening.
- **The KV cache** stores the attention keys and values from earlier tokens. The model processes the whole opening for the first prediction, then can reuse those tensors and process one new token at a time.

## Training

StoryLab was trained on TinyStories by Ronen Eldan and Yuanzhi Li. The [data configuration](scripts/data_config.json) pins the dataset revision and tokenizer settings. The preparation script removes duplicate stories, reserves 2,000 stories for validation, and uses TinyStories’ official validation split as the held-out test set. [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)

The selected checkpoint, `main-fresh`, came from 15,000 optimizer updates: an initial pass over about 20.48 million packed tokens, a second pass over that data, and a pass over another 20.48 million tokens from fresh stories. Validation loss was used to select the weights.

To reproduce that path on Apple Silicon, start from a checkout on your mounted training drive and use Python 3.12. If the drive name differs from the default, set `STORYLAB_DRIVE` to its mount path before sourcing the setup script.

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

## Results and limitations

| Metric | StoryLab | Bigram baseline |
|---|---:|---:|
| Held-out test loss, nats per token | **2.1344** | 3.6772 |
| Held-out test perplexity | **8.452** | 39.534 |

Both models scored the same 4,888,547 test targets. StoryLab’s selected checkpoint reached **51.79% exact next-token accuracy** on the project’s validation split.

| Prompt length on Apple M4 | Decode without cache | Decode with cache | Speedup |
|---:|---:|---:|---:|
| 32 tokens | 805 tokens/s | 1,046 tokens/s | **1.30×** |
| 96 tokens | 611 tokens/s | 1,054 tokens/s | **1.72×** |
| 192 tokens | 397 tokens/s | 1,083 tokens/s | **2.73×** |

Throughput is the median of 10 trials per mode, using the same forced continuation and timing the 31 predictions after the first token. Median first-token latency was about 1.5–2.5 ms in both modes.

The model is useful for experimenting with text generation. It sometimes drops the opening’s premise, changes a character’s name, or repeats sentences. In a blind review of 20 greedy completions, the selected checkpoint developed the premise on 6 openings.

## Code and checks

- [Model and training](src/) contains the decoder, attention, training loop, and inference code.
- [App](app/) contains the FastAPI service and browser interface.
- [Scripts](scripts/) contains data preparation, bundle export, and the API check.

[GitHub Actions](https://github.com/AnimeshJain27/StoryLab/actions) builds the CPU image on pushes and pull requests. It uses a small random-weight model to verify generation, cache agreement, input validation, and missing-model handling.
