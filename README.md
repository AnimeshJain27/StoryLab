# StoryLab

StoryLab is a 5,475,584-parameter language model that completes short stories. The local demo shows generation speed and the probability distribution for the first predicted token.

The model served by the demo scored **8.452 test perplexity**, compared with **39.534 for the bigram** on the same 4,888,547 targets. On the M4, the KV cache improved decoding throughput by **1.30×, 1.72×, and 2.73×** at 32, 96, and 192 prompt tokens. The model can lose track of the opening’s premise and repeat actions. [Held-out metrics](results/test-main-fresh-mps.json) · [Evaluation charts](results/day08-charts.pdf)

## Run the local demo

Run from the project directory on the mounted SSD. The demo uses the validation-selected `main-fresh` checkpoint.

```sh
source scripts/ssd-env.sh
python -m pip install -r requirements-app.lock
# Export once if the bundle has not been created.
python -m scripts.export_bundle --run main-fresh --output "$LAB/release/main-fresh-v1"
STORYLAB_BUNDLE="$LAB/release/main-fresh-v1" python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [StoryLab on localhost](http://127.0.0.1:8000). A temperature of zero selects greedy decoding. In this mode the chart shows the model probabilities at temperature 1 and marks the greedy pick. Move the temperature slider after generation to recompute the chart from the saved first-step logits. The chart shows the distribution before top-p filtering. The generated token count includes the end marker when the model emits it.

The service selects MPS automatically on the Mac. Set `STORYLAB_DEVICE=cpu` to verify the CPU path. In a second Terminal, run `python3 scripts/smoke_api.py` to check readiness, generation, cache agreement, and invalid inputs.

GitHub Actions builds the CPU Docker image and mounts a random-weight fixture at `/model` for its smoke check. With an exported bundle, the same image can serve the trained model on a Docker host.

```sh
docker build -t storylab .
docker run --rm -p 127.0.0.1:8000:8000 -v "$LAB/release/main-fresh-v1:/model:ro" storylab
```

## Days 1 and 2

The checkout is on the mounted `Books+Docs` drive. Run from the repository root in a fresh shell. The environment, data, caches, training state and local releases live under the ignored `.storylab/` directory.

```sh
source scripts/ssd-env.sh
# First setup, if the environment does not exist yet.
python3.12 -m venv --copies "$LAB/venv"
source scripts/ssd-env.sh
python -m pip install -r requirements-macos-arm64.lock
python scripts/smoke.py --device cpu
python scripts/smoke.py --device mps
python scripts/prepare_data.py holdouts
python scripts/prepare_data.py tokens
```

The lock targets Python 3.12 on Apple Silicon. TinyStories is streamed from the commit in [configs/data.json](configs/data.json). Its official validation split supplies the final test set. Seed 42 controls the shuffled training stream. The first 2,000 unique training documents after excluding test matches become validation. Whitespace-normalized SHA-256 hashes determine membership, and the tokenizer sees the original text of a fixed sample from the remaining training set.

The commands write split manifests and packed IDs under `$LAB/data`. The final packed training set stops at the last whole story that fits within 20.48 million tokens. Adjacent targets include transitions across end-of-story markers. Later decoder evaluation should score each of those same targets exactly once, including the final partial window. The held-out test is reserved for Day 8.

TinyStories is attributed to Ronen Eldan and Yuanzhi Li. Its dataset card lists CDLA-Sharing-1.0. [Dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)
