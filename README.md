# StoryLab

StoryLab is a 5.48-million-parameter Transformer that completes short story openings. A browser interface lets you adjust sampling, inspect the first-token probabilities, and measure the effect of the KV cache.

## Run the demo

StoryLab is a self-hosted app. Run the service on your machine and open [http://localhost:8000](http://localhost:8000). The Docker image uses the CPU. You’ll need an exported inference bundle containing model weights, tokenizer, and configuration.

```sh
docker build -t storylab .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "/absolute/path/to/bundle:/model:ro" storylab
```

If you have the project’s Apple Silicon environment and trained checkpoint, export the bundle and run natively with MPS:

```sh
source scripts/ssd-env.sh
python -m pip install -r requirements-app.lock
# Export once per bundle.
python -m scripts.export_bundle --run main-fresh --output "$LAB/release/main-fresh-v1"
STORYLAB_BUNDLE="$LAB/release/main-fresh-v1" \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Enter a story opening and select **Generate story**. Temperature 0 picks the highest-scoring token, while the chart shows probabilities at temperature 1 and marks that pick.

## Evaluation

| Metric | Result |
|---|---:|
| Held-out test perplexity | 8.452 |
| Bigram baseline test perplexity | 39.534 |
| Cached decoding speedup at 32, 96, and 192 prompt tokens on Apple M4 | 1.30×, 1.72×, 2.73× |

Both models were scored on the same 4,888,547 test targets. StoryLab can lose track of the opening’s premise or repeat actions. [Test results](results/test-main-fresh-mps.json) · [Benchmark charts](results/evaluation-charts.pdf)

## Project

The model was trained on TinyStories by Ronen Eldan and Yuanzhi Li. Dataset revision and split settings are in [configs/data.json](configs/data.json). [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)

[GitHub Actions](https://github.com/AnimeshJain27/StoryLab/actions) runs the CPU container checks on pushes and pull requests. It builds the image and checks generation, input validation, and missing-model handling with a small random-weight model.
