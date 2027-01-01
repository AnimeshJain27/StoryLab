# StoryLab

**[Try the live demo](https://storylab-demo-omega.vercel.app)** · [Architecture](#architecture) · [Training](#training) · [Results](#results-and-limitations)

StoryLab is a **5.48-million-parameter Transformer** trained from scratch on TinyStories. Write a story opening and watch a decoder built in PyTorch turn it into a continuation, one token at a time. The FastAPI demo shows the first prediction, time to first token, and decoding speed.

Try *Mira found a key inside a loaf of bread.* Set temperature to zero to get a repeatable continuation. Then try temperature 0.8 and top-p 0.9 a few times. Which stories explain what the key unlocks?

## Architecture

The [decoder](src/model.py) processes up to **256 tokens** at once. Each position starts as a vector of 256 numbers. Six independently trained blocks refine those vectors while preserving their shape.

![Tokenization, 256-dimensional embeddings, six decoder blocks and 4,096 output scores](.github/model.png)

The embedding table doubles as the output projection. Reading a token looks up a row. Predicting a token compares the final vector with every row to produce scores called **logits**. Sharing this matrix saves 1,048,576 parameters.

### Inside one decoder block

Each [block](src/decoder.py) has two residual connections. The first adds information from the preceding context. The second transforms each position independently. Each branch normalizes its input with RMSNorm and adds its result back to the original input.

![Query heads share keys and values in pairs. The feed-forward layer expands from 256 to 704 features and returns to 256.](.github/block.png)

| Component | What it does |
|---|---|
| RMSNorm | Rescales each vector by its root mean square and applies learned gains before each branch and once after the stack. |
| [Grouped-query attention](src/attention.py) | Each head has 64 features. Query heads 1 and 2 share one key/value pair, and heads 3 and 4 share the other. This halves the stored keys and values compared with four independent pairs. |
| Rotary position embeddings (RoPE) | Rotate queries and keys by position so their dot products reflect relative distance. Values stay unchanged. |
| Causal mask | Lets a position attend to itself and earlier tokens. This keeps the answer hidden when training on many positions at once. |
| SwiGLU | Multiplies a SiLU-activated gate by a second projection, then projects the 704 features back to 256. |

**Parameter count** = 1,048,576 shared embedding weights + 6 × 737,792 per block + 256 final normalization gains = **5,475,584**.

## Generation

The demo generates up to 64 new tokens within a shared 256-token budget for the opening and continuation.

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

## Code and checks

- [Model and training](src/) contains the decoder, attention, training loop, and inference code.
- [Scripts](scripts/) contains data preparation, bundle export, and the API check.

[GitHub Actions](https://github.com/AnimeshJain27/StoryLab/actions) builds the CPU image on pushes and pull requests. It uses a small random-weight model to verify generation, cache agreement, input validation, and missing-model handling.

## Licensing

The StoryLab source code is available under the [MIT License](LICENSE). The [model weights, tokenizer and configuration](https://huggingface.co/Animesh2703/StoryLab-5.48M/tree/d77cb37d08c480534d2457bcf384c25de69da240) are licensed under [Apache 2.0](https://huggingface.co/Animesh2703/StoryLab-5.48M/blob/d77cb37d08c480534d2457bcf384c25de69da240/LICENSE). The model repository requires access.

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md) by Ronen Eldan and Yuanzhi Li is licensed separately under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
