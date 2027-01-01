"""Measure time to first token and decode throughput with and without the KV cache."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from src.model import StoryLabDecoder


PROMPT_LENGTHS = (32, 96, 192)
DECODE_STEPS = 32
TRIALS = 10


def timed_decode(model, prefixes, steps, cached):
    torch.mps.synchronize()
    started = perf_counter()
    if cached:
        logits, cache = model.forward_cached(prefixes[0])
    else:
        logits = model(prefixes[0])
    first_id = logits[:, -1].argmax(dim=-1).item()
    torch.mps.synchronize()
    first_token_ms = (perf_counter() - started) * 1000

    started = perf_counter()
    selected = []
    for prefix, next_input in zip(prefixes[1:], steps, strict=True):
        if cached:
            logits, cache = model.forward_cached(next_input, cache)
        else:
            logits = model(prefix)
        selected.append(logits[:, -1].argmax(dim=-1))
    torch.mps.synchronize()
    seconds = perf_counter() - started

    return first_token_ms, seconds, (first_id, torch.cat(selected).tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Checkpoint directory name under LAB.")
    args = parser.parse_args()

    lab = Path(os.environ["LAB"])
    checkpoint = lab / "checkpoints" / args.run / "best.pt"
    model = StoryLabDecoder()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to("mps").eval()
    count = max(PROMPT_LENGTHS) + DECODE_STEPS - 1
    packed = np.fromfile(lab / "data" / "tokens" / "validation.bin", dtype="<u2", count=count)
    if len(packed) != count:
        raise ValueError(f"Expected at least {count} validation token IDs.")
    tokens = torch.from_numpy(packed.astype(np.int64)).unsqueeze(0).to("mps")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = lab / "runs" / f"cache-speed-{stamp}.csv"
    fields = (
        "run", "device", "prompt_ids", "trial", "order", "cache", "first_token_ms",
        "decode_tokens", "decode_seconds", "decode_tokens_per_second",
    )
    print(f"MPS checkpoint: {checkpoint}", flush=True)
    print(f"{TRIALS} trials per mode and prompt, replaying {DECODE_STEPS} prediction steps.", flush=True)

    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()

        for length in PROMPT_LENGTHS:
            prefixes = [tokens[:, :length + step] for step in range(DECODE_STEPS)]
            steps = [prefix[:, -1:] for prefix in prefixes[1:]]
            for cached in (False, True):
                timed_decode(model, prefixes, steps, cached)

            rows = {False: [], True: []}
            for trial in range(1, TRIALS + 1):
                modes = (False, True) if trial % 2 else (True, False)
                selected_ids = []
                for order, cached in enumerate(modes, 1):
                    first_ms, seconds, selected = timed_decode(model, prefixes, steps, cached)
                    selected_ids.append(selected)
                    rate = len(steps) / seconds
                    rows[cached].append((first_ms, rate))
                    writer.writerow({
                        "run": args.run,
                        "device": "mps",
                        "prompt_ids": length,
                        "trial": trial,
                        "order": order,
                        "cache": "on" if cached else "off",
                        "first_token_ms": first_ms,
                        "decode_tokens": len(steps),
                        "decode_seconds": seconds,
                        "decode_tokens_per_second": rate,
                    })
                if selected_ids[0] != selected_ids[1]:
                    raise RuntimeError(f"Greedy selections differ at prompt length {length}, trial {trial}.")
                output.flush()

            first_off, first_on = (median(ms for ms, _ in rows[mode]) for mode in (False, True))
            rate_off, rate_on = (median(rate for _, rate in rows[mode]) for mode in (False, True))
            print(
                f"{length:3d} prompt IDs | first token off/on {first_off:.2f}/{first_on:.2f} ms | "
                f"decode off/on {rate_off:.1f}/{rate_on:.1f} tokens/s | speedup {rate_on/rate_off:.2f}x",
                flush=True,
            )

    print(f"CSV: {path}")


if __name__ == "__main__":
    main()
