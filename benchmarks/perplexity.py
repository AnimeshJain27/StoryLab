"""Score the validation-selected checkpoint and the training bigram on test IDs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_data import score_bigram
from src.model import StoryLabDecoder
from src.train import CONTEXT, score_decoder


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run containing the selected best.pt.")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("--run must be a checkpoint directory name.")

    lab = Path(os.environ["LAB"])
    data = lab / "data" / "tokens"
    checkpoint = lab / "checkpoints" / args.run / "best.pt"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["data_config"]
    tokenizer_hash = sha256(data / "tokenizer.json")
    if tokenizer_hash != manifest["tokenizer_sha256"] or config["context_length"] != CONTEXT:
        raise RuntimeError("Tokenizer or context length differs from the packed-data manifest.")

    test = np.memmap(data / "test.bin", mode="r", dtype="<u2")
    if len(test) != manifest["splits"]["test"]["tokens"]:
        raise RuntimeError("Packed test size differs from the manifest.")

    print("Counting bigrams on training IDs and scoring the test targets...", flush=True)
    bigram = score_bigram(data, config["vocab_size"], split="test")

    device = torch.device(args.device)
    print(f"Scoring {checkpoint} on {device}...", flush=True)
    decoder = StoryLabDecoder(vocab_size=config["vocab_size"])
    decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    decoder = decoder.to(device).eval()
    nll, targets = score_decoder(decoder, test, device)
    if targets != bigram["targets"] or targets != len(test) - 1:
        raise RuntimeError("Expected both models to score every adjacent test target once.")

    loss = nll / targets
    result = {
        "split": "test",
        "dataset": config["dataset"],
        "dataset_revision": config["revision"],
        "tokenizer_sha256": tokenizer_hash,
        "checkpoint_run": args.run,
        "checkpoint_sha256": sha256(checkpoint),
        "device": args.device,
        "context_length": CONTEXT,
        "bigram": bigram,
        "decoder": {"targets": targets, "loss_nats": loss, "perplexity": math.exp(loss)},
    }

    path = Path("results") / f"test-{args.run}-{args.device}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Test targets per model: {targets:,}")
    print(f"Bigram  | loss {bigram['loss_nats']:.4f} | perplexity {bigram['perplexity']:.3f}")
    print(f"Decoder | loss {loss:.4f} | perplexity {math.exp(loss):.3f}")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
