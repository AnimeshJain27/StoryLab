"""Generate fixed-seed top-p continuations for the StoryLab review openings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

import torch
from tokenizers import Tokenizer

from benchmarks.story_quality import MAX_NEW_TOKENS, OPENINGS
from src.model import StoryLabDecoder


SEEDS = (42, 123, 2027)
TEMPERATURE = 0.7
TOP_P = 0.9


def sample(logits, generator):
    probabilities = (logits.float().cpu() / TEMPERATURE).softmax(dim=-1)
    ranked, ids = probabilities.sort(descending=True)
    # Keep the token that first crosses the probability threshold.
    previous_mass = torch.cat((ranked.new_zeros(1), ranked.cumsum(dim=-1)[:-1]))
    ranked.masked_fill_(previous_mass >= TOP_P, 0)
    return ids[torch.multinomial(ranked, 1, generator=generator)].item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    lab = Path(os.environ["LAB"])
    tokenizer = Tokenizer.from_file(str(lab / "data/tokens/tokenizer.json"))
    eos = tokenizer.token_to_id("<|endofstory|>")
    if eos is None:
        raise ValueError("The tokenizer is missing the end-of-story token.")
    checkpoint = lab / "checkpoints/main-fresh/best.pt"
    model = StoryLabDecoder(vocab_size=tokenizer.get_vocab_size())
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to(args.device).eval()
    records = []
    for index, opening in enumerate(OPENINGS, start=1):
        prompt_ids = tokenizer.encode(opening).ids
        prompt = torch.tensor([prompt_ids], device=args.device)
        prompt_logits, prompt_cache = model.forward_cached(prompt)
        limit = min(MAX_NEW_TOKENS, model.context_length - len(prompt_ids))
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            logits, cache = prompt_logits, prompt_cache
            ending = []
            for step in range(limit):
                next_id = sample(logits[0, -1], generator)
                if next_id == eos:
                    break
                ending.append(next_id)
                if step + 1 < limit:
                    token = torch.tensor([[next_id]], device=args.device)
                    logits, cache = model.forward_cached(token, cache)
            records.append({
                "opening_id": index, "opening": opening, "seed": seed,
                "completion": tokenizer.decode(ending, skip_special_tokens=False),
            })
        print(f"Opening {index}/{len(OPENINGS)}", flush=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = lab / "runs" / f"story-sampling-{stamp}"
    output.mkdir()
    with checkpoint.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    result = {
        "run": "main-fresh", "checkpoint_sha256": checkpoint_hash,
        "device": args.device, "temperature": TEMPERATURE, "top_p": TOP_P,
        "max_new_tokens": MAX_NEW_TOKENS, "seeds": SEEDS, "samples": records,
    }
    (output / "completions.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()
