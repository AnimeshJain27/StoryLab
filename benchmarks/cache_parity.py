"""Compare cached and full-prefix logits on one trained checkpoint."""

import argparse
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from src.model import StoryLabDecoder


ATOL = 1e-4
RTOL = 1e-4


def compare_logits(cached, full):
    torch.testing.assert_close(cached, full, atol=ATOL, rtol=RTOL)
    return (cached - full).abs().max().item()


def check_cache_shape(model, cache, tokens):
    assert len(cache) == len(model.blocks)
    for block, (keys, values) in zip(model.blocks, cache, strict=True):
        attention = block.attention
        expected = (tokens.shape[0], attention.kv_heads, tokens.shape[1], attention.head_width)
        assert keys.shape == values.shape == expected


def check_fixed_sequence(model, tokens, prompt_length):
    prefix = tokens[:, :prompt_length]
    cached, cache = model.forward_cached(prefix)
    worst = compare_logits(cached, model(prefix))
    check_cache_shape(model, cache, prefix)

    for end in range(prompt_length + 1, tokens.shape[1] + 1):
        prefix = tokens[:, :end]
        cached, cache = model.forward_cached(prefix[:, -1:], cache)
        worst = max(worst, compare_logits(cached, model(prefix)[:, -1:]))
        check_cache_shape(model, cache, prefix)

    return worst


def check_greedy_story(model, tokenizer, device):
    prompt = "Mira found a key inside a loaf of bread."
    eos = tokenizer.token_to_id("<|endofstory|>")
    prefix = torch.tensor([tokenizer.encode(prompt).ids], device=device)
    cached, cache = model.forward_cached(prefix)
    worst = 0.0

    for _ in range(16):
        full = model(prefix)[:, -1:]
        worst = max(worst, compare_logits(cached[:, -1:], full))
        next_token = full.argmax(dim=-1)
        torch.testing.assert_close(cached[:, -1:].argmax(dim=-1), next_token)
        if next_token.item() == eos:
            break
        prefix = torch.cat((prefix, next_token), dim=1)
        cached, cache = model.forward_cached(next_token, cache)

    return worst, tokenizer.decode(prefix[0].tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()

    lab = Path(os.environ["LAB"])
    checkpoint = lab / "checkpoints" / args.run / "best.pt"
    tokenizer = Tokenizer.from_file(str(lab / "data" / "tokens" / "tokenizer.json"))
    device = torch.device(args.device)
    model = StoryLabDecoder(vocab_size=tokenizer.get_vocab_size())
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    print(f"{device}: loaded {checkpoint}", flush=True)

    generator = torch.Generator().manual_seed(42)
    tokens = torch.randint(
        tokenizer.get_vocab_size(), (1, model.context_length), generator=generator
    ).to(device)

    for prompt_length in (1, 96, model.context_length - 4):
        end = prompt_length + 4
        worst = check_fixed_sequence(model, tokens[:, :end], prompt_length)
        print(f"Prompt {prompt_length}, through position {end - 1}: max logit difference {worst:.3g}")

    worst = check_fixed_sequence(model, tokens[:, :5], prompt_length=1)
    print(f"New request after long prompt: max logit difference {worst:.3g}")

    worst, story = check_greedy_story(model, tokenizer, device)
    print(f"Greedy story: matching token IDs, max logit difference {worst:.3g}")
    print(story)
    print(f"Cache parity passed (atol={ATOL:g}, rtol={RTOL:g}).")


if __name__ == "__main__":
    main()
