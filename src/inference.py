"""Load a versioned inference bundle and generate with the StoryLab decoder."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .model import StoryLabDecoder


BUNDLE_FILES = ("config.json", "tokenizer.json", "weights.pt")


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass
class InferenceBundle:
    model: StoryLabDecoder
    tokenizer: Tokenizer
    eos_id: int
    revision: str
    device: torch.device

    @classmethod
    def load(cls, path, device):
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != 1:
            raise ValueError("Unsupported bundle format.")
        for name in BUNDLE_FILES:
            if file_digest(path / name) != manifest["sha256"][name]:
                raise ValueError(f"Checksum mismatch for {name}.")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if tokenizer.get_vocab_size() != config["vocab_size"]:
            raise ValueError("Tokenizer and model vocabulary sizes differ.")
        eos = tokenizer.token_to_id("<|endofstory|>")
        if eos is None or eos != config["eos_id"]:
            raise ValueError("Tokenizer and model end-of-story IDs differ.")
        if config["context_length"] != StoryLabDecoder.context_length:
            raise ValueError("Unsupported model context length.")
        model = StoryLabDecoder(**{
            key: config[key] for key in ("vocab_size", "width", "hidden_width", "layers")
        })
        weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        return cls(model.to(device).eval(), tokenizer, eos, manifest["revision"], device)

    def label_token(self, token_id):
        decoded = self.tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded or not decoded:
            return f"{self.tokenizer.id_to_token(token_id)!r} (byte piece)"
        return repr(decoded)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature, top_p, use_cache):
        prompt_ids = self.tokenizer.encode(prompt).ids
        if not prompt.strip() or not prompt_ids:
            raise ValueError("Enter a non-blank story opening.")
        if len(prompt_ids) + max_new_tokens > self.model.context_length:
            raise ValueError(
                f"Prompt uses {len(prompt_ids)} tokens. Prompt and requested completion "
                f"must fit within {self.model.context_length} tokens."
            )

        tokens = torch.tensor([prompt_ids], device=self.device)
        if self.device.type == "mps":
            torch.mps.synchronize()
        started = perf_counter()
        if use_cache:
            raw, cache = self.model.forward_cached(tokens)
        else:
            raw = self.model(tokens)
        first_logits = raw[0, -1].float().cpu()
        next_id = select_token(first_logits, temperature, top_p)
        first_finished = perf_counter()

        generated = [next_id]
        while next_id != self.eos_id and len(generated) < max_new_tokens:
            newest = torch.tensor([[next_id]], device=self.device)
            if use_cache:
                raw, cache = self.model.forward_cached(newest, cache)
            else:
                tokens = torch.cat((tokens, newest), dim=1)
                raw = self.model(tokens)
            next_id = select_token(raw[0, -1].float().cpu(), temperature, top_p)
            generated.append(next_id)
        elapsed_decode = perf_counter() - first_finished
        probability_temperature = temperature or 1.0
        first_probs = probabilities(first_logits, probability_temperature)
        candidates = torch.argsort(first_logits, descending=True, stable=True)[:5].tolist()
        return {
            "text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated),
            "first_token_ms": (first_finished - started) * 1000,
            "decode_tokens_per_second": (len(generated) - 1) / elapsed_decode if len(generated) > 1 else None,
            "stop_reason": "end_of_story" if next_id == self.eos_id else "token_limit",
            "device": self.device.type,
            "revision": self.revision,
            "selected_first_id": generated[0],
            "probability_temperature": probability_temperature,
            "first_logits": first_logits.tolist(),
            "candidates": [
                {"id": index, "label": self.label_token(index), "probability": first_probs[index].item()}
                for index in candidates
            ],
            "remaining_mass": max(0.0, 1 - first_probs[candidates].sum().item()),
        }


def probabilities(logits, temperature):
    return ((logits - logits.max()) / temperature).softmax(dim=0)


def select_token(logits, temperature, top_p):
    if temperature == 0:
        return logits.argmax().item()
    probs = probabilities(logits, temperature)
    if top_p == 1:
        return torch.multinomial(probs, 1).item()
    ranked, ids = probs.sort(descending=True)
    previous_mass = torch.cat((ranked.new_zeros(1), ranked.cumsum(dim=0)[:-1]))
    ranked.masked_fill_(previous_mass >= top_p, 0)
    return ids[torch.multinomial(ranked, 1)].item()
