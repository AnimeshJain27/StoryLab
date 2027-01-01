"""Fine-tune StoryLab on TinyStories continuations conditioned on their openings."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from .model import StoryLabDecoder
from .train import make_optimizer, save_verified


BATCH_SIZE = 8
IGNORE = -100
WORD = re.compile(r"[A-Za-z]+")
SENTENCE = re.compile(r"[.!?](?=\s|$)")
GENERIC = set("""
after again always another around asked back because before being better came could
cried decided down each excited felt find first found friend friends from gave girl
girls glad good great happy have heard help here just knew know like little looked
looking loved made make many more mother much must name named next nice once only
other over people play played really said scared should smiled some something started
still story take tell than that their them then there these they things this time
together took tried very walk wanted went were what when where which while will with
would years your
""".split())


def premise_recurrence(opening, continuation):
    words = WORD.findall(opening)
    anchors = {word for word in words[1:] if word.islower() and len(word) >= 4 and word not in GENERIC}
    body = re.split(r"\b(?:the moral of the story|the end)\b", continuation, maxsplit=1, flags=re.I)[0]
    body_words = WORD.findall(body.lower())
    midpoint = len(body_words) // 2
    ending_start = 2 * len(body_words) // 3
    if len(anchors & set(body_words)) < 2 or not (
        anchors & set(body_words[:midpoint]) & set(body_words[ending_start:])
    ):
        return False
    repeated_phrases = Counter(zip(*(body_words[offset:] for offset in range(6))))
    return all(count <= 2 for count in repeated_phrases.values())


def make_pairs(directory, split, tokenizer, eos, limit, context, *, sustained=False):
    packed = np.memmap(directory / f"{split}.bin", mode="r", dtype="<u2")
    inputs = []
    labels = []
    offset = 0
    with (directory / f"{split}.jsonl").open(encoding="utf-8") as index:
        for line in index:
            length = json.loads(line)["tokens"]
            token_ids = packed[offset : offset + length].tolist()
            offset += length
            if len(token_ids) != length or not token_ids or token_ids[-1] != eos:
                raise ValueError(f"Invalid story boundaries in {directory / split}.")
            if not 45 <= length <= context + 1:
                continue

            story = tokenizer.decode(token_ids[:-1], skip_special_tokens=False)
            boundary = SENTENCE.search(story)
            if boundary is None:
                continue
            opening = story[:boundary.end()]
            opening_words = WORD.findall(opening.lower())
            if not 8 <= len(opening_words) <= 32:
                continue
            anchors = {word for word in opening_words[1:] if len(word) >= 4 and word not in GENERIC}
            continuation = story[boundary.end():]
            later = set(WORD.findall(continuation.lower()))
            if not (anchors & later):
                continue
            if sustained and not premise_recurrence(opening, continuation):
                continue

            prompt_ids = tokenizer.encode(opening).ids
            prompt_length = len(prompt_ids)
            if (
                prompt_length == 0
                or length - prompt_length < 25
                or token_ids[:prompt_length] != prompt_ids
            ):
                continue

            x = np.full(context, eos, dtype=np.int64)
            y = np.full(context, IGNORE, dtype=np.int64)
            x[:length - 1] = token_ids[:-1]
            # Target position p-1 predicts token p, the first token after the opening.
            y[prompt_length - 1 : length - 1] = token_ids[prompt_length:]
            inputs.append(x)
            labels.append(y)
            if len(inputs) == limit:
                break
    if len(inputs) < limit:
        raise ValueError(f"Found only {len(inputs)} of {limit} required pairs in {split}.")
    return np.stack(inputs), np.stack(labels)


def batch_loss(model, pair_data, indices, device):
    inputs, labels = pair_data
    x = torch.from_numpy(inputs[indices]).to(device)
    targets = labels[indices]
    y = torch.from_numpy(targets).to(device)
    count = np.count_nonzero(targets != IGNORE)
    logits = model(x)
    loss = F.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum"
    )
    return loss, count


def read_curated_pairs(path, tokenizer, eos, context):
    splits = {"train": ([], []), "validation": ([], [])}
    seen = set()
    with path.open(encoding="utf-8", newline="") as file:
        for line, row in enumerate(csv.DictReader(file, delimiter="\t"), start=2):
            split = row["split"]
            opening = row["opening"].strip()
            continuation = row["continuation"].strip()
            if split not in splits or not opening or not continuation or opening.casefold() in seen:
                raise ValueError(f"Invalid split, empty story, or duplicate opening at line {line}.")
            seen.add(opening.casefold())
            prefix = tokenizer.encode(opening).ids
            tokens = tokenizer.encode(f"{opening} {continuation}").ids + [eos]
            if not prefix or tokens[:len(prefix)] != prefix or len(tokens) > context + 1:
                raise ValueError(f"Invalid opening token boundary or length at line {line}.")
            x = np.full(context, eos, dtype=np.int64)
            y = np.full(context, IGNORE, dtype=np.int64)
            x[:len(tokens) - 1] = tokens[:-1]
            y[len(prefix) - 1 : len(tokens) - 1] = tokens[len(prefix):]
            inputs, targets = splits[split]
            inputs.append(x)
            targets.append(y)
    if any(not inputs for inputs, _ in splits.values()) or len(splits["train"][0]) % BATCH_SIZE:
        raise ValueError("Provide both splits with a training size divisible by the batch size.")
    return tuple(tuple(np.stack(part) for part in splits[name]) for name in ("train", "validation"))


@torch.inference_mode()
def validate(model, pairs, device):
    model.eval()
    loss_sum = 0.0
    tokens = 0
    for start in range(0, len(pairs[0]), BATCH_SIZE):
        loss, count = batch_loss(model, pairs, slice(start, start + BATCH_SIZE), device)
        loss_sum += loss.item()
        tokens += count
    return loss_sum / tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="main-premise")
    parser.add_argument("--source", default="main-fresh", help="Run to load best.pt from.")
    data_mode = parser.add_mutually_exclusive_group()
    data_mode.add_argument("--sustained-premise", action="store_true", help="Require opening details to recur near the ending.")
    data_mode.add_argument("--curated", type=Path, help="TSV containing explicit train and validation pairs.")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=128)
    parser.add_argument("--validation-pairs", type=int, default=256)
    args = parser.parse_args()
    for name in (args.run, args.source):
        if Path(name).name != name or name in ("", ".", ".."):
            parser.error("Run and source must be checkpoint directory names.")
    if not 2 <= args.steps <= 1024 or args.eval_every < 1 or args.validation_pairs < 1:
        parser.error("Use 2–1024 steps and positive evaluation settings.")

    lab = Path(os.environ["LAB"])
    checkpoint_root = lab / "checkpoints"
    output = checkpoint_root / args.run
    source = checkpoint_root / args.source / "best.pt"
    if output.exists():
        parser.error(f"Checkpoint directory already exists: {output}")

    tokenizer = Tokenizer.from_file(str(lab / "data/tokens/tokenizer.json"))
    eos = tokenizer.token_to_id("<|endofstory|>")
    if eos is None:
        raise ValueError("The tokenizer is missing the end-of-story token.")
    torch.manual_seed(42)
    model = StoryLabDecoder(vocab_size=tokenizer.get_vocab_size())
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    model = model.to(args.device)
    if args.curated:
        train, validation = read_curated_pairs(args.curated, tokenizer, eos, model.context_length)
    else:
        train_limit = args.steps * BATCH_SIZE if args.sustained_premise else 8192
        train = make_pairs(
            lab / "data/fresh", "train", tokenizer, eos, train_limit,
            model.context_length, sustained=args.sustained_premise,
        )
        validation = make_pairs(
            lab / "data/tokens", "validation", tokenizer, eos, args.validation_pairs, model.context_length
        )
    output.mkdir()
    start_lr = 1e-4 if args.curated else 3e-5
    optimizer, scheduler = make_optimizer(model, args.steps, extension_lr=start_lr)

    baseline = validate(model, validation, args.device)
    print(f"{len(train[0]):,} training pairs, {len(validation[0]):,} validation pairs", flush=True)
    print(f"Update 0 | continuation validation loss {baseline:.4f}", flush=True)
    history = [{"step": 0, "validation_loss": baseline}]
    best_loss = float("inf")
    rng = np.random.default_rng(42)
    model.train()
    for step in range(1, args.steps + 1):
        start = ((step - 1) * BATCH_SIZE) % len(train[0])
        if start == 0:
            order = rng.permutation(len(train[0]))
        indices = order[start : start + BATCH_SIZE]
        optimizer.zero_grad(set_to_none=True)
        loss, count = batch_loss(model, train, indices, args.device)
        mean_loss = loss / count
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = validate(model, validation, args.device)
            history.append({"step": step, "validation_loss": val_loss})
            print(
                f"Update {step} | batch loss {mean_loss.item():.4f} | "
                f"continuation validation loss {val_loss:.4f}", flush=True,
            )
            if val_loss < best_loss:
                save_verified(model.state_dict(), output / "best.pt")
                best_loss = val_loss
            report = {
                "source": str(source), "seed": 42, "training_pairs": len(train[0]),
                "sustained_premise_filter": args.sustained_premise,
                "curated_pairs": str(args.curated) if args.curated else None,
                "starting_learning_rate": start_lr,
                "validation_pairs": len(validation[0]), "history": history,
            }
            (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            model.train()
    print(f"Saved best fine-tuned weights to {output / 'best.pt'}")


if __name__ == "__main__":
    main()
