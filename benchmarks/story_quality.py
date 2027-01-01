"""Generate and score a blind, paired review of StoryLab checkpoints."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random


OPENINGS = (
    "Mira found a key inside a loaf of bread.",
    "Leo heard a tiny bell ringing under the kitchen floor.",
    "Nina promised to bring the library its missing book before sunset.",
    "Sam's paper boat came back with a little note inside.",
    "A rabbit named Pip built a bridge across a puddle.",
    "Ada put a seed in a cup, and by morning the cup was singing.",
    "Ben and his dog followed a trail of yellow buttons into the garden.",
    "Lila opened her lunch box and found a map to a treehouse.",
    "Tom wanted to give his sister a kite, but the wind carried it away.",
    "A small turtle named Dot found a red mitten beside the pond.",
    "When Ruby turned off the lamp, a star stayed on her desk.",
    "Omar heard someone knocking from inside the toy cupboard.",
    "Tess tried to teach her little brother how to make a paper hat.",
    "A fox named Fern left an apple on the porch every morning.",
    "Max found a door in the back of his cardboard rocket.",
    "Sofia was afraid to cross the stream until she saw a line of flat stones.",
    "Eli's snowman was holding a letter when he woke up.",
    "Grace wanted to help a bird build its nest before the rain came.",
    "A mouse named Moss took his new shoes to the village fair.",
    "June set out to return a lost puppy before the streetlights came on.",
)
RUNS = ("main-epoch2", "main-fresh")
METRICS = ("character", "premise", "no_repetition")
MAX_NEW_TOKENS = 96


def generate(device, runs=RUNS, openings=OPENINGS):
    import torch
    from tokenizers import Tokenizer

    from src.model import StoryLabDecoder

    lab = Path(os.environ["LAB"])
    tokenizer = Tokenizer.from_file(str(lab / "data/tokens/tokenizer.json"))
    eos = tokenizer.token_to_id("<|endofstory|>")
    if eos is None:
        raise ValueError("The tokenizer is missing the end-of-story token.")
    model = StoryLabDecoder(vocab_size=tokenizer.get_vocab_size()).to(device).eval()
    completions = {}
    with torch.inference_mode():
        for run in runs:
            weight_path = lab / "checkpoints" / run / "best.pt"
            model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
            stories = []
            for opening in openings:
                prompt_ids = tokenizer.encode(opening).ids
                limit = min(MAX_NEW_TOKENS, model.context_length - len(prompt_ids))
                token = torch.tensor([prompt_ids], device=device)
                cache = None
                ending = []
                for _ in range(limit):
                    logits, cache = model.forward_cached(token, cache)
                    token = logits[:, -1].argmax(dim=-1, keepdim=True)
                    token_id = token.item()
                    if token_id == eos:
                        break
                    ending.append(token_id)
                stories.append(tokenizer.decode(ending, skip_special_tokens=False))
            completions[run] = stories
            print(f"{run}: generated {len(stories)} completions.", flush=True)

    first_models = [runs[index % 2] for index in range(len(openings))]
    random.Random(42).shuffle(first_models)
    key = {}
    review = [
        "# StoryLab blind review",
        "",
        "Read each opening and its two continuations. Enter 0 or 1 for each criterion in scores.csv.",
        "Leave the labels blinded until you finish scoring.",
        "",
        "- Character. Award 1 when the opening's main character still leads the story.",
        "- Premise. Award 1 when the continuation develops the setup or its central problem.",
        "- No repetition. Award 1 when the text avoids looping phrases, sentences, or events.",
        "",
        "Score an empty continuation as 0 on all three criteria. A cutoff alone earns no deduction.",
    ]
    for index, (opening, first) in enumerate(zip(openings, first_models, strict=True)):
        story_id = str(index + 1)
        second = next(run for run in runs if run != first)
        key[story_id] = {"A": first, "B": second}
        review.extend(("", f"## {story_id}. {opening}"))
        for label, run in key[story_id].items():
            continuation = completions[run][index]
            quoted = "\n".join(f"> {line}" for line in continuation.strip().splitlines())
            review.extend(("", f"**{label}**", "", quoted or "_Empty continuation_"))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = lab / "runs" / f"story-review-{stamp}"
    output.mkdir()
    (output / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    (output / "answer-key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("opening", "label", *METRICS, "notes"))
        for story_id, labels in key.items():
            for label in labels:
                writer.writerow((story_id, label, "", "", "", ""))
    print(f"Review folder: {output}")


def score(folder):
    key = json.loads((folder / "answer-key.json").read_text(encoding="utf-8"))
    expected = {(story_id, label) for story_id, labels in key.items() for label in labels}
    runs = sorted({run for labels in key.values() for run in labels.values()})
    totals = {run: dict.fromkeys(METRICS, 0) for run in runs}
    with (folder / "scores.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            pair = row["opening"], row["label"]
            if pair not in expected:
                raise ValueError(f"Unexpected or repeated score row: {pair}")
            expected.remove(pair)
            run = key[pair[0]][pair[1]]
            for metric in METRICS:
                value = (row.get(metric) or "").strip()
                if value not in ("0", "1"):
                    raise ValueError(f"Opening {pair[0]}, label {pair[1]}, {metric}: enter 0 or 1.")
                totals[run][metric] += int(value)
    if expected:
        raise ValueError(f"Missing score rows: {sorted(expected)}")
    for run, counts in totals.items():
        results = ", ".join(f"{metric.replace('_', ' ')} {value}/{len(key)}" for metric, value in counts.items())
        print(f"{run}: {results}; total {sum(counts.values())}/{3 * len(key)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--baseline", default="main-fresh", help="Baseline checkpoint for a premise review.")
    parser.add_argument("--openings", type=Path, help="Text file with one review opening per line.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score", type=Path, metavar="REVIEW_FOLDER")
    mode.add_argument("--premise", metavar="RUN", help="Compare a fine-tuned run with main-fresh on new openings.")
    args = parser.parse_args()
    if args.score:
        score(args.score)
    elif args.premise:
        runs = (args.baseline, args.premise)
        if len(set(runs)) != 2 or any(Path(run).name != run or run in ("", ".", "..") for run in runs):
            parser.error("The comparison requires two different checkpoint directory names.")
        prompts = args.openings or Path(__file__).with_name("premise_openings.txt")
        openings = tuple(line.strip() for line in prompts.read_text(encoding="utf-8").splitlines() if line.strip())
        if not openings or len(set(openings)) != len(openings):
            parser.error("Provide at least one opening and no duplicates.")
        generate(args.device, runs, openings)
    else:
        generate(args.device)


if __name__ == "__main__":
    main()
