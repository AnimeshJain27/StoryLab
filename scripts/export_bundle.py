"""Export a local inference bundle from SSD checkpoints, or create a CI fixture."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from src.inference import BUNDLE_FILES, InferenceBundle, file_digest
from src.model import StoryLabDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="main-fresh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f"Output already exists: {output}")

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        if args.fixture:
            torch.manual_seed(42)
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=257, special_tokens=["<|endofstory|>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tokenizer.train_from_iterator(["A small dog ran to the tree."], trainer)
            tokenizer.save(str(bundle / "tokenizer.json"))
            dimensions = dict(vocab_size=tokenizer.get_vocab_size(), width=8, hidden_width=16, layers=1)
            torch.save(StoryLabDecoder(**dimensions).state_dict(), bundle / "weights.pt")
            run = "ci-fixture"
        else:
            lab = Path(os.environ["LAB"])
            tokens = lab / "data" / "tokens"
            source = lab / "checkpoints" / args.run / "best.pt"
            shutil.copyfile(source, bundle / "weights.pt")
            shutil.copyfile(tokens / "tokenizer.json", bundle / "tokenizer.json")
            tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
            data_manifest = json.loads((tokens / "manifest.json").read_text(encoding="utf-8"))
            if file_digest(bundle / "tokenizer.json") != data_manifest["tokenizer_sha256"]:
                raise ValueError("Tokenizer differs from the training-data manifest.")
            dimensions = dict(vocab_size=tokenizer.get_vocab_size(), width=256, hidden_width=704, layers=6)
            run = args.run
        config = dict(
            dimensions, context_length=StoryLabDecoder.context_length,
            eos_id=tokenizer.token_to_id("<|endofstory|>"),
        )
        (bundle / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        sha256 = {name: file_digest(bundle / name) for name in BUNDLE_FILES}
        manifest = {
            "format_version": 1,
            "revision": f"{run}-{sha256['weights.pt'][:12]}",
            "training_commit": None,
            "sha256": sha256,
        }
        if not args.fixture:
            manifest["dataset_revision"] = data_manifest["data_config"]["revision"]
        if shutil.which("git"):
            git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
            if git.returncode == 0:
                manifest["export_commit"] = git.stdout.strip()
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        InferenceBundle.load(bundle, torch.device("cpu"))
        bundle.rename(output)
    print(output)


if __name__ == "__main__":
    main()
