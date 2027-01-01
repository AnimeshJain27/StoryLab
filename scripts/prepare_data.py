"""Reserve and verify TinyStories holdouts, then pack tokens and score the bigram."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

from datasets import load_dataset
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


@dataclass(frozen=True)
class Document:
    id: str
    sha256: str
    text: str

    def record(self):
        return {key: value for key, value in asdict(self).items() if key != "text"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def write_record(output, document):
    output.write(json.dumps(document.record()) + "\n")


def documents(config, split, excluded=()):
    rows = load_dataset(
        config["dataset"], revision=config["revision"], split=split, streaming=True,
    )
    if split == "train":
        rows = rows.shuffle(seed=config["seed"], buffer_size=config["shuffle_buffer"])

    seen = set(excluded)
    for index, row in enumerate(rows):
        text = row["text"]
        normalized = " ".join(text.split())
        if not normalized:
            continue
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            yield Document(f"{split}:{index}", digest, text)


def save_split(path, docs):
    hashes = set()
    with path.open("w", encoding="utf-8") as output:
        for document in docs:
            write_record(output, document)
            hashes.add(document.sha256)
    return hashes


def reserve_holdouts(config, output):
    test = save_split(output / "test.jsonl", documents(config, "validation"))
    validation = save_split(
        output / "validation.jsonl",
        itertools.islice(documents(config, "train", test), config["validation_documents"]),
    )
    if not test or len(validation) != config["validation_documents"] or test & validation:
        raise RuntimeError("Holdout size or disjointness verification failed.")
    write_json(output / "manifest.json", {
        "data_config": config,
        "document_id": "Source split and zero-based position in its replay stream",
        "hash": "SHA-256 of UTF-8 text after collapsing whitespace",
        "documents": {"test": len(test), "validation": len(validation)},
    })
    print(f"Verified holdouts: {len(validation):,} validation, {len(test):,} test.", flush=True)


def fit_tokenizer(config, sample):
    eos = config["end_of_story"]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (doc.text for doc in sample),
        trainer=trainers.BpeTrainer(
            vocab_size=config["vocab_size"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[eos],
            show_progress=False,
        ),
        length=len(sample),
    )
    if tokenizer.get_vocab_size() != config["vocab_size"]:
        raise RuntimeError("Tokenizer did not reach the configured vocabulary size.")
    for text in ("  leading and trailing  ", "café déjà vu", "🧪 🐉", "one\n\ntwo\tthree"):
        if tokenizer.decode(tokenizer.encode(text).ids) != text:
            raise RuntimeError(f"Byte-level tokenizer round trip failed for {text!r}.")
    return tokenizer


def replay_docs(actual, expected):
    for i, record in enumerate(expected):
        document = next(actual, None)
        if document is None or document.record() != record:
            raise RuntimeError(f"Dataset replay diverged at document {i}.")
        yield document


def pack(docs, tokenizer, eos_id, directory, split, budget=None):
    num_tokens = num_docs = 0
    buffer = []
    with (directory / f"{split}.bin").open("wb") as tokens, (
        directory / f"{split}.jsonl"
    ).open("w", encoding="utf-8") as index:
        for batch in itertools.batched(docs, 512):
            encoded = tokenizer.encode_batch([doc.text for doc in batch])
            for doc, encoding in zip(batch, encoded, strict=True):
                ids = encoding.ids + [eos_id]
                if budget is not None and num_tokens + len(ids) > budget:
                    break
                buffer.extend(ids)
                num_tokens += len(ids)
                num_docs += 1
                index.write(json.dumps({**doc.record(), "tokens": len(ids)}) + "\n")
            else:
                np.asarray(buffer, dtype="<u2").tofile(tokens)
                buffer.clear()
                continue
            break
        np.asarray(buffer, dtype="<u2").tofile(tokens)

    if num_docs == 0:
        raise RuntimeError(f"No documents packed for {split}.")
    print(f"Packed {split}: {num_docs:,} stories, {num_tokens:,} tokens.", flush=True)
    return {"documents": num_docs, "tokens": num_tokens}


def score_bigram(directory, vocab_size, split="validation"):
    counts = np.zeros(vocab_size * vocab_size, dtype=np.int64)
    train = np.memmap(directory / "train.bin", mode="r", dtype="<u2")
    for start in range(0, len(train) - 1, 262_144):
        pairs = train[start : start + 262_145].astype(np.int64)
        np.add.at(counts, pairs[:-1] * vocab_size + pairs[1:], 1)
    counts = counts.reshape(vocab_size, vocab_size)
    totals = counts.sum(axis=1)
    tokens = np.memmap(directory / f"{split}.bin", mode="r", dtype="<u2")
    x, y = tokens[:-1], tokens[1:]
    nll = np.log((totals[x] + 0.1 * vocab_size) / (counts[x, y] + 0.1))
    loss = float(nll.mean())
    return {
        "alpha": 0.1,
        "targets": len(y),
        "loss_nats": loss,
        "perplexity": math.exp(loss),
        "target_protocol": "Every adjacent pair once, including across story boundaries",
    }


def prepare_tokens(config, holdouts, output):
    if read_json(holdouts / "manifest.json")["data_config"] != config:
        raise RuntimeError("The holdouts were made with a different configuration.")
    test = read_records(holdouts / "test.jsonl")
    validation = read_records(holdouts / "validation.jsonl")
    train_stream = documents(config, "train", (row["sha256"] for row in test))
    validation_docs = list(replay_docs(train_stream, validation))
    sample = list(itertools.islice(train_stream, config["tokenizer_sample_documents"]))
    if len(sample) != config["tokenizer_sample_documents"]:
        raise RuntimeError("Train split is too small for the fixed tokenizer sample.")

    tokenizer = fit_tokenizer(config, sample)
    eos_id = tokenizer.token_to_id(config["end_of_story"])
    tokenizer.save(str(output / "tokenizer.json"))
    save_split(output / "tokenizer-sample.jsonl", sample)
    splits = {
        "train": pack(
            itertools.chain(sample, train_stream), tokenizer, eos_id, output, "train",
            budget=config["train_token_budget"],
        ),
        "validation": pack(validation_docs, tokenizer, eos_id, output, "validation"),
        "test": pack(
            replay_docs(documents(config, "validation"), test), tokenizer, eos_id, output, "test",
        ),
    }
    hashes = {
        split: {row["sha256"] for row in read_records(output / f"{split}.jsonl")}
        for split in splits
    }
    for left, right in itertools.combinations(splits, 2):
        if hashes[left] & hashes[right]:
            raise RuntimeError(f"Split overlap found between {left} and {right}.")
    write_json(output / "manifest.json", {
        "data_config": config,
        "splits": splits,
        "token_dtype": "little-endian uint16",
        "eos_id": eos_id,
        "tokenizer_sha256": hashlib.sha256((output / "tokenizer.json").read_bytes()).hexdigest(),
    })
    result = score_bigram(output, config["vocab_size"])
    write_json(output / "bigram-validation.json", result)
    print(f"Validation bigram perplexity: {result['perplexity']:.3f}", flush=True)


def prepare_fresh_tokens(config, original, output):
    original_manifest = read_json(original / "manifest.json")
    if original_manifest["data_config"] != config:
        raise RuntimeError("The original tokens were prepared with a different data configuration.")

    tokenizer_path = original / "tokenizer.json"
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_hash != original_manifest["tokenizer_sha256"]:
        raise RuntimeError("The saved tokenizer differs from the original manifest.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    excluded = set()
    for split in ("train", "validation", "test"):
        rows = read_records(original / f"{split}.jsonl")
        if len(rows) != original_manifest["splits"][split]["documents"]:
            raise RuntimeError(f"The original {split} index differs from the manifest.")
        excluded.update(row["sha256"] for row in rows)

    print(f"Streaming fresh stories after excluding {len(excluded):,} existing story hashes.", flush=True)
    stats = pack(
        documents(config, "train", excluded), tokenizer, original_manifest["eos_id"],
        output, "train", budget=config["train_token_budget"],
    )
    hashes = {row["sha256"] for row in read_records(output / "train.jsonl")}
    if len(hashes) != stats["documents"] or hashes & excluded:
        raise RuntimeError("Fresh training data contains duplicate or previously used stories.")

    with (output / "train.bin").open("rb") as train, (original / "validation.bin").open("rb") as validation:
        write_json(output / "manifest.json", {
            "data_config": config,
            "splits": {"train": stats},
            "excluded_documents": len(excluded),
            "token_dtype": original_manifest["token_dtype"],
            "tokenizer_sha256": tokenizer_hash,
            "train_sha256": hashlib.file_digest(train, "sha256").hexdigest(),
            "validation_sha256": hashlib.file_digest(validation, "sha256").hexdigest(),
        })
    print("Verified that fresh stories are unique and disjoint from all three original splits.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("holdouts", "tokens", "fresh"))
    args = parser.parse_args()
    if not os.environ.get("LAB"):
        parser.error("Source scripts/ssd-env.sh first.")
    data = Path(os.environ["LAB"]) / "data"
    config = read_json(Path(__file__).with_name("data_config.json"))
    destination = data / args.stage
    if destination.exists():
        parser.error(f"Verified output already exists at {destination}.")
    with tempfile.TemporaryDirectory(prefix=f"{args.stage}-", dir=data) as staging:
        output = Path(staging) / args.stage
        output.mkdir()
        if args.stage == "holdouts":
            reserve_holdouts(config, output)
        elif args.stage == "tokens":
            prepare_tokens(config, data / "holdouts", output)
        else:
            prepare_fresh_tokens(config, data / "tokens", output)
        output.rename(destination)


if __name__ == "__main__":
    main()
