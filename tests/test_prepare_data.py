import hashlib
import json
import math

import numpy as np

from scripts import prepare_data


class Rows(list):
    def shuffle(self, *, seed, buffer_size):
        assert (seed, buffer_size) == (42, 10)
        return self


def test_holdouts_remove_normalized_duplicates(monkeypatch, tmp_path):
    config = {
        "dataset": "fixture",
        "revision": "pinned",
        "seed": 42,
        "shuffle_buffer": 10,
        "validation_documents": 2,
    }
    rows = {
        "validation": Rows([{"text": "A  story"}, {"text": "A story\n"}]),
        "train": Rows([
            {"text": " A story "},
            {"text": "A\nsecond story"},
            {"text": "A second story"},
            {"text": "A third story"},
            {"text": "A fourth story"},
        ]),
    }

    def load_dataset(dataset, *, revision, split, streaming):
        assert (dataset, revision, streaming) == ("fixture", "pinned", True)
        return rows[split]

    monkeypatch.setattr(prepare_data, "load_dataset", load_dataset)
    prepare_data.reserve_holdouts(config, tmp_path)

    test = prepare_data.read_records(tmp_path / "test.jsonl")
    val = prepare_data.read_records(tmp_path / "validation.jsonl")
    assert [row["id"] for row in test] == ["validation:0"]
    assert [row["id"] for row in val] == ["train:1", "train:3"]
    assert len({row["sha256"] for row in test + val}) == 3
    replay = prepare_data.documents(config, "train", {row["sha256"] for row in test})
    assert [doc.text for doc in prepare_data.replay_docs(replay, val)] == [
        "A\nsecond story", "A third story",
    ]
    assert next(replay).id == "train:4"
    assert json.loads((tmp_path / "manifest.json").read_text())["documents"] == {
        "test": 1,
        "validation": 2,
    }


def test_bigram_scores_every_target_with_additive_smoothing(tmp_path):
    np.asarray([0, 1, 0, 1], dtype="<u2").tofile(tmp_path / "train.bin")
    np.asarray([0, 1, 1], dtype="<u2").tofile(tmp_path / "validation.bin")
    result = prepare_data.score_bigram(tmp_path, vocab_size=3)
    expected = -math.log((2.1 / 2.3) * (0.1 / 1.3)) / 2
    assert result["targets"] == 2
    assert math.isclose(result["loss_nats"], expected)
    assert math.isclose(result["perplexity"], math.exp(expected))


def test_packing_keeps_whole_stories_and_exact_byte_round_trips(tmp_path):
    config = {"vocab_size": 257, "end_of_story": "<|endofstory|>"}
    sample = [
        prepare_data.Document("train:0", "one", "  café\n"),
        prepare_data.Document("train:1", "two", "🐉"),
    ]
    tokenizer = prepare_data.fit_tokenizer(config, sample)
    eos = tokenizer.token_to_id(config["end_of_story"])
    first_ids = tokenizer.encode(sample[0].text).ids + [eos]
    assert len(first_ids) == len(sample[0].text.encode("utf-8")) + 1
    result = prepare_data.pack(iter(sample), tokenizer, eos, tmp_path, "train", len(first_ids) + 1)

    assert result == {"documents": 1, "tokens": len(first_ids)}
    assert np.fromfile(tmp_path / "train.bin", dtype="<u2").tolist() == first_ids
    assert prepare_data.read_records(tmp_path / "train.jsonl") == [
        {"id": "train:0", "sha256": "one", "tokens": len(first_ids)},
    ]


def test_fresh_packing_reuses_tokenizer_and_excludes_all_original_splits(monkeypatch, tmp_path):
    config = {
        "dataset": "fixture",
        "revision": "pinned",
        "seed": 42,
        "shuffle_buffer": 10,
        "vocab_size": 257,
        "end_of_story": "<|endofstory|>",
        "train_token_budget": 1_000,
    }
    original = tmp_path / "original"
    original.mkdir()
    output = tmp_path / "fresh"
    output.mkdir()
    training_doc = prepare_data.Document("train:0", "one", "Seen before")
    tokenizer = prepare_data.fit_tokenizer(config, [training_doc])
    tokenizer_path = original / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    original_tokenizer = tokenizer_path.read_bytes()

    splits = {}
    for split, text in (
        ("train", "Seen before"), ("validation", "Hold out"), ("test", "Final check")
    ):
        digest = hashlib.sha256(text.encode()).hexdigest()
        (original / f"{split}.jsonl").write_text(json.dumps({"sha256": digest}) + "\n")
        splits[split] = {"documents": 1}
    (original / "validation.bin").write_bytes(b"\x03\x00\x07\x00")
    prepare_data.write_json(original / "manifest.json", {
        "data_config": config,
        "tokenizer_sha256": hashlib.sha256(original_tokenizer).hexdigest(),
        "token_dtype": "little-endian uint16",
        "eos_id": tokenizer.token_to_id(config["end_of_story"]),
        "splits": splits,
    })

    rows = Rows([{"text": text} for text in (
        " Seen  before ", "Hold\nout", "Final check", "New story", "New story\n"
    )])
    monkeypatch.setattr(prepare_data, "load_dataset", lambda *args, **kwargs: rows)
    prepare_data.prepare_fresh_tokens(config, original, output)

    records = prepare_data.read_records(output / "train.jsonl")
    assert [record["id"] for record in records] == ["train:3"]
    ids = np.fromfile(output / "train.bin", dtype="<u2").tolist()
    assert ids == tokenizer.encode("New story").ids + [tokenizer.token_to_id(config["end_of_story"])]
    assert tokenizer_path.read_bytes() == original_tokenizer
