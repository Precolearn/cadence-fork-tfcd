"""Calibration tests use a local counting stub so the suite never downloads a tokenizer."""

from pathlib import Path

import pytest


def encode(text):
    count = 0
    for line in text.splitlines():
        if line.startswith("DOC "):
            count += 27
        elif line.startswith("Look up"):
            count += 130
        else:
            count += 1 + line.count(" x")
    return range(count)


def test_only_distractors_removed_and_length_verified(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import token_context as ctx

    row = ctx.build(tmp_path, 100_000, encode)
    prompt = (tmp_path / "100000.prompt.txt").read_text(encoding="ascii")
    assert len(encode(prompt)) == row["request_tokens"] == 100_000
    assert row["corpus_tokens"] + row["question_tokens"] + row["pad_tokens"] == 100_000
    assert row["window"]["visible_tokens"] <= 4096 < row["window"]["visible_tokens"] + 27
    assert row["retrieval"]["supported"] == 8 and row["window"]["supported"] == 3
    assert not row["window"]["tasks"]["stale_tail"]["correct"]
    assert row["native_model"] is None
    with pytest.raises(FileExistsError):
        ctx.build(tmp_path, 100_000, encode)


def test_insufficient_budget_refuses_instead_of_clipping(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import token_context as ctx

    with pytest.raises(ValueError, match="no full document"):
        ctx.build(tmp_path, 100_000, encode, budget=2)
