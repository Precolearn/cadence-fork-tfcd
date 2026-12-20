"""Synthetic corpus accounting, private references and model token limits."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/long_context.py"
spec = importlib.util.spec_from_file_location("tcfd_long_context", path)
assert spec and spec.loader
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)


def test_real_lengths_and_reference_paths(tmp_path):
    assert lc.SIZES == (400_000, 800_000, 1_600_000, 4_000_000)
    root = tmp_path / "contexts"
    rows = lc.run((8192, 16384), window=512, export=root)
    assert rows == json.loads(json.dumps(rows, allow_nan=False))
    assert rows[0]["probes"].keys().isdisjoint(rows[1]["probes"])
    for row in rows:
        tokens = row["tokens"]
        source = (root / f"{tokens}.txt").read_bytes()
        assert len(source.split()) == tokens
        assert hashlib.sha256(source).hexdigest() == row["sha256"]
        assert len(source) == row["corpus_bytes"]
        assert (root / f"{tokens}.questions.txt").read_text() == row["questions"]
        docs = [line.split() for line in source.decode().splitlines()]
        assert len(docs) == row["documents"] == tokens // 8
        assert {len(doc) for doc in docs} == {8}
        for key, ref in row["probes"].items():
            assert key in row["questions"]
            assert ref["task"] not in row["questions"]
            assert any(doc[3][:7] == key[:7] and doc[3] != key for doc in docs)
            pointer = key
            for evidence, text in zip(ref["evidence"], ref["documents"], strict=True):
                latest = max((doc for doc in docs if doc[3] == pointer), key=lambda d: int(d[5]))
                assert latest[1] == evidence and text.split() == latest
                pointer = latest[7]
            if ref["task"] == "absent":
                assert ref["answer"] == "MISSING" and not ref["evidence"]
                assert all(doc[3] != key for doc in docs)
            else:
                assert pointer == ref["answer"] and pointer not in row["questions"]


def test_bounded_counterfactual_and_repeatability():
    row = lc.run([8192], window=512)[0]
    full = lc.run([8192], window=8192)[0]
    assert row["sha256"] == full["sha256"] != lc.run([8192], seed=93)[0]["sha256"]
    tail, all_docs = row["window"], row["retrieval"]
    assert tail["correct"] == tail["supported"] == 3
    assert not tail["tasks"]["stale_tail"]["correct"]
    assert tail["tasks"]["stale_tail"]["response"]["answer"] != "MISSING"
    assert tail["visible_tokens"] == 512 and tail["scanned_tokens"] == 1024
    assert full["window"]["tasks"] == all_docs["tasks"]
    assert all_docs["correct"] == all_docs["supported"] == all_docs["total"] == 8
    assert all_docs["peak_candidates"] <= 8
    assert all_docs["scanned_tokens"] == 3 * row["tokens"]
    assert len(all_docs["tasks"]["three_hop"]["response"]["evidence"]) == 3
    assert lc.score(row["probes"], {})["correct"] == 0


def test_native_budget_includes_output_and_never_silently_truncates():
    class Adapter:
        name = "boundary-test"
        max_new_tokens = 200
        max_context_tokens = 5000
        calls = 0

        def count_tokens(self, corpus, questions):
            assert len(corpus.read_bytes().split()) == 2048 and questions
            return 4801  # actual tokenizer and request overhead can exceed the symbolic count

        def predict(self, corpus, questions):
            self.calls += 1
            # An answer alone gets no citation credit. The third-last document is a needle.
            key, value = corpus.read_text().splitlines()[-3].split()[3::4]
            return {key: {"answer": value}}

    model = Adapter()
    refused = lc.run([2048], adapter=model)[0]["native"]
    assert refused["status"] == "refused" and "correct" not in refused and model.calls == 0
    model.max_context_tokens += 1
    scored = lc.run([2048], adapter=model)[0]["native"]
    assert scored["status"] == "scored" and model.calls == 1
    assert scored["correct"] == 1 and scored["supported"] == 0


def test_reject_bad_sizes_and_existing_export(tmp_path):
    for sizes in ([], [0], [2049], [4096, 4096]):
        with pytest.raises(ValueError):
            lc.run(sizes)
    with pytest.raises(ValueError):
        lc.run([2048], window=7)
    with pytest.raises(FileExistsError):
        lc.run([2048], export=tmp_path)
