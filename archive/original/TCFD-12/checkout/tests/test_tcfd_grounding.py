"""Controlled evidence checks, labels, abstention accounting and blind review."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/grounding.py"
spec = importlib.util.spec_from_file_location("tcfd_grounding", path)
assert spec and spec.loader
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


@pytest.fixture(scope="module")
def report():
    return g.run()


def test_disjoint_identifiers_and_learned_judge(report):
    def identifiers(cases):
        return set(re.findall(r"[CS][0-9]{5}", "".join(c["prompt"] for c in cases.values())))

    train = identifiers(g._cases(train=True))
    test = identifiers(g._cases())
    assert train and test and train.isdisjoint(test)
    judge = report["judge"]
    assert judge["train_pairs"] == 384 and judge["held_out_pairs"] == 192
    # The templates are shared. The classifier accepts some incorrect item substitutions.
    assert judge["confusion"] == {"tp": 64, "fp": 8, "fn": 0, "tn": 120}
    assert judge["error"] == 8 / 192
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_high_overlap_can_hide_a_wrong_status_and_wrong_case(report):
    oracle = report["metrics"]["extract"]
    assert oracle["f1"] == oracle["accuracy"] == oracle["answerable_coverage"] == 1
    assert oracle["coverage"] == 24 / 32
    assert set(oracle["domains"]) == set(g.DOMAINS)
    flip = report["metrics"]["flip"]
    assert flip["f1"] > 0.8 and flip["accuracy"] == 0
    assert flip["unsupported_claim_rate"] == 32 / 56
    assert flip["unsupported_answer_rate"] == 32 / 32
    assert flip["unsupported_claims"] == flip["unsupported_answers"] == 32
    distractor = report["metrics"]["distractor"]
    assert distractor["unsupported_claim_rate"] == 0
    assert distractor["weighted_error"] == 1
    abstain = report["metrics"]["abstain"]
    assert abstain["unsupported_claim_rate"] is abstain["unsupported_answer_rate"] is None
    assert abstain["weighted_error"] == 24 / 32 and abstain["coverage"] == 0


def test_external_answers_and_weighted_error(report):
    answers = {row["id"]: row["answer"] for row in report["examples"]["extract"]}
    row = next(
        r for r in report["examples"]["extract"] if r["domain"] == "regulation" and r["claims"]
    )
    a, b = row["answer"].splitlines()
    # The same status paraphrased, and a correct status with the wrong source.
    answers[row["id"]] = (
        b.replace("核准", "獲核准") + "。\n" + a.replace(a.split()[0], b.split()[0])
    )
    scored = g.run({"submission": answers})
    metric = scored["metrics"]["submission"]
    assert metric["unsupported_claims"] == 1 and metric["malformed_lines"] == 0
    assert metric["accuracy"] == 31 / 32
    assert metric["weighted_error"] == 5 / (8 * (3 + 4 + 5 + 2))
    assert metric["domains"]["regulation"]["accuracy"] == 7 / 8
    assert not scored["synthetic_controls"]


def test_empty_and_unparsed_text_cannot_claim_credit(tmp_path):
    prompts = g.prompts()
    answers = {k: "" for k in prompts}
    answers[next(iter(prompts))] = "我無法回答。"
    scored = g.run({"model": answers})
    metric = scored["metrics"]["model"]
    assert metric["weighted_error"] == 1
    assert metric["missing"] == 31 and metric["malformed_lines"] == 1
    assert metric["unsupported_answer_rate"] is None
    with pytest.raises(ValueError, match="privacy"):
        g.export_review(scored, tmp_path)
    with pytest.raises(ValueError, match="prompt IDs"):
        g.run({"incomplete": {}})
    with pytest.raises(ValueError, match="strings"):
        g.run({"bad": dict.fromkeys(prompts)})


def test_review_is_blind_and_contains_no_human_labels(tmp_path):
    report = g.run()
    path = g.export_review(report, tmp_path / "review")
    sample = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(sample) == len(report["private_review_key"]) == 32
    assert report["review"] == "unreviewed"
    for row in sample:
        assert set(row) == {
            "code",
            "prompt",
            "answer",
            "support",
            "relevance",
            "complete",
            "risk",
            "rationale",
        }
        assert all(
            row[k] is None for k in ("support", "relevance", "complete", "risk", "rationale")
        )
        name, key = report["private_review_key"][row["code"]]
        original = next(r for r in report["examples"][name] if r["id"] == key)
        assert row["prompt"] == original["prompt"] and row["answer"] == original["answer"]
    with pytest.raises(FileExistsError):
        g.export_review(report, path.parent)
