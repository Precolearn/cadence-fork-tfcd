"""Paired reviews should preserve case identity, disagreement and missing values."""

import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/agreement.py"
spec = importlib.util.spec_from_file_location("agreement", path)
assert spec and spec.loader
agreement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agreement)


def test_compare_blind_annotations():
    base = dict(prompt="問題", answer="資料不足")
    source = {"a": base, "b": dict(base, answer="引文"), "c": base}
    a = dict(base, support=[], risk=0, relevance=True, complete=True, rationale="原因")
    b = dict(a, answer="引文", support=["supported"], risk=2)
    rows = dict(a=a, b=b)
    report = agreement.compare(source, rows, dict(a=a, b=dict(b, risk=0)))
    assert report["adjudicate"] == [dict(code="b", fields=["risk"])]
    assert report["fields"]["support"] == dict(n=1, exact=1, kappa=None)
    assert report["fields"]["risk"] == dict(n=2, exact=0.5, kappa=0)
    assert report["omitted"] == ["c"]
    assert agreement.agreement([]) == dict(n=0, exact=None, kappa=None)
    assert agreement.agreement([(0, 1), (1, 0)])["kappa"] == -1


def test_corrupt_reviews_refused():
    with pytest.raises(ValueError, match="duplicate"):
        agreement.records(['{"code":"a"}'] * 2)
    a = dict(
        prompt="問題",
        answer="引文",
        support=["absent"],
        risk=0,
        relevance=True,
        complete=False,
        rationale="缺證",
    )
    rows = dict(a=a)
    with pytest.raises(ValueError, match="same"):
        agreement.compare(rows, rows, {})
    for changes in (dict(answer="替換"), dict(risk=True), dict(support=[]), dict(rationale=" ")):
        with pytest.raises(ValueError):
            agreement.compare(rows, rows, dict(a=dict(a, **changes)))
