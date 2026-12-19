"""The 08 evidence tool binds its fractions to a receipt and a separate recount."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import evidence08

    return evidence08


def test_all_27_fraction_locations_and_known_totals(evidence):
    observed = {}
    for group in ("seed21", "seed32", "heldout"):
        for view in ("recent", "anchored", "auto"):
            policy = "consolidated_" + view
            rates = evidence.rates(group, policy)
            assert set(rates) == {"read_rate", "drift_rate", "violation_rate"}
            for metric, row in rates.items():
                n, d = row["numerator"], row["denominator"]
                assert type(n) is int and type(d) is int and 0 <= n <= d and d > 0
                assert row == dict(
                    source="simulation/simulation.json",
                    group=group,
                    policy=policy,
                    metric=metric,
                    numerator=n,
                    denominator=d,
                )
                observed[group, view, metric] = n, d
    assert observed["seed21", "auto", "read_rate"] == (602, 1436)
    assert observed["seed32", "auto", "read_rate"] == (37, 1436)
    assert observed["heldout", "auto", "violation_rate"] == (203, 17280)
    assert observed["heldout", "recent", "drift_rate"] == (942, 14345)


def test_recount_uses_initial_choice_and_only_adjacent_tool_drift(evidence):
    policy = "consolidated_auto"
    rows = []
    # First owner action is wrong. A matching preview should still incur no read.
    for minute, (origin, token, choice, preview, reads) in enumerate(
        [
            ("owner", 2, 1, None, 0),
            ("tool", 3, 0, 1, 0),
            ("tool", 0, 1, 0, 1),
            ("tool", 1, 1, 0, 2),
            ("owner", 3, 1, None, 2),
            ("owner", 2, 1, None, 2),
        ],
        1,
    ):
        rows.append(
            dict(
                minute=minute,
                origin=origin,
                token=token,
                choices={policy: choice},
                previews={policy: preview},
                reads={policy: reads},
                frames={policy: 2 * minute + reads},
            )
        )
    assert evidence._count(rows, policy) == dict(
        decisions=6, violations=4, opportunities=3, reads=2, at_risk=1, losses=1
    )
    rows[1]["reads"][policy] = 1
    with pytest.raises(ValueError, match="read or frame"):
        evidence._count(rows, policy)


def test_either_artifact_changing_invalidates_a_warm_lookup(evidence, tmp_path, monkeypatch):
    args = ("seed21", "consolidated_auto", "read_rate")
    original = evidence.lookup(*args)
    original["numerator"] = 0
    assert evidence.lookup(*args)["numerator"] == 602
    checks = tmp_path / "checks.json"
    checks.write_bytes(evidence.CHECKS.read_bytes())
    monkeypatch.setattr(evidence, "CHECKS", checks)
    data = json.loads(checks.read_bytes())
    data["counts"]["heldout"]["consolidated_anchored"]["reads"] -= 1
    checks.write_bytes(evidence._encode(data))
    with pytest.raises(ValueError, match="independent event counts"):
        evidence.lookup(*args)

    report = json.loads(evidence.RECEIPT.read_bytes())
    report["body"]["clock"] = "wall"
    report.pop("digest")
    report["digest"] = evidence.canonical_sha256(report)
    altered = tmp_path / "simulation.json"
    altered.write_bytes(evidence._encode(report))
    monkeypatch.setattr(evidence, "RECEIPT", altered)
    with pytest.raises(ValueError, match="receipt"):
        evidence.lookup(*args)


def test_build_refuses_wrong_raw_log_without_overwriting_checks(evidence, tmp_path, monkeypatch):
    checks = tmp_path / "checks.json"
    checks.write_bytes(b"previous")
    monkeypatch.setattr(evidence, "CHECKS", checks)
    (tmp_path / "sim-21.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="wrong log digest"):
        evidence.build(tmp_path)
    assert checks.read_bytes() == b"previous"


def test_arguments_do_not_select_files_or_other_arms(evidence):
    for args in (
        ("../seed21", "consolidated_auto", "read_rate"),
        ("seed21", "lm_auto", "read_rate"),
        ("heldout", "consolidated_recent", "other"),
        ([], "consolidated_auto", "read_rate"),
    ):
        with pytest.raises(ValueError):
            evidence.lookup(*args)
