"""Detect stale Lean evidence inputs before running the full proof replay."""

import json
from pathlib import Path

import pytest

from tfcd.artifacts import digest

ROOT = Path(__file__).resolve().parents[1]
CHECKERS = {
    "authority": "check_authority.py",
    "borrow_table": "check_borrow_bound.py",
    "probe_clock": "check_probe_bound.py",
    "query_tolerance": "check_query_veto.py",
    "settled_credit": "check_credit_bound.py",
    "verdict_risk": "check_verdict_bound.py",
}
EVALUATORS = {"shifted_delay", "switch_confirm"}


def named_inputs():
    for path in sorted((ROOT / "research/evidence").glob("*-formal.json")):
        label = path.name.removesuffix("-formal.json").replace("-", "_")
        report = json.loads(path.read_bytes())
        if "checker" in report:
            yield pytest.param(
                CHECKERS.get(label, f"check_{label}_bound.py"), report["checker"], id=f"{label}-checker"
            )
        if "implementation" in report:
            suffix = "eval" if label in EVALUATORS else "scores"
            yield pytest.param(
                f"{label}_{suffix}.py", report["implementation"], id=f"{label}-implementation"
            )


@pytest.mark.parametrize(("script", "expected"), list(named_inputs()))
def test_formal_report_matches_current_source(script, expected):
    assert digest(ROOT / "tools" / script) == expected
