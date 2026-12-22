from pathlib import Path

import pytest


def test_zero_axioms_and_fail_closed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from check_drift import proof_dependencies

    first = "'TFCD.a' does not depend on any axioms"
    second = "'TFCD.b' depends on axioms: [propext, Quot.sound]"
    text = first + "\n" + second
    assert proof_dependencies(text, 2) == {"TFCD.a": "", "TFCD.b": "propext, Quot.sound"}
    for wrong in (
        first,
        first + "\n" + first,
        text + "\nunknown",
        text.replace("Quot.sound", "extra"),
        text.replace("propext, Quot.sound", ""),
        text + "\n" + first,
    ):
        with pytest.raises(ValueError):
            proof_dependencies(wrong, 2)
