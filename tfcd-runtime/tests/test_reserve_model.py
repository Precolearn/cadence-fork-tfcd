"""Confident margins do not imply the previous rule still applies."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_reserve_model as other
import reserve_model_scores as study


@pytest.mark.parametrize(
    ("geometry", "n_joint", "n_single"), [([[1], [2]], 17, 145), (np.eye(2), None, None)]
)
def test_local_only_admission(geometry, n_joint, n_single):
    for kind in study.BOUNDS:
        assert study.first(geometry, kind, 0)[0] == (n_single if kind == "separate" else n_joint)


@pytest.mark.parametrize("kind", study.BOUNDS)
@pytest.mark.parametrize("r,a", list(product((0, 1), repeat=2)))
def test_fixed_bound_and_unknown_reversal_are_not_interchangeable(kind, r, a):
    stable = study.play(kind, r, a, "fixed")
    switch = study.play(kind, r, a, "lasting")
    np.testing.assert_array_equal(stable[0][:41], switch[0][:41])
    np.testing.assert_array_equal(stable[2][:41], switch[2][:41])
    assert stable[3][40] == 1 and switch[3][40] == 0
    assert study.record(stable, stable[0], r, a)["over"] is None
    entry = study.record(switch, stable[0], r, a)
    assert entry["over"] < entry["relative"]
    assert entry["relative"] == 40 + (800 + 20 * r) // (20 - a)
    assert entry["gain"] == -160 and entry["first_local_after_40"] is None


@pytest.mark.parametrize("kind", study.BOUNDS)
def test_warmup_updates_the_estimate_only(kind):
    ledger = study.Ledger(np.eye(2), kind, 1, 1)
    before = ledger.margins()
    for _ in range(20):
        ledger.see(1, 1)
    assert ledger.margins()[1] > before[1]
    assert ledger.bank == 1
    assert not ledger.past.any()
    assert ledger.margins()[0] >= 1


@pytest.mark.parametrize("kind", study.RULES)
def test_two_equal_prefixes_make_the_same_choice(kind):
    fixed = study.play(kind, 0, 1, "fixed")
    once = study.play(kind, 0, 1, "fault")
    back = study.play(kind, 0, 1, "return")
    flip = study.play(kind, 0, 1, "lasting")
    for i in (0, 2):
        np.testing.assert_array_equal(fixed[i][:41], once[i][:41])
        np.testing.assert_array_equal(once[i][:42], flip[i][:42])
        np.testing.assert_array_equal(back[i][:101], flip[i][:101])
    assert once[3][40] != fixed[3][40]


def test_visible_last_report_under_all_length_six_words(monkeypatch):
    for word in product([0, 1], repeat=6):

        def chosen(_world, t, suffix=word):
            return suffix[t] if t < 6 else 1

        monkeypatch.setattr(study, "target", chosen)
        action, _, _, _ = study.play("last", 0, 0, "fixed")
        assert action[:7].tolist() == [1, *word]


@pytest.mark.parametrize("rule", study.BOUNDS)
def test_no_reserve_neutral_action_and_shared_parameter(rule):
    for n in (0, 1, 2, 10, 60):
        model = study.Ledger([[1.0], [1.0]], rule, 0, 0)
        for _ in range(n):
            model.see(0, 0.25)
        ok = model.next_action()
        assert ok == int(rule != "separate")
        assert model.bank == 0


@pytest.mark.parametrize("name", ("bad", "joint", "refresh"))
def test_malformed_input(name):
    if name == "bad":
        with pytest.raises(RuntimeError, match="rule"):
            study.Ledger(np.eye(2), name, 0, 1)
    else:
        with pytest.raises(RuntimeError, match="initial"):
            study.Ledger(np.eye(2), name, -1, 1)
    for k, v in ((-1, 1), (0, 1.2), (2, 0), (1, np.nan)):
        with pytest.raises(RuntimeError, match="outcome"):
            study.Ledger(np.eye(2), "joint", 0, 0).see(k, v)


def test_falsified_certificate_is_rejected(tmp_path):
    saved = study.report()
    saved["panels"]["0-1"]["refresh"]["lasting"]["claims"][190] += 1
    path = tmp_path / "over.json"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="model audit"):
        other.verify(path)
