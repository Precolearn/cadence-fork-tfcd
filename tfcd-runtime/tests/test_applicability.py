"""Causal, bounded, paired diagnostics. No downloaded datasets needed."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import applicability_eval as study
import hard_eval as hard
from applicability_models import Neighbors, Readout


def test_knn_agrees_with_archived_control_including_ties():
    ref = hard.Knn()
    new = Neighbors(48)
    rng = np.random.default_rng(71)
    for x, reward in zip(
        rng.integers(-1, 2, (124, 4)).astype(float), rng.integers(2, size=124), strict=True
    ):
        action = new.predict(x)
        assert action == ref.act(x)[0]
        ref.learn(bool(reward))
        new.learn(x, action, bool(reward))


def test_switch_needs_a_full_window_and_reuses_old_readout():
    x = np.zeros(4)
    for kind in ("polarity", "multi"):
        learner = Readout(kind)
        for y, n, expected in ((0, 10, 0), (1, 6, 0), (1, 14, 1)):
            for _ in range(n):
                prediction = learner.predict(x)
                learner.learn(x, prediction, prediction == y)
            assert learner.context == expected
        # The previous model must agree with at least eight examples in the trigger window.
        for point in [np.array([4.0, 0, 0, 0])] * 3 + [x] * 6:
            prediction = learner.predict(point)
            learner.learn(point, prediction, prediction == 0)
        assert learner.context == 0
        assert len(learner.models) == (2 if kind == "multi" else 1)
        assert learner.predict(x) == 0


def test_no_current_label_or_switch_schedule_leakage(packed, signals):
    labels = np.arange(80) % 2
    other = labels.copy()
    other[35:] ^= 1
    a, b = (study.play("causal", packed, signals[:80], y) for y in (labels, other))
    for key, actions in a["actions"].items():
        assert actions[:36] == b["actions"][key][:36]
        assert len(actions) == 80
    assert a["events"][:35] == b["events"][:35]
    assert a["events"][-1]["tick"] == 79
    assert a["events"][35]["outcome"] != b["events"][35]["outcome"]


def test_masked_and_fixed_are_indistinguishable_to_learners(packed, signals):
    x = signals[:144]
    cases = {
        name: (truth, seen, changes)
        for name, truth, seen, changes in study.worlds(x, np.arange(144) % 2, 24, 1, 0)
    }
    fixed, masked = cases["fixed"], cases["masked"]
    assert not np.array_equal(fixed[0], masked[0])
    assert np.array_equal(fixed[1], masked[1])
    assert study.play("pair", packed, x, fixed[1]) == study.play("pair", packed, x, masked[1])
    assert len(cases) == 8
    assert cases["revisit"][2] == (36, 72, 108)
    assert np.array_equal(cases["revisit"][0][108:], fixed[0][108:])


def test_phase_boundaries_recovery_and_censoring():
    truth = np.ones(90, dtype=int)
    predictions = np.zeros(90, dtype=int)
    predictions[12:20] = 1
    predictions[89] = 1
    counts = study.measure(predictions, truth, (10, 50), 5, True)
    assert counts == dict(correct=9, early=8, rest=1, return_hits=0, recovered=1, recovery_steps=10)
    assert study.measure(truth, truth, (), 5, False)["rest"] == 85


def test_gates_require_every_comparator_and_both_groups():
    def report(n):
        methods = {name: dict(by_stream=[0] * n) for name in ("knn48", "polarity", "forget")}
        methods["multi"] = dict(by_stream=[100] * n)
        return dict(scored=120 * n, streams=n, methods=methods)

    cells = {
        k: {world: report(n) for world, _, _ in study.GATES} for k, n in (("person", 12), ("mixed", 20))
    }
    assert all(g["pass"] for g in study.compare(cells))
    cells["mixed"]["alternate"]["methods"]["forget"]["by_stream"] = [101] * 20
    assert [g["pass"] for g in study.compare(cells)] == [True, True, True, False, True]
