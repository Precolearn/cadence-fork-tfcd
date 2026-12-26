"""Exercise receipt offsets and loss accounting without a downloaded dataset."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bank_delay_eval as tape
import bank_delay_scores as study
import check_bank_delay as verify
from check_impulse_limit import category


def example(key, fast, slow, vote, action=1):
    count, width = map(int, key[1:].split("x"))
    gate = 9 + 4 + 512 + 8 + count * (2 + 5 * width) + 122
    state = np.zeros(gate + 29, dtype="<u8")
    state[:2] = 0x5446434400050002, 18
    state[5] = action
    state[-1] = 17
    data = state.view("<f8")
    point = np.arange(4, dtype=float)
    data[-7:-3] = point
    data[-3 + action] = vote
    data[gate + 4 : gate + 6] = fast, slow
    return state.tobytes(), key, point, 17, action


@pytest.mark.parametrize("key", tape.NAMES)
@pytest.mark.parametrize("act", [0, 1])
def test_offset_and_margin(key, act):
    assert verify.classify(None, key, None, 0, act, False) == 0
    for fast, slow, vote, expected in [
        (1.1, 0.029, 0.2, 0),
        (1.0, 0.029, 0.21, 1),
        (1.0, 0.03, 1.1, 2),
        (1.01, 0.03, 1.1, 3),
        (1.1, 0.03, 1.1, 4),
        (1.1, 0.03, 1.0, 4 if key.startswith("L") else 0),
    ]:
        values = example(key, fast, slow, vote, act)
        assert verify.classify(*values, False) == expected
        assert verify.classify(*values, True) == 0
        assert verify.classify(*example(key, fast, slow, -vote, act), True) == expected
        if key in ("A3x64", "L3x64"):
            state, _, x, t, a = values
            name = "dual64" if key == "A3x64" else "fastmid"
            assert category(state, name, x, t, a, False) == expected


def test_misaligned_states_and_wrong_action():
    state, key, point, t, a = example("A2x96", 1.1, 0.03, 0.7)
    for raw, name, x, act in [
        (state[:-8], key, point, a),
        (state, "A3x64", point, a),
        (state, key, point + 1, a),
        (state, key, point, 0),
    ]:
        with pytest.raises(ValueError):
            verify.classify(raw, name, x, t, act, False)


def test_a_single_failure_is_not_offset_by_another_phase_or_configuration():
    worlds = ("fixed", "reversing")
    primary = "A2x96"
    cells = {
        str(j): {w: dict(base={"K48": 10}, arm={k: [11] for k in tape.NAMES}) for w in worlds}
        for j in verify.LEGACY + verify.NEW
    }
    counts = {w: {k: [8, 64] for k in tape.NAMES} for w in worlds}
    full = dict(cells=cells, decision=dict(counts=counts))
    panels = {
        f"{k}/{p}": dict(passed=True, rows=[dict(sustained=4, loss=0) for _ in range(20)])
        for k in tape.NAMES
        for p in range(4)
    }

    def check():
        report = study.gates(full, panels)
        assert verify.decision(full, panels) == report
        return report["primary"]

    assert check()
    last = panels["A2x96/3"]
    last["passed"] = False
    last["rows"][-1]["loss"] = 1
    assert not check()
    last["rows"][-1].update(loss=0, sustained=3)
    assert not check()
    last["rows"][-1]["sustained"] = 4
    last["passed"] = True
    cells[str(verify.NEW[-1])]["fixed"]["arm"][primary][0] = 9
    counts["fixed"][primary][1] = 63
    assert not check()


def test_only_pair_observed_sites_and_keep_clean_separate():
    def trial(keys, status, score, held):
        act = np.full((3, 680), False)
        return np.asarray(keys), np.asarray(status, bool), np.asarray(score), act, np.asarray(held)

    first = trial([-1, 1, 3], [1, 0, 1], [600, 590, 615], [667, 667, 667])
    latter = trial([-1, 2, 3], [1, 1, 0], [606, 599, 618], [668, 668, 660])
    assert study.pair(first, latter) == [1, 1, 1, 0, 0, 1, 3, 0, -7, 6]
