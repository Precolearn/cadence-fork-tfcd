"""Exercise disputed and unanswered votes without giving the policy future labels."""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_dispute_delay as check
import dispute_delay_scores as score


def simulate(mode, j, phase, wrong=()):
    """Scalar event loop, in contrast to the per-query vectorized reconstruction."""
    block = np.zeros((8, 680), bool)
    actions, asked, _, applied, declared = block[:5]
    actions[list(wrong)] = True
    tail = -1
    pending = []
    wait = mode in ("wait", "alert")
    for t in range(680):
        asked[t] = t < 64 or t % 4 == phase or t <= tail
        k = t - 4
        if k >= 0 and asked[k]:
            if k != j or mode == "clean":
                pending.append(k)
                declared[t] = actions[k]
            else:
                declared[t] = mode in ("alert", "drop")
                if wait:
                    pending.append(k)
        if wait and t == j + 8:
            declared[t] |= actions[j]
        if declared[t]:
            tail = t + 2
        size = 0
        while pending and (pending[0] != j or not wait or t >= j + 8):
            applied[pending.pop(0)] = True
            size += 1
        for i in range(3):
            block[5 + i, t] = bool(size & (1 << i))
    return block


def verify(block, mode, j, phase=0):
    return check.timeline(block[None], np.array([j]), mode, phase, np.zeros(680, bool))


@pytest.mark.parametrize("mode", ("wait", "alert", "drop", "ignore"))
@pytest.mark.parametrize(
    "j", [0, 1, 16, 59, 60, 61, 62, 63, 64, 160, 300, 420, 560, 668, 671, 672, 675, 676, 679]
)
def test_first_last_and_midstream_disagreement(mode, j):
    phase = j % 4
    path = simulate(mode, j, phase)
    clean = simulate("clean", j, phase)
    applied, debt = verify(path, mode, j, phase)
    assert np.array_equal(path[:2, : j + 5], clean[:2, : j + 5])
    assert path[3, j] == (mode in ("wait", "alert") and j < 672)
    if mode in ("wait", "alert"):
        assert applied.max() == 5 or j >= 60
        if j < 676:
            assert np.all(debt[0, j + 4 : j + 8] >= 1)
        assert bool(debt[0, -1]) == (672 <= j < 676)
    else:
        assert applied.max() == 1 and debt.max() == 0
    if j >= 676:
        assert np.array_equal(path, clean)
    row, values, peak, ok = score.measure(
        path[None].astype(np.uint8), np.array([j]), np.zeros(680, bool), np.zeros(680, bool), clean, mode
    )
    assert ok.all() and row[0, 7] == 2 * path[1].sum() + int(j < 676 and mode in ("wait", "alert"))
    assert row[0, 8] == debt[0, -1]
    assert peak[3] == debt.max()
    assert values[6] == 0


@pytest.mark.parametrize("mode", ("wait", "alert", "drop", "ignore"))
def test_failure_signal_does_not_require_ordered_training(mode):
    path = simulate(mode, 61, 2, (61, 62))
    verify(path, mode, 61, 2)
    assert path[4, 65] == (mode in ("alert", "drop"))
    assert path[4, 66] and path[1, 67] and path[1, 68]
    assert path[4, 69] == (mode in ("wait", "alert"))
    if mode in ("wait", "alert"):
        assert path[1, 70] and path[1, 71]
        assert path[3, 62] and path[5:, 66].sum() == 0


@pytest.mark.parametrize(
    "field,index,msg",
    [
        (1, 65, "timing"),
        (3, 1, "skipped"),
        (4, 65, "timing"),
        (5, 5, "application"),
        (6, 9, "application"),
        (7, 9, "application"),
    ],
)
def test_mutation_is_detected(field, index, msg):
    path = simulate("wait", 1, 0)
    path[field, index] ^= True
    with pytest.raises(ValueError, match=msg):
        verify(path, "wait", 1)


def test_actions_cannot_change_on_the_arrival_step():
    clean = simulate("clean", 64, 0)
    delayed = simulate("wait", 64, 0)
    delayed[0, 68] = True
    with pytest.raises(RuntimeError, match="before arrival"):
        score.measure(
            delayed[None].astype(np.uint8),
            np.array([64]),
            np.zeros(680, bool),
            np.zeros(680, bool),
            clean,
            "wait",
        )


def test_unpack_and_short_record():
    frames = np.array([simulate(m, 0, 0, (0, 1)) for m in check.NAMES])
    binary = np.packbits(frames, bitorder="little").tobytes()
    for read, exc in ((check.read_block, ValueError), (score.raw_block, RuntimeError)):
        h = hashlib.sha256()
        assert np.array_equal(read(io.BytesIO(binary), h, 1), frames)
        assert h.digest() == hashlib.sha256(binary).digest()
        with pytest.raises(exc):
            read(io.BytesIO(binary[:-1]), h, 1)


def test_slip_after_first_hit_at_end_of_observation():
    valid = np.ones((3, 680), bool)
    valid[0, 160 + 60 : 160 + 62] = False
    valid[1, 160 + 61 : 160 + 63] = False
    valid[2, 160 : 160 + 62] = False
    assert check.dips(valid).tolist() == [1, 0, 0]
    assert score.slips(valid, score.recoveries(valid)).tolist() == [1, 0, 0]


def test_certification_includes_cost_and_all_positions():
    saved = json.loads((score.ROOT / "research/evidence/dispute-delay.json").read_bytes())
    assert saved["protocol"] == score.PLAN
    assert len(saved["panels"]) == 8
    for name, item in saved["panels"].items():
        assert item["raw_votes"] == 2 * item["single_positions"]
        assert item["upfront"] == 3 * item["single_positions"]
        for rule, record in item["policies"].items():
            totals = record["totals"]
            assert totals["positions"] == item["single_positions"]
            assert totals["same_used_loss"] == totals["over"] == 0
            assert totals["harm"] == totals["late_cases"] + totals["hold_loss"] - totals["both"]
            assert totals["waiting"] == (20 if rule in ("wait", "alert") else 0)
            assert record["ok"] == bool(name.startswith("native") and rule != "single")
            assert record["ok"] == bool(not record["examples"])
            if record["ok"]:
                assert record["safe"] == 80 and record["peak"]["delay"] <= 42
    assert saved["panels"]["dual64/0"]["policies"]["wait"]["safe"] == 78
