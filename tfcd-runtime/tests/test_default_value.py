"""One offered loss, three default assumptions and no peeking at the present reward."""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_default_value as other
import default_value_scores as study


def worlds(k, h, seen):
    # k attempts, h local actions. At most one visible outcome can be wrong.
    n = k + h
    for answer in product((0, 1), repeat=n):
        if sum(x != y for x, y in zip(answer, seen, strict=False)) <= 1:
            yield answer[:k], answer[k:]


@pytest.mark.parametrize("n", range(1, 6))
@pytest.mark.parametrize("kind", ["fixed", "chosen", "opposite"])
def test_receipt_lower_bound_is_attained_even_with_pending(n, kind):
    for k in range(n + 1):
        for settled in range(n + 1):
            for seen in product((0, 1), repeat=settled):
                expected = []
                for borrowed, local in worlds(k, n - k, seen):
                    if kind == "fixed":
                        expected.append(140 * (n - k) + 200 * sum(borrowed) - 133 * n)
                    else:
                        for alternatives in product((0, 1), repeat=k):
                            if kind == "opposite" and any(
                                x == y for x, y in zip(borrowed, alternatives, strict=True)
                            ):
                                continue
                            earned = 200 * (sum(local) + sum(borrowed))
                            expected.append(earned - 190 * (sum(local) + sum(alternatives)))
                assert study.credit(kind, n, k, sum(seen[k:]), sum(seen[:k])) == min(expected)


@pytest.mark.parametrize("kind", ["fixed", "chosen", "opposite"])
@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("lag", [1, 4, 8])
def test_count_visible_receipts_not_calendar_steps(kind, success, lag):
    bids = list(range(60, 102))
    people = np.ones(102, dtype=int)
    shown = np.full(102, success, dtype=bool)
    seq = list(study.prepare(bids, list(range(len(bids))), people, shown, shown))
    flags = study.plan(seq, True, lag, kind)
    assert other.act(bids, people, shown, True, lag, kind)[60:].astype("u1").tobytes() == flags
    first = None if not any(flags) else flags.index(1) + 1
    assert first == (20 if kind == "fixed" else 20 + lag if success else None)


def test_same_action_feedback_masks_an_unobserved_local_win():
    people = np.ones(103, dtype=int)
    actual = np.ones(103, dtype=bool)
    actual[100] = False
    receipts = actual.copy()
    receipts[99] = False
    seq = list(study.prepare([99, 100, 101, 102], list(range(4)), people, actual, receipts))
    a = study.plan(seq, True, 1, "chosen")
    b = study.plan(seq, True, 1, "opposite")
    assert a == bytes([1, 1, 1, 0]) and b == bytes([1] * 4)
    assert study.example()["next"] == [-170, 20]
    bounds = dict(zip(study.FIELDS, study.audit(seq, b), strict=True))
    assert bounds["own_actual"] == 0 and bounds["own_possible_low"] == -170
    assert study.example() == other.examples()


def test_nominal_guard_can_approve_after_only_losses():
    shown = np.zeros(80, dtype=bool)
    shown[79] = True
    history = list(study.prepare([79], [0], np.ones(80, dtype=int), shown, shown))
    assert study.plan(history, False, 1, "fixed") == bytes([1])
    assert study.plan(history, False, 1, "chosen") == bytes([0])
    result = dict(zip(study.FIELDS, study.audit(history, [1]), strict=True))
    assert result["all_actual_low"] == -190 and result["all_fixed_low"] == 0
    assert Fraction(*study.example()["binary"]) == Fraction(7, 50) * (1 - Fraction(7, 10) ** 19)


@pytest.mark.parametrize("d", [1, 4, 8])
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("kind", ["chosen", "fixed", "opposite"])
def test_multiplayer_irregular_clock_with_faults(d, own, kind):
    rng = np.random.default_rng(213)
    ticks = [65, 80, 94, 97, 102, 137, 171, 172, 198, 205, 250, 251, 252, 253, 254, 255]
    for flip in (60, 94, 245, 255):
        people = rng.integers(1, 4, 260)
        y = rng.integers(0, 2, 260).astype(bool)
        seen = y.copy()
        seen[flip] = not seen[flip]
        seq = list(study.prepare(ticks, list(range(len(ticks))), people, y, seen))
        flags = study.plan(seq, own, d, kind)
        reference = other.act(ticks, people, seen, own, d, kind)
        assert reference[ticks].astype("u1").tobytes() == flags
        assert list(study.audit(seq, flags)[15:]) == other.floors(reference, y, seen, people)
        hidden = seen.copy()
        hidden[251 - d + 1 :] = ~hidden[251 - d + 1 :]
        other_rows = list(study.prepare(ticks, list(range(len(ticks))), people, ~y, hidden))
        assert flags[:12] == study.plan(other_rows, own, d, kind)[:12]


def test_prior_and_primary_comparisons():
    evidence = study.ROOT / "research/evidence"
    data = json.loads((evidence / "default-value.json").read_bytes())
    assert data["examples"] == other.examples()
    assert data["fields"] == list(study.FIELDS) == other.FIELDS
    all_rows = [item["methods"] for p in data["panels"].values() for item in p.values()]
    assert len(all_rows) == 12
    for d in (1, 4, 8):
        for row in all_rows:
            assert row[f"own-{d}-chosen"]["moves"] == row[f"own-{d}-opposite"]["moves"]

    def count(method, field):
        return sum(
            world[study.FIELDS.index(field)]
            for row in all_rows
            for world in row[method]["worlds"].values()
        )

    assert count("own-4-fixed", "own_actual") == 1411
    assert [count(study.MAIN, f) for f in ("take", "gain", "own_possible", "own_strict")] == [
        20797,
        16227,
        0,
        2039,
    ]
