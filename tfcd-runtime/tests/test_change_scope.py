"""Enumerate short receipt histories literally. A repeated old error has only one price."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import change_scope_scores as score
import check_change_scope as check


def faults(slots, paid):
    return [
        0,
        *[1 << j for j in range(len(slots))],
        *[sum(1 << i for i, k in enumerate(slots) if k == a) for a in range(paid)],
    ]


def literal(z, g, slots, paid, used, start):
    n = len(g)
    errors = faults(slots, paid)
    expected = []
    values = sum(b << j for j, b in enumerate(z))
    for scope in range(4):
        words = {0}
        for cut in range(start, n):
            words.add(sum(1 << j for j in range(cut, n) if scope in (1, 2 + g[j])))
        repaired = {w ^ e for w in words for e in (errors if used else errors[: 1 + n])}
        expected.append(
            [
                max(
                    min((delta & -delta).bit_length() - 1 if delta else n, n - 1)
                    for c in repaired
                    for delta in [values ^ e ^ c]
                )
                for e in errors
            ]
        )
    return np.array(expected).T


@pytest.mark.parametrize(
    "slots,paid,used", [((0, 1, 0, 1, 1), 2, True), ((0, 0, 2, 2, 0), 3, False), ((0,) * 5, 0, True)]
)
@pytest.mark.parametrize("start", [0, 2])
def test_every_short_prefix(slots, paid, used, start):
    config = score.matrix(slots, paid, used)
    for g, z in product(product((0, 1), repeat=5), repeat=2):
        x = score.support(z, g, config, start)
        assert np.array_equal(x, literal(z, g, slots, paid, used, start))
        assert np.array_equal(x, check.admissible(z, g, slots, paid, used, start))
        assert np.array_equal(x[:, [0, 1, 3, 2]], score.support(z, [1 - v for v in g], config, start))


@pytest.mark.parametrize("n", range(1, 8))
def test_all_two_anchor_partitions_and_all_possible_differences(n):
    for slots in product((0, 1), repeat=n):
        errors = faults(slots, 2)
        both = {x ^ y for x in errors for y in errors}
        for mask in range(1 << n):
            cost = 0
            for a in (0, 1):
                delta = (mask & errors[n + 1 + a]).bit_count()
                cost += min(delta, 1 + slots.count(a) - delta)
            assert (cost <= 1) == (mask in errors)
            assert (cost <= 2) == (mask in both)


def possible(g, scope, slots=None):
    bits = [*map(int, g), 0]  # This last receipt is not yet visible.
    z = [int(scope in (1, 2 + j)) for j in bits]
    pair = (
        score.matrix([0] * len(bits), 0)
        if slots is None
        else score.matrix([*slots, max(slots) + 1], max(slots) + 2)
    )
    return score.support(z, bits, pair, 0) >= len(g)


def test_first_separating_words_with_and_without_a_real_fault():
    clean = []
    robust = []
    both = []
    for length in range(1, 8):
        for word in product("01", repeat=length):
            g = "".join(word)
            alive = possible(g, 2)
            assert alive[:, 2].all()
            if length <= 4 and alive[0].sum() == 1:
                clean.append(g)
            if alive.sum(1).max() == 1:
                if length <= 6:
                    robust.append(g)
                if all(possible(g, i).sum(1).max() == 1 for i in (1, 3)):
                    both.append(g)
    assert clean == ["0011", "0101"]
    assert robust == ["000111", "001011", "001101", "010011", "010101"]
    assert both == ["0101010", "1010101"]


def test_shared_reference_can_erase_a_margin():
    assert possible("010101", 2).sum(1).max() == 1
    shared = possible("010101", 2, [0, 1, 2, 3, 4, 0])
    assert shared[0].sum() == 1
    # 101010 with the fourth live receipt reversed equals 001111 with both end bits reversed.
    assert shared[4, 1] and shared[4, 2]
    assert possible("0101", 2, [0, 1, 2, 0])[0].sum() > 1


def test_ambiguous_void_and_local_veto_are_distinct():
    g = np.arange(120) % 2 == 1
    for r in ([30, 119, 119, 30], [30, 31, 47, 35], [30, 30, 119, 30]):
        rows = np.array([r], dtype=np.uint8)
        output = score.control(rows, g, 40, 2)
        assert np.array_equal(output, check.gates(rows, g, 40, 2))
        all_stop, partial, _ = output
        if r[1] == 119:
            assert not (all_stop | partial).any()
        elif r[2] == 47:
            assert not all_stop[38] and all_stop[39:].all()
            assert not partial[49] and partial[51:].all()
        else:
            assert not all_stop[33] and all_stop[34:].all()
            assert np.array_equal(partial[34:], ~g[34:])
        for kind in range(4):
            for d in [1, 4]:
                saved, events = score.track(rows, 40, kind, d)
                assert np.array_equal(np.r_[saved.flatten(), events], check.classify(rows, 40, kind, d))


@pytest.mark.parametrize("j", [0, 23, 24, 47, 48, 51, 113, 115, 116, 119])
def test_a_late_error_cannot_change_an_earlier_certification(j):
    g = np.arange(120) % 2 == 1
    z = (np.arange(120) >= 48) & ~g
    slots = np.arange(120) % 11
    pair = score.matrix(slots, 11)
    first = score.support(z, g, pair)
    z[j] = ~z[j]
    second = score.support(z, g, pair)
    assert np.array_equal(np.minimum(first, j), np.minimum(second, j))
    assert np.array_equal(first[1 + j], second[0])
    seen = score.control(first, g, 48, 2)[:2]
    changed = score.control(second, g, 48, 2)[:2]
    assert np.array_equal(seen[:, : j + 4], changed[:, : j + 4])


@pytest.mark.parametrize("source", score.SOURCE)
def test_receipt_and_action_accounting(source):
    table = json.loads((score.ROOT / "research/evidence/change-scope.json").read_bytes())
    assert table["protocol"] == score.PLAN == check.PLAN
    assert table["parent"] == score.PARENT == check.PARENT
    assert table["labels"] == score.COLUMNS == check.LABELS
    assert table["scores"] == score.TALLY == check.SCORES
    for group in table["panels"].values():
        item = group["results"][source]
        n = group["count"]
        if source in ("ideal_bank", "ignore_old", "repeat"):
            assert not item["violations"]
        for kind, world in item["worlds"].items():
            for d in ["1", "4"]:
                clean, worst, summary = world[d]
                assert summary[0] == n * (121 if source in ("repeat", "shared") else 169)
                assert all(0 <= v <= summary[0] for v in summary[1:])
                assert all(0 <= v <= n for v in clean + worst)
                assert all(x <= y for x, y in zip(clean[:4], worst[:4], strict=True))
                assert all(x >= y for x, y in zip(clean[4:], worst[4:], strict=True))
                if source in ("repeat", "ideal_bank"):
                    assert worst[1:4] == [0, 0, 0]
                    if d == "4":
                        assert worst[5] == 0
            if "actions" in world:
                v = dict(zip(table["scores"], world["actions"], strict=True))
                assert v["steps"] == 96 * n
                assert v["cancel_some"] <= v["cancel_all"]
                assert v["trails_H"] <= v["debt_H"] <= n
                assert v["trails_recent"] <= v["debt_recent"] <= n
                if kind == "fixed":
                    assert v["revealed"] == v["recent"] and not v["inside"]
