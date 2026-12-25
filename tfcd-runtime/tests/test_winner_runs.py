"""Distinguish observed support for persistence from knowledge of future winners."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_winner_runs as other
import winner_runs_scores as study


def series(y, d=1, gap=1, flip=-1):
    return [(i + int(i > d) * (gap - 1), 1, c, c ^ int(i == flip)) for i, c in enumerate(y)]


@pytest.mark.parametrize("length", [1, 2, 3, 5, 8, 14])
def test_compatible_minimum_includes_every_unsettled_choice(length):
    for n in range(1, 6):
        for bits in product((0, 1), repeat=n):
            assert study.contract(bits, length) == other.legal(bits, length)
            for m in range(n):
                for actions in product((0, 1), repeat=n - 1):
                    known = bytes(bits[:m])
                    chosen = bytes((*actions, 1))
                    assert study.margin(length, known, chosen) == other.direct(length, known, chosen)


@pytest.mark.parametrize("d", [1, 2, 4])
@pytest.mark.parametrize("gap", [1, 2, 7])
@pytest.mark.parametrize("method", ["last", "two", "free", "short", "long"])
def test_suffix_censoring_and_every_single_flip(d, gap, method):
    L = study.LENGTHS[method](d)
    for bits in product((0, 1), repeat=6):
        for flip in range(-1, len(bits)):
            events = series(bits, d, gap, flip)
            actual = study.choose(events, True, d, method)
            alt = [(t, p, 2 * z - 1, v) for t, p, z, v in events]
            x, y, counts = other.evaluate(alt, True, d, method, L)
            assert actual == (x, y)
            assert list(study.status(events, *actual, True, d, method)) == counts
            if method == "free":
                assert not any(x)
            if study.contract(bits, L) and (method != "last" or flip < 0):
                assert counts[10] == 0


@pytest.mark.parametrize("d", range(1, 17))
@pytest.mark.parametrize("kind", ["last", "dense", "sparse"])
def test_boundary_uses_declared_clock(d, kind):
    witness = study.witness(d, kind)
    assert witness == other.edge(d, kind)
    assert witness["gain"] == -1
    if kind != "sparse":
        assert witness["times"] == list(range(len(witness["times"])))
    else:
        assert witness["times"][d + 1] - witness["times"][d] == d
    n = witness["positive"] + 1
    data = series([1] * n + [0] * d, d, (d if kind == "sparse" else 1), witness["corrupt"])
    actions, _ = study.choose(data, True, d, "last" if kind == "last" else "two")
    assert sum(actions[:n]) == sum(actions[n:]) == d


@pytest.mark.parametrize("d", range(1, 9))
def test_first_use_after_two_positive_receipts_and_no_earlier(d):
    words = [1] * (d + 2)
    c, stop = study.choose(series(words), True, d, "short")
    assert c == bytes(d + 1) + b"\x01" and not any(stop)
    changed = series([*words[:-1], 0])
    assert study.choose(changed, True, d, "short") == (c, stop)
    assert not study.contract([*words[:-1], 0], d + 2)


def test_local_win_misreported_and_borrowing_across_people():
    assert study.choose(series([0, 0], flip=0), True, 1, "last")[0] == b"\0\1"
    assert study.choose(series([0, 0], flip=0), True, 1, "two")[0] == b"\0\0"
    people = [(0, 1, 1, 1), (1, 1, 1, 1), (2, 2, 0, 0)]
    assert study.choose(people, True, 1, "long")[0] == bytes(3)
    assert study.choose(people, False, 1, "long")[0] == b"\0\0\1"


def test_irreversible_stop_when_even_a_false_receipt_cannot_explain_the_word():
    data = series([1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    yes, veto = study.choose(data, True, 1, "long")
    assert yes[:3] == b"\0\0\1"
    assert veto == bytes(4) + b"\1" * 7
    assert not any(yes[4:])
    assert study.margin(5, b"\1\1\0", bytes(4)) == 0
    assert study.margin(5, b"\1\1\0\0", bytes(5)) is None


def test_last_reply_can_refute_without_a_new_decision():
    data = series([1, 1, 0, 0])
    c, stop = study.choose(data, True, 1, "long")
    values = dict(zip(study.COLUMNS, study.status(data, c, stop, True, 1, "long"), strict=True))
    assert not any(stop) and values["all_receipts"] == 1 and values["first_loss"] == 1
    late = [(t + 676, p, z, y) for t, p, z, y in data]
    values = dict(zip(study.COLUMNS, study.status(late, c, stop, True, 1, "long"), strict=True))
    assert values["all_receipts"] and not values["by_horizon"]


def test_all_teams_require_reality_and_observable_evidence():
    saved = json.loads((study.ROOT / "research/evidence/winner-runs.json").read_bytes())
    assert saved["fields"] == list(study.COLUMNS) == other.FIELDS
    main = [row["methods"][study.MAIN] for page in saved["panels"].values() for row in page.values()]
    assert len(main) == 12 and all(not p["passed"] for p in main)
    stats = [w for m in main for w in m["worlds"].values()]

    def count(key):
        return sum(w[study.COLUMNS.index(key)] for w in stats)

    assert [count(f) for f in ("offers", "paths", "take", "wins", "gain")] == [
        114035,
        29648,
        557,
        395,
        233,
    ]
    assert [count(f) for f in ("invalid", "withdraw", "all_receipts", "personal", "loss_unresolved")] == [
        3097,
        0,
        21,
        150,
        138,
    ]
    assert count("good_contract_loss") == 0
