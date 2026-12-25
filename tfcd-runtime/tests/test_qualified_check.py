"""Check the admission bit, actual group sizes and raw answer branches of the held-out trials."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_qualified_check as replay
import qualified_check_eval as build
import qualified_check_scores as policy
from test_wear_transfer import record


@pytest.mark.parametrize("kind", policy.METHODS)
def test_earlier_opportunity_requires_no_answer(kind):
    for steps in product(range(16), repeat=3):
        issued = list(policy.members(steps, kind))
        path = [(k, i) for i, k in enumerate(steps)]
        take = [i for _, i in replay.offers(path, kind)]
        assert [j for j, x in enumerate(issued) if x] == take
        assert issued[:2] == list(policy.members(steps[:2], kind))
    if kind in ("started", "same_first", "withdraw"):
        assert list(policy.members((10, 10, 11, 10, 15, 7, 9), kind)) == [
            False,
            False,
            True,
            True,
            False,
            False,
            True,
        ]


@pytest.mark.parametrize("kind", policy.METHODS)
def test_reprice_after_a_single_incorrect_reply(kind):
    for sequence in product(((3, True), (9, False), (10, True)), repeat=4):
        bill, _ = policy.decide(sequence, kind)
        original = []
        for bad in range(bill + 1):
            paid, choices = policy.decide(sequence, kind, bad)
            assert paid == sum(f for _, f in choices)
            original.append(tuple(choices))
            net = 0
            for (_, good), (take, _) in zip(sequence, choices, strict=True):
                net += take * (1 if good else -1)
                assert net >= 0
        assert sorted(original) == sorted(replay.alternatives(kind, sequence))


def test_operator_disagreement_does_not_leak_to_next_temporal_history():
    rec = [record(60, 1, 3), record(63, 1, 10), record(62, 1, 10, rep=10)]
    a = policy.report(np.frombuffer(b"".join(rec), "u1").reshape(-1, 19), 21)
    assert a == replay.verify_group(rec, 21, range(9, 33))
    assert a["methods"]["started"]["admitted"] == 2
    assert a["methods"]["open"]["admitted"] == 3
    assert a["methods"]["narrow"]["admitted"] == 1
    assert a["methods"]["started"]["risk"]["clean"]["protected"] == 21
    assert not a["passed"]


@pytest.mark.parametrize("count", [21, 30])
def test_no_padding_in_lowest_individual_margin(count):
    entries = [record(60 + i, i) for side in (1, 2) for i in range(side, count + 1, 2)]
    result = policy.report(np.frombuffer(b"".join(entries), "u1").reshape(-1, 19), count)
    assert result == replay.verify_group(entries, count, range(9, 33))
    clean = result["methods"]["started"]["risk"]["clean"]
    assert clean["minimum"] == 1 and clean["protected"] == count
    assert not result["passed"]


def test_distinct_twenty_one_for_transfer():
    # Only the last 21 subjects belong to this panel. Supply 40 examples per label.
    people = np.repeat(np.arange(1600, 1651), 80)
    x = np.arange(4 * len(people)).reshape(-1, 4)
    raw = x, np.arange(len(people)) % 2, people, np.ones(len(people), bool)
    parts = build.other(raw)
    for i, (expected, found) in enumerate(zip(replay.tail(raw), parts, strict=True)):
        for old, new in zip(expected, found, strict=True):
            np.testing.assert_array_equal(old, new)
        assert min(found[0][:, 0]) >= 30 * 80 * 4
        assert set(found[2]) == set(range(2 - i, 22, 2))
    raw[3][-80:] = False
    with pytest.raises(RuntimeError, match="other people"):
        build.other(raw)


def test_bounds_on_owner_and_clock():
    value = record(60, 22)
    with pytest.raises(RuntimeError, match="recipient set"):
        policy.report(np.frombuffer(value, "u1").reshape(-1, 19), 21)
    with pytest.raises(ValueError, match="subject"):
        replay.verify_group([value], 21, range(9, 33))
    twice = record(61, 1) * 2
    with pytest.raises(RuntimeError, match="chronology"):
        policy.report(np.frombuffer(twice, "u1").reshape(-1, 19), 21)


def test_fresh_har_draws_keep_their_real_numbers(tmp_path, monkeypatch):
    calls = []

    def stub(data, place, reps, *, origin, loader):
        calls.append((place.name, min(reps), max(reps), origin, loader))
        return b"", "dry"

    monkeypatch.setattr(build, "extract", stub)
    monkeypatch.setattr(build, "parse", lambda p: {k: (None, None) for k in ("phone", "watch")})
    monkeypatch.setattr(
        build,
        "digest",
        lambda p: {".md": build.PLAN, ".json": build.BASELINE, ".zip": build.SOURCE}[p.suffix],
    )
    build.capture(tmp_path / "har.zip", None, tmp_path / "test")
    assert calls == [
        ("har-345", 345, 368, 336, build.banks),
        ("har-369", 369, 392, 360, build.banks),
        ("phone", 33, 56, 0, build.split),
        ("watch", 33, 56, 0, build.split),
        ("phone-new", 33, 56, 0, build.other),
        ("watch-new", 33, 56, 0, build.other),
    ]
