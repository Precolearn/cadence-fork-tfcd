from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from random import Random

import pytest

from tfcd.correspondence import translate
from tfcd.relay_book import Library
from tfcd.spotcheck import Forecast, challenge, draw, miss_bound, shortest


def trained():
    old = Library.initialize(5101).begin("dial", 240)
    lib, _ = old.check(16)
    return lib, translate(lib.bank, lib.current.graph)


def test_formula_is_over_draws_not_finished_runs():
    assert miss_bound(24, 1, 6) == Fraction(3, 4)
    for n in range(1, 33):
        for k in range(1, min(6, n) + 1):
            for d in range(n + 1):
                p = miss_bound(n, d, k)
                expect = prod(max(0, n - d - j) for j in range(k))
                assert p == Fraction(expect, prod(n - j for j in range(k)))
                if n <= 8:
                    safe = sum(1 for s in combinations(range(n), k) if min(s) >= d)
                    assert p == Fraction(safe, comb(n, k))
    for args in ((2, 3, 1), (4, 0, 5), (-1, 0, 0), (True, 0, 0)):
        with pytest.raises(ValueError):
            miss_bound(*args)


def test_path_by_direct_button_enumeration_and_canonical_order():
    model = tuple((i // 4 + i % 4) % 8 for i in range(32))

    def outcome(seq):
        covered = set()
        x = 0
        for k in seq:
            covered.add(x * 4 + k)
            x = model[x * 4 + k]
        return covered

    for targets in ((1, 5), (4, 9), (10, 14), (0, 5, 8), (2, 10, 17)):
        brute = next(
            seq
            for n in range(1, 8)
            for seq in product(range(4), repeat=n)
            if set(targets) <= outcome(seq)
        )
        assert shortest(model, 0, targets) == brute == shortest(model, 0, targets[::-1])
    assert shortest((0,) * 32, 0, (7,)) is None
    for bad in ((), (1, 1), (32,), (-1,), (True,), tuple(range(7))):
        with pytest.raises(ValueError):
            shortest(model, 0, bad)


def test_same_sample_despite_budget_and_no_keys_if_unfinished():
    lib, b = trained()
    f = Forecast.from_belief(b)
    seeds = [draw(f.pool, n, Random(72)) for n in (1, 3, 6)]
    assert seeds[0] == seeds[1][:1] == seeds[2][:1]
    assert seeds[1] == seeds[2][:3]
    t = challenge(b, lambda _: pytest.fail(), 6, 5, rng=Random(72))
    assert (
        t.outcome.reason == "inconclusive" and t.needed > 5 and not t.outcome.contacts and not t.covered
    )
    assert t.outcome.belief is b
    rig = lib.current.resume(lib.bank)
    ok = challenge(b, rig.press, 6, 24, rng=Random(72))
    assert ok.sample == t.sample == ok.covered
    assert len(ok.outcome.contacts) == ok.needed and ok.outcome.reason == "checked"
    result = lib.current.extend(ok.outcome)
    result.resume(lib.bank, verify=True)
    assert ok.outcome.belief.evidence == tuple(result.graph.cells)
    assert len(set(ok.checked)) == result.graph.known - lib.current.graph.known
    assert draw((13,), 6, Random(9)) == (13,)
    for invalid in (0, -1, True, 7):
        with pytest.raises(ValueError):
            challenge(b, lambda _: pytest.fail(), invalid, 24)


def test_earliest_contradiction_including_travel():
    lib, b = trained()
    ref = challenge(b, lib.current.resume(lib.bank).press, 6, 24, rng=Random(4))
    seen = set()
    for j, c in enumerate(ref.outcome.contacts):
        rig = lib.current.resume(lib.bank)

        def fault(key, stop=j, rig=rig):
            v = rig.press(key)
            fault.calls += 1
            assert fault.calls <= stop + 1
            return (v + 1) % 8 if fault.calls == stop + 1 else v

        fault.calls = 0
        stop = challenge(b, fault, 6, 24, rng=Random(4))
        last = stop.outcome.contacts[-1]
        assert last.surprise and len(stop.outcome.contacts) == j + 1
        i = last.origin * 4 + last.key
        seen.add(last.source)
        model = stop.outcome.belief
        assert model.evidence[i] == last.observed
        if c.source == "inferred":
            assert not model.count and stop.outcome.reason == "rejected"
        else:
            assert stop.outcome.reason == "changed" and model.evidence.count(None) == 31
    assert "inferred" in seen


def test_unresolved_completed_or_contradictory_is_not_sampled():
    base = Library.initialize(5101)
    for lib in (base.begin("dial", 24), base.begin("drum", 33), base.begin("tank", 43)):
        if lib.current.design != "dial":
            for _ in range(4):
                lib, _ = lib.check(24, verify=True)
        with pytest.raises(ValueError):
            challenge(translate(lib.bank, lib.current.graph), lambda _: pytest.fail(), 1, 24)
