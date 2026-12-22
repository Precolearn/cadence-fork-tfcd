import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from itertools import permutations, product
from random import Random

import pytest

from tfcd.cutoff import ActivityWindow
from tfcd.journal import Record
from tfcd.movement import CHANNELS
from tfcd.selective import SITES, STRIDE, UNIT, WIDTH, Attention
from tfcd.selective_stream import Listener, Pair, detail


def obs(y, i):
    return tuple(None if k == i else (y >> k) & 1 for k in SITES)


def observe(model, y, gap=False, cycle=None):
    plan = model.request(cycle=cycle)
    return model.receive(obs(y, plan.missing), gap=gap, cycle=cycle)


def test_partial_pairs_have_no_authority_to_invent_the_missing_bit():
    for cycle in permutations(SITES):
        x = Attention()
        prior = None
        for count, y in enumerate(range(8)):
            req = x.request(cycle=cycle)
            assert req.missing == cycle[count % 3]
            partial = obs(y, req.missing)
            other = deepcopy(x)
            with pytest.raises(ValueError):
                x.receive(tuple(0 if k is None else k for k in partial), gap=False, cycle=cycle)
            assert x == other
            a = observe(x, y, cycle=cycle)
            b = observe(other, y ^ (1 << req.missing), cycle=cycle)
            assert a == b and x == other
            assert detail(a)["observed"] == list(partial)
            assert a.guess in a.options and y in a.options
            assert a.changed == (
                None if prior is None else (prior.request.visible & req.visible & (y ^ (y - 1)))
            )
            prior = a
        assert Attention.read(x.pack()) == x


def test_each_hidden_choice_uses_only_the_shared_prefix():
    for a, b in product(range(8), repeat=2):
        x = Attention()
        observe(x, a, True)
        observe(x, b)
        r = x.request()
        paired = {}
        for y in range(8):
            m = deepcopy(x)
            out = observe(m, y)
            known = y & r.visible
            assert out.request == r
            assert paired.setdefault(known, (m, out)) == (m, out)
        assert len(paired) == 4


def test_budget_staleness_and_recoverability():
    rng = Random(7078)
    m = Attention()
    reversed_bits = Attention()
    chosen = set()
    for i in range(3000):
        gap = i % 311 in (0, 2)
        y = rng.randrange(8)
        req = m.request()
        assert reversed_bits.request() == req
        assert req.missing not in chosen
        assert req.risk[req.missing] == min(req.risk[j] for j in SITES if j not in chosen)
        chosen.add(req.missing)
        a = observe(m, y, gap)
        b = observe(reversed_bits, y ^ (1 << req.missing), gap)
        assert a == b and m == reversed_bits
        assert (a.changed is None) == gap
        assert 0 < a.likelihood < UNIT
        if len(chosen) == 3:
            chosen.clear()
        if i % 29 == 0 or gap:
            m = Attention.read(m.pack())
        assert max(k.age for k in m.recent) <= 3
    assert Attention.read(m.pack()) == m
    assert len(m.counts) == WIDTH == 1044 and len(m.pack()["pairs"]) == 1392
    assert not m.used


def test_evidence_moves_with_later_observations_and_is_not_imputed():
    x = Attention()
    for k in range(900):
        a = observe(x, 7)
        if k == 0:
            assert a.hidden == 0 and a.measured == 6
            offset = 2 * STRIDE * a.request.missing
            assert not any(x.counts[offset : offset + 2 * STRIDE])
    assert a.hidden == 1 and a.likelihood > UNIT // 2
    assert Attention.read(x.pack()) == x
    for _ in range(900):
        b = observe(x, 0)
    assert b.hidden == 0 and b.likelihood < UNIT // 2
    assert Attention.read(x.pack()) == x


def test_noncanonical_history_counts_and_flags():
    x = Attention()
    observe(x, 5)
    for k, v in [
        ("rounds", True),
        ("rounds", 2),
        ("used", 0),
        ("used", 8),
        ("pairs", "a" * 40),
        ("recent", [[0, 0, 0]] * 3),
        ("recent", [[0, 0, 0], [1, 1, 2], [1, 1, 1]]),
    ]:
        raw = x.pack()
        raw[k] = v
        with pytest.raises(ValueError):
            Attention.read(raw)
    y = replace(x, counts=bytearray(WIDTH))
    with pytest.raises(ValueError):
        Attention.read(y.pack())
    z = deepcopy(x)
    z.counts[-2:] = bytes([128, 127])
    with pytest.raises(ValueError):
        Attention.read(z.pack())
    for reading in [(None, None, None), (0, 1, 0), [0, None, 1], (0, None, True)]:
        with pytest.raises(ValueError):
            x.receive(reading, gap=False)
    with pytest.raises(ValueError):
        x.request(cycle=(1, 1, 0))


def raw(i, y):
    return dict(
        at_ns=i * 40_000_000,
        **{k: [6 * (-1) ** i if y >> j & 1 else 0, 0, 9] for j, k in enumerate(CHANNELS)},
    )


def test_pair_cutoff_matches_known_bits_and_rejects_any_extra_data():
    for pos, y in product(SITES, range(8)):
        cycle = tuple([pos] + [j for j in SITES if j != pos])
        request = Attention().request(cycle=cycle)
        window = Pair(-1)
        full = ActivityWindow()
        for i in range(25):
            line = raw(i, y)
            answer, _ = full.append(line)
            with pytest.raises(ValueError):
                window.append(line, request)
            del line[CHANNELS[pos]]
            known = window.append(line, request)
            assert (known is None) == (i != 24)
        assert answer == y and known == obs(y, pos)
    assert window.n == 0


def test_segment_and_partial_restart():
    pair = Pair(-1)
    request = Attention().request()
    for i in (*range(15), *range(16, 47)):
        row = raw(i, 7)
        del row[CHANNELS[request.missing]]
        if i == 22:
            pair.append({"segment": True}, request)
        visible = pair.append(row, request)
    assert visible == obs(7, request.missing) and pair.dropped == 21 and pair.gap
    old = Listener()
    state, estimate = old.next(visible, pair.last, gap=True)
    assert old == Listener() and estimate.changed is None
    assert Listener.recover(Record(1, 0, 1, bytes(32), state.pack())) == state
    with pytest.raises(ValueError):
        state.next(obs(7, state.model.request().missing), state.through, gap=False)
    with pytest.raises(ValueError):
        Listener.recover(Record(2, 0, 2, bytes(32), state.pack()))


def test_duplex_restart_and_unrequested_input(tmp_path):
    base = [sys.executable, "-m", "tfcd.selective_stream", "--store", str(tmp_path / "only-two")]
    start = json.loads(subprocess.check_output(base, input=b"").splitlines()[0])
    assert start["next"]["need"] == ["arm", "leg"]

    def send(series, first):
        data = []
        for k in series:
            obj = raw(k, 7)
            del obj[first["next"]["withheld"]]
            data.append(json.dumps(obj) + "\n")
        output = subprocess.check_output(base, input="".join(data).encode())
        return [json.loads(line) for line in output.splitlines()]

    s, d, complete = send(range(25), start)
    assert s == start and d["kind"] == "durable" and not d["physical_authority"]
    assert not complete["pending"] and d["next"]["need"] != start["next"]["need"]
    old = raw(25, 7)
    del old[start["next"]["withheld"]]
    stale = subprocess.run(base, input=json.dumps(old).encode(), capture_output=True)
    assert stale.returncode == 2 and len(stale.stdout.splitlines()) == 1
    again, e = send(range(25, 31), d)
    assert again["sha256"] == d["sha256"]
    assert e["pending"] == 6 and e["through"] == d["through"] == 960000000
    wrong = subprocess.run(base, input=json.dumps(raw(25, 0)).encode(), capture_output=True)
    assert wrong.returncode == 2
    s2, d2, e2 = send(range(25, 50), d)
    assert s2["sha256"] == d["sha256"] and s2["next"] == d["next"]
    assert d2["second"] == 2 and e2["pending"] == 0
    snap = json.loads(subprocess.check_output([*base, "--status"]))
    assert snap["sha256"] == d2["sha256"] and snap["next"] == d2["next"]
