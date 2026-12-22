import itertools
import json

import numpy as np
import pytest

from tfcd import invention as iv
from tfcd.challenges import Challenge, exercises
from tfcd.compare_lab import deck
from tfcd.comparisons import ANSWERS, LIMIT, Comparisons, Pair, Topic
from tfcd.journal import initialize, journal
from tfcd.life import Mind


def choice(pair):
    a, b = (abs(x[-1] - x[0]) for x in (pair.left, pair.right))
    return 1 if a > b else 2 if a < b else 0


def begin():
    b = Comparisons()
    d = deck(200, "chest")
    for _ in range(16):
        q = d.question(b.topic("變幅"))
        if q is None:
            break
        b = b.learn("變幅", q.pair, choice(q.pair))
    for _ in range(8):
        r = Challenge.from_topic(b.topic("變幅"), b.checks.get("變幅", ()))
        if r.complete:
            break
        b = b.check("變幅", choice(exercises()[r.question]))
    return b


def test_candidate_batches_match_sparse_interpreter_and_stay_inside_integer_bounds():
    rng = np.random.default_rng(3391)
    for n in (8, 9, 25, 32, 63, 64):
        p = Pair(*(tuple(x) for x in rng.choice([-LIMIT, 0, LIMIT], (2, n)).tolist()))
        groups = iv.counts(p)
        assert sum(groups) == iv.ANY and groups[0] | groups[1] | groups[2] == iv.ANY
        for x in (p.left, p.right):
            assert iv.values(x) == [iv.scalar(x, i) for i in range(0, iv.SIZE, 2)]
        for i in range(iv.SIZE):
            assert iv.sparse(p, 1 << i) == [next(j for j, bits in enumerate(groups) if bits & (1 << i))]
    assert len(iv.questions()) == len({q.identity for q in iv.questions()}) == 384
    assert not {q.identity for q in iv.questions()} & {q.identity for q in exercises()}
    with pytest.raises(ValueError):
        list(iv.indices(-1))


def test_query_partition_compression_is_exact_including_ties_and_undo():
    for j in range(0, 32, 4):
        p = iv.questions()[j]
        t = Topic().taught(p, choice(p))
        c = iv.Search.begin(t)
        assert j in c.excluded
        while not c.complete:
            remaining = [i for i in range(384) if i not in c.chosen + c.excluded]
            candidates = [
                i for i in remaining if all(c.masks[-1] & a != c.masks[-1] for a in iv.table()[i])
            ]
            expected = min(candidates or remaining, key=lambda i: iv.rank(c.masks, iv.table()[i]))
            assert c.question == expected
            c = c.accept(choice(iv.questions()[c.question]))
        assert c.complete and c.n and c.question is None


def test_synthesis_from_rejected_meaning_can_be_undone_and_preserves_other_topics(tmp_path):
    start = begin()
    assert start.status("變幅")["survivors"] == 0
    b = start
    for n in range(iv.LIMIT):
        query = b.propose("變幅")
        assert not query.complete
        p = query.pair(query.question)
        b = b.extend("變幅", choice(p))
        assert b == Comparisons.read(json.loads(json.dumps(b.pack())))
        if n + 1 < iv.LIMIT:
            assert b.compare(["變幅"], p)["winner"] is None
    assert b.status("變幅")["readings"] == ["減掉起點 → 取絕對值 → 末值較大"]
    for source in ("leg", "voltage", "cart"):
        for pick in deck(200, source).picks:
            assert b.compare(["變幅"], pick.pair)["winner"] == ANSWERS[choice(pick.pair)]
    with pytest.raises(ValueError):
        b.extend("變幅", 2)
    with pytest.raises(ValueError):
        b.learn("變幅", p, 0)
    with pytest.raises(ValueError):
        b.check("變幅", 1)
    altered = b.learn("待定", p, 2)
    assert altered.undo("待定") == b
    root = tmp_path / "mind"
    initialize(root)
    with journal(root) as store:
        mind = Mind.recover(store)
        mind.comparisons = altered
        mind.clock = 100
        store.publish(mind.clock, mind.pack())
    with journal(root) as store:
        mind = Mind.recover(store)
        assert mind.comparisons == altered and not mind.live
        for _ in range(iv.LIMIT):
            b = b.undo("變幅")
        assert b == start


def test_extension_requires_well_formed_evidence_and_cannot_skip_incomplete_review():
    b = begin()
    with pytest.raises(ValueError):
        b.undo("變幅").propose("變幅")
    with pytest.raises(ValueError):
        b.propose("陌")
    for bad in (True, -1, 3, None, ["1"]):
        with pytest.raises(ValueError):
            b.extend("變幅", bad)
    b = b.extend("變幅", 0)
    for j, bad in (
        (0, ""),
        (1, {}),
        (1, {"變幅": [0] * 19}),
        (1, {"變幅": [False]}),
        (1, {"變幅": [1]}),
        (2, {"變幅": "a" * 64}),
    ):
        saved = b.pack()
        saved["$extend"][j] = bad
        with pytest.raises(ValueError):
            Comparisons.read(saved)


def test_three_error_sets_match_explicit_counts():
    for stream in itertools.product(range(3), repeat=7):
        m = (iv.ANY,) * 4
        for a in stream:
            m = iv.update(m, (iv.ANY, 0, 1)[a])
        assert m == tuple(
            (iv.ANY if 7 - stream.count(0) <= k else (1 if stream.count(1) <= k else 0)) for k in range(4)
        )
