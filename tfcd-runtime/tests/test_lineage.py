import io
import json
from dataclasses import replace

import numpy as np
import pytest

from tfcd.dormant import Circuit
from tfcd.evolve import NAMES, Follower, info, parse
from tfcd.journal import Record, initialize, journal
from tfcd.lineage import MAX_IDS, PRACTICE, REVIEW, Batch, Lineage, Revision, _examples, publish, revise


def batch(who, axis=0, move=0):
    labels = np.arange(300) % 6
    x = np.zeros((len(labels), 80))
    x[:, 0] = 1.0
    x[np.arange(len(x)), axis + labels + 1] = 1.0
    return Batch(x, (labels + move) % 6, np.full(len(x), who))


def test_a_later_same_domain_extension_must_be_reversible_and_not_contaminate_review(tmp_path):
    root = tmp_path / "actors"
    initialize(root)
    with journal(root) as owner:
        assert publish(owner, "waist", batch(0), batch(1)).accepted
        first = Lineage.load(owner.current, "waist")
        locked = owner.current
        with pytest.raises(ValueError):
            publish(owner, "waist", batch(1), batch(2))
        assert owner.current == locked
    observer = Follower(root, "waist")
    with journal(root) as owner:
        assert observer.refresh() == (True, 0)
        assert publish(owner, "waist", batch(2, 6), batch(3, 6)).accepted
        assert observer.refresh() == (True, 0)
        assert observer.record == locked
        stats = info(owner.current, "waist")
        assert stats["rewind"] is True and stats["generation"] == 2
    assert observer.refresh() == (False, 0)
    assert observer.record.generation == 2
    with journal(root) as owner:
        current = Lineage.load(owner.current, "waist")
        rollback = current.rollback()
        assert rollback.current.encode() == first.current.encode()
        tx = owner.publish(rollback.clock, rollback.pack())
    assert observer.refresh() == (False, 0)
    with pytest.raises(ValueError):
        rollback.rollback()
    with pytest.raises(ValueError):
        Lineage.load(replace(tx, tick=4), "waist")
    with pytest.raises(ValueError):
        Lineage.load(tx, "pocket")
    assert Lineage.load(tx, "waist").pack() == rollback.pack()
    assert observer.model.pack() == first.current.model.pack()
    rows = [(np.zeros(3), 20_000_000 * (j + 100 * (j >= 126))) for j in range(254)]
    events = list(observer.observe(rows))
    assert len(events) == 1 and events[0]["stream"] == 1
    assert events[0]["generation"] == 3 and events[0]["physical_authority"] is False


def test_shifted_labels_fool_fresh_validation_but_not_the_incumbent():
    first, _ = revise("waist", batch(0), batch(1))
    second, verdict = revise("waist", batch(2, move=1), batch(3, move=1), first)
    assert verdict.proposed and not verdict.retained
    assert not verdict.accepted and second.current.encode() == first.current.encode()
    assert second.clock == first.clock + 1
    with pytest.raises(ValueError):
        revise("waist", batch(2), batch(2), first)


def test_full_watch_lineage_with_two_models_fits_one_transaction():
    c = Circuit(
        "watch", np.zeros(80), np.ones(80), np.zeros((80, 18)), 0, np.zeros((64, 80)), np.zeros((18, 64))
    )
    x = np.random.default_rng(222).random((18 * 16, 80))
    x[:, 0] = 1
    y = np.arange(len(x)) % 18
    revision = Revision(
        c, _examples(x[:198], y[:198], (), 18, PRACTICE), _examples(x[198:], y[198:], (), 18, REVIEW)
    )
    state = Lineage(revision, revision, tuple((i, i % 2) for i in range(MAX_IDS)), 2)
    raw = state.pack()
    assert len(Record(2, 0, 2, bytes(32), raw).encode()) == 244025 < 262144
    assert Lineage.restore(raw, "watch").pack() == raw
    with pytest.raises(ValueError):
        Lineage.restore(raw[:-1], "watch")


def test_text_interface_requires_a_complete_distinct_review():
    rows = [
        dict(use=use, group=group, label=label, g=[[float(j), 0, 1]] * 128)
        for group, use in enumerate(("fit", "review"))
        for j, label in enumerate(NAMES["waist"])
    ]
    raw = "\n".join(json.dumps(r) for r in rows)
    a, b = parse(io.StringIO(raw), "waist")
    assert a.x.shape == b.x.shape == (6, 80) and not np.array_equal(a.who, b.who)
    rows[0]["g"][0][0] = True
    with pytest.raises(ValueError):
        parse(io.StringIO(json.dumps(rows[0])), "waist")
    with pytest.raises(ValueError):
        parse(io.StringIO(""), "waist")
