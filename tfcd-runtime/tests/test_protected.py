from dataclasses import replace

import numpy as np
import pytest

from tfcd.journal import initialize, journal
from tfcd.lineage import Batch, Lineage, publish, revise
from tfcd.protected import Evaluation, Response, compatible, protect, publish_protected


def examples(who, shift=False):
    labels = np.tile(np.arange(6), 30)
    x = np.zeros((len(labels), 80))
    x[:, 0] = 1
    x[np.arange(len(x)), 1 + labels] = 1
    if shift:
        x[90:, 1:7] = 0
        x[np.arange(90, 180), 7 + labels[90:]] = 1
    return Batch(x, labels, np.full(len(labels), who))


def test_half_space_rescaling_and_all_substeps():
    rng = np.random.default_rng(54027)
    for n, k in [(66, 6), (198, 18)]:
        z = rng.normal(size=(n, 80))
        z[:, 0] = 1
        scores = rng.normal(size=(n, k))
        labels = scores.argmax(1)
        labels[-4:] = (labels[-4:] + 1) % k
        response = Response(z, np.zeros_like(scores), scores)
        delta = rng.normal(size=(80, k))
        step = protect(response, labels, delta)
        assert not np.allclose(step, delta)
        for j in range(n - 4):
            y = labels[j]
            for s in (0.25, 0.5, 0.75, 1.0):
                revised = scores[j] + s * z[j] @ step
                for a in range(k):
                    margin = min(0.5 * (scores[j, y] - scores[j, a]), 0.02)
                    assert revised[y] - revised[a] >= margin - 1e-9
        assert np.array_equal(protect(response, (scores.argmax(1) + 1) % k, delta), delta)


def test_label_conflicts_must_have_two_witnesses():
    base = np.identity(6, dtype=np.int64) * 10
    wrong = base.copy()
    wrong[[1, 4]] = wrong[[4, 1]]
    assert compatible(base, wrong)
    assert not compatible(wrong, wrong.copy())
    assert not compatible(base, np.ones((6, 6), dtype=np.int64))
    threshold = base.copy()
    threshold[1, 1] = 4
    threshold[1, 4] = 6
    threshold[4, 4] = 4
    threshold[4, 1] = 6
    assert compatible(threshold, threshold)
    threshold[1, 1] -= 1
    assert not compatible(threshold, threshold)


def test_protected_revision_changes_only_direct_weights_then_recovers(tmp_path):
    path = tmp_path / "guard"
    initialize(path)
    with journal(path) as disk:
        with pytest.raises(ValueError):
            publish_protected(disk, "waist", examples(1), examples(2))
        publish(disk, "waist", examples(1), examples(2))
        old = Lineage.load(disk.current, "waist")
        expected = old.current.encode()
        decision = publish_protected(disk, "waist", examples(3, True), examples(4, True))
        assert decision.aligned and decision.best() and decision.best().lost_review == 0
    with journal(path) as disk:
        new = Lineage.load(disk.current, "waist")
        assert new.rollback().current.encode() == expected
        assert new.current.encode() != expected and old.current.encode() == expected
        assert not np.array_equal(new.current.model.linear, old.current.model.linear)
        for field in ("mean", "scale", "routes", "columns", "slots"):
            assert np.array_equal(getattr(old.current.model, field), getattr(new.current.model, field))
        assert sum(decision.best().fresh) > sum(decision.initial)
        bad = examples(5, True)
        invalid = replace(bad, labels=(bad.labels + 1) % 6)
        denied = publish_protected(disk, "waist", invalid, replace(invalid, who=bad.who + 1))
        assert denied.best() is None and not denied.aligned
    with journal(path) as disk:
        again = Lineage.load(disk.current, "waist")
        assert (
            again.current.encode() == new.current.encode()
            and again.rollback().current.encode() == expected
        )
        assert again.clock == 3 and again.sources == (*new.sources, (5, 0), (6, 1))
        prior = disk.current
        with pytest.raises(ValueError):
            publish_protected(disk, "waist", examples(6), examples(7))
        assert prior == disk.current


def test_review_cannot_affect_fitted_weights():
    old, _ = revise("waist", examples(1), examples(2))
    work = Evaluation(old, examples(3, True), examples(4, True))
    base = work.decide(work.training.labels, work.review.labels)
    different = work.decide(work.training.labels, (work.review.labels + 1) % 6)
    for a, b in zip(base.raw + base.guarded, different.raw + different.guarded, strict=True):
        assert np.array_equal(a.weights, b.weights)
    assert (
        base.initial != different.initial
        and base.summary()["accepted"]
        and not different.summary()["accepted"]
    )
