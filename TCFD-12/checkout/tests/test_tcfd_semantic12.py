"""Single-clause semantics tests, independent of the agent and any task panel."""

from collections import Counter

import numpy as np
import pytest

from benchmarks.tcfd import semantic12 as sem


def test_balanced_curriculum_and_non_lexical_input_boundaries() -> None:
    counts = Counter(i for _, i in sem._TRAIN)
    assert set(counts) == set(range(len(sem.OPS)))
    assert len(set(counts.values())) == 1
    assert len(set(s for s, _ in sem._TRAIN)) == sem.Semantic.training_size
    assert not sem._encode("□ 123 □ 45").any()
    assert sem._ngrams("甲□乙") == {"甲", "乙"}
    assert sem._ngrams("甲乙") == {"甲", "乙", "甲乙"}
    assert np.array_equal(sem._encode("再加 □"), sem._encode("再加 12"))


def test_training_and_matched_negative_controls() -> None:
    model = sem.Semantic(21)
    assert model.lessons == 64
    # Cadence omits a parameter update when the lesson has no surprise.
    assert 0 < model.brain.learner.updates <= model.lessons
    assert model.train_seconds > 0
    trained, untrained, shuffled = [
        sum(method(text) == sem.OPS[y] for text, y in sem._TRAIN)
        for method in (model.choose, model.predict_untrained, model.predict_shuffled)
    ]
    assert trained > 0.9 * model.training_size
    assert max(untrained, shuffled) < trained / 2
    assert sem._trained(21, "untrained")[0].learner.updates == 0
    assert 0 < sem._trained(21, "shuffled")[0].learner.updates <= model.lessons


def test_raw_motor_output_and_private_fresh_instances() -> None:
    a, b = sem.Semantic(), sem.Semantic()
    assert a.brain is not b.brain
    assert a.train_seconds == b.train_seconds
    for phrase in ("接著再乘□", "將□與□加總", "從□移走□", "和□比較"):
        op, margin = a.raw(phrase)
        phase = b.brain.imagine([sem._encode(phrase)[None]])[0]
        assert np.all(phase.qualified)
        scores = phase.state.activation[0, b.brain.motor_index]
        assert op == sem.OPS[int(scores.argmax())]
        assert margin == pytest.approx(float(np.diff(np.sort(scores)[-2:])[0]))
        assert a.choose(phrase) == b.choose(phrase)
    assert not a.brain.pending_feedback


@pytest.mark.parametrize("clause", ["", "□", "□ □", "□霧霾□", "1234"])
def test_no_features_no_action(clause: str) -> None:
    model = sem.Semantic()
    assert model.raw(clause) == ("", 0)
    assert (
        model.choose(clause)
        == model.predict_untrained(clause)
        == model.predict_shuffled(clause)
        == ""
    )


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        sem.Semantic(-1)
    with pytest.raises(ValueError):
        sem.Semantic(True)
    with pytest.raises(ValueError):
        sem.Semantic().choose("甲" * 1025)
