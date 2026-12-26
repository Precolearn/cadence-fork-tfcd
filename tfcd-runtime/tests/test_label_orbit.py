"""Owner quotas, exact ties, delayed alarm boundaries, minima and shared denominators."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_label_orbit as audit
import label_orbit_eval as study
import label_orbit_scores as score


def donors():
    parts = [[0, i % 2, 1] for i in range(6)] + [[0, 1] for _ in range(3)]
    who = np.repeat([27, 12, 25, 17, 30, 5, 8, 21, 14], list(map(len, parts)))
    return np.concatenate(parts), who


@pytest.mark.parametrize("seed", [0, 45, 971, 46892])
def test_owner_counts_and_unique_reference(seed):
    y, who = donors()
    order = np.random.default_rng(seed).permutation(24)
    y, who = y[order], who[order]
    patterns, radius = study.assignments(y, who)
    assert np.array_equal(patterns, audit.alternatives(y, who))
    assert np.array_equal(np.bincount(radius), study.SHELLS)
    for label in np.unique(who):
        mask = who == label
        assert (patterns[:, mask].sum(1) == y[mask].sum()).all()
    assert np.array_equal(patterns[radius == 0], y[None, :])


@pytest.mark.parametrize("what", ["single", "merge", "unmixed", "third", "short"])
def test_bad_quota(what):
    y, p = donors()
    if what == "single":
        p[1] = 3
    if what == "merge":
        p[p == 17] = 5
    if what == "unmixed":
        y[:3] = 1
    if what == "third":
        y[2] = 2
    if what == "short":
        p = p[:-1]
    with pytest.raises(RuntimeError):
        study.assignments(y, p)


@pytest.mark.parametrize("margin", [-1.0, 0.0, 1.0])
def test_tie_is_one(margin):
    design = np.tile([0.0, 0.0, 0.0, 0.0, 1.0], (48, 1))
    design[::2, 0] = 1
    design[1::2, 0] = -1
    y = (design[:, 0] > 0).astype(int)
    query = np.array([margin * 2.0**-52, 0.0, 0.0, 0.0, 1.0])
    assert study.rational(design, y, query) == audit.certificate(design, y, query) == int(margin >= 0)


def test_gain_and_eligibility_are_different():
    y, p = donors()
    labels, r = study.assignments(y, p)
    data = np.zeros((study.COUNT, 19), "i1")
    home = np.flatnonzero(r == 0)[0]
    other = (home + 1) % study.COUNT
    data[home, [0, 2, 3, 10]] = [1, 1, -1, -1]
    data[other, [0, 7]] = [1, -1]
    entry, by_count = score.compare(data, r, [0, 0, 0, 1, 1])
    independent, groups = audit.tally(data, labels, y)
    assert entry == independent
    assert by_count.tolist() == groups.tolist()
    assert entry["total"][3:] == [-1, 1, 1, 5831, 0, 2, 5830, 0, 0]


@pytest.mark.parametrize("col,value", [(0, 2), (1, -1), (15, 1), (18, -2)])
def test_malformed_history(col, value):
    y, p = donors()
    _, r = study.assignments(y, p)
    data = np.zeros((study.COUNT, 19), "i1")
    data[0, col] = value
    with pytest.raises(RuntimeError):
        score.compare(data, r, [0] * 5)


def test_batch_gate_cannot_use_only_the_pooled_sum():
    blocks = np.zeros((2, 3, 3, 10, 12), int)
    blocks[:, :, 1, 1, 4] = 9
    assert score.summary(blocks)[1]
    blocks[1, 2, 0, 1, 4] = 5
    assert not score.summary(blocks)[1]
    blocks[1, 2, 0, 1, 4] = -9
    blocks[1, 2, 2, 1, 4] = -9
    report, good = score.summary(blocks)
    assert not good and report["all"][2]["numerator"] == [-9, 9, -9, 0, 18]


def test_last_step_reset_cannot_see_its_own_loss():
    e = np.full((2, 632), -1)
    e[0, -8:] = 1
    e[1, -9:] = 1
    where = audit.last_reset(e)
    assert not where[0].any()
    assert where[1, -1] == 631 and not where[1, :-1].any()
    assert audit.available(np.array([[1, -1, -1, 1, 1]])).tolist() == [[True, True, True, False, False]]


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    return study.compiler(tmp_path_factory.mktemp("orbit"))


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("hits,positive", [(24, 3), (23, 3), (34, 2), (34, 34), (24, 33), (31, 12)])
def test_real_c_warmup_and_personal_account(compiled, hits, positive, ready):
    rng = np.random.default_rng(94)
    owner = np.arange(632) % 9
    guess = rng.integers(0, 2, (5, 632))
    guess[:, :36] = np.arange(36) < positive
    truth = rng.integers(0, 2, 632)
    truth[:36] = guess[0, :36] ^ (np.arange(36) >= hits)
    local = rng.integers(0, 2, 632)
    ref = local.copy()
    # Make one loss in the last decision possible even when no candidate is eligible.
    local[-1] = truth[-1]
    ref[-1] = 1 - truth[-1]
    real = study.replay(compiled, guess, owner, truth, local, ref, ready)
    expected = audit.audit(guess, truth, owner, local, ref, ready)
    assert np.array_equal(real, expected)
    assert np.all(real[:, 0] == (ready and hits >= 24 and 3 <= positive <= 33))


@pytest.mark.parametrize(
    "column,bad", [(0, 2), (0, 256), (1, -1), (1, 9), (1, 256), (2, 2), (3, -1), (4, 2)]
)
def test_no_wrapping_or_invalid_codes(compiled, column, bad):
    parts = [np.zeros((1, 632), int), *(np.zeros(632, int) for _ in range(4))]
    parts[1] = np.arange(632) % 9
    parts[column].flat[0] = bad
    with pytest.raises(RuntimeError):
        study.replay(compiled, *parts, True)
