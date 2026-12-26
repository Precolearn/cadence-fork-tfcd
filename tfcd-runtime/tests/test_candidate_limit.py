"""Guard delayed prefix comparisons against leakage and false candidate promises."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import candidate_limit_scores as score
import check_candidate_limit as check
from frozen_forecasts import propose


def simulate(y, opts):
    return {tag: (a, v) for tag, a, v in score.decisions(y, opts, opts[1], len(y))}


@pytest.mark.parametrize("width", list(range(1, 6)))
def test_margin_matches_all_assignments(width):
    for options in product(range(1 << width), repeat=2):
        price = check.min_needed((1, 0), options)
        for mask in range(1, 1 << width, 2):
            for credit in range(3):
                first_bad = check.risk_limit(price, mask, credit)
                for radius in (0, 1, 2, 5):
                    assert score.permit(credit, mask, options, (1, 0), radius) == (radius < first_bad)


@pytest.mark.parametrize("n", list(range(1, 10)))
def test_union_not_single_center(n):
    for d in range(n + 1):
        complement = (1 << d) - 1
        pairs = [(j.bit_count(), (j ^ complement).bit_count()) for j in range(1 << n)]
        for a, b in product(range(n + 1), repeat=2):
            assert score.covers_two(n, d, a, b) == all(i <= a or j <= b for i, j in pairs)
    assert score.covers_two(1, 1, 0, 0)


@pytest.mark.parametrize("step", list(range(20, 34)))
def test_unseen_labels_and_future_predictions_do_not_affect_this_action(step):
    n = 36
    y = [1] * n
    a = [[1] * n, [0] * n, [int(j % 2 == 0) for j in range(n)]]
    baseline = simulate(y, a)
    for j in range(step - 4, n):
        labels = y.copy()
        labels[j] ^= 1
        variants = [v[: step + 1] + [1 - x for x in v[step + 1 :]] for v in a]
        changed = simulate(labels, variants)
        for key in set(changed) - {"personal", "wait20"}:
            assert changed[key][0][: step - 19] == baseline[key][0][: step - 19]


@pytest.mark.parametrize("j", list(range(20, 29)))
def test_denial_is_five_steps_late_and_not_retroactive(j):
    n = 34
    y = [1] * j + [0] * (n - j)
    opts = [[1] * n, [0] * n]
    a = simulate(y, opts)
    chosen, end = a["0"]
    assert end == j + 5
    assert list(chosen) == [1] * (j + 5 - 20) + [0] * (n - j - 5)
    if j == 20:
        fields, when = score.summarize(y, chosen, opts, end)
        assert fields["caught_late"] == 1 and when == [20, 20, 25, -5, 0]
    assert not any(a["unbounded"][0])


def test_already_reported_is_not_the_same_as_total_so_far():
    n = 28
    opts = [[1] * n, [0] * n]
    y = [1] * 16 + [0] + [1] * (n - 17)
    out = simulate(y, opts)
    assert out["1"][0][:2] == (0, 1)
    assert out["0"][0][:2] == (1, 0)
    assert out["0"][1] == 21


@pytest.mark.parametrize("radius", [0, 1, 2, 4, 8, 12, 16, 20, 24, 32])
def test_when_promise_holds_every_true_prefix_is_safe(radius):
    n = 27
    for suffix in product(range(2), repeat=7):
        y = (1,) * 20 + suffix
        opts = ((1,) * n, (0,) * n, (1,) * 20 + (0,) * 7)
        intentional = min(sum(a != b for a, b in zip(y, w, strict=True)) for w in opts)
        actions, veto = simulate(y, opts)[str(radius)]
        assert (veto == -1) == (intentional <= radius)
        fields, where = score.summarize(y, actions, opts, veto)
        if fields["debt"]:
            assert intentional > radius and fields["caught_late"] and where[3] >= -5


def test_tie_and_debt_do_not_create_authority():
    assert propose([7, 5, 5]) == 0 and propose([7, 4, 4]) == 1
    assert not score.permit(0, 1, [1, 0], [0, 0], 0)
    assert not score.permit(0, 1, [1], [0], 1)
    assert not score.permit(0, 1, [1, 1], [2, 2], 1)
    assert score.permit(0, 1, [1, 0], [1, 2], 1)
    assert score.permit(1, 1, [0], [0], 0)
    assert not score.permit(1, 3, [0], [0], 0)


def test_run_contract():
    data = json.loads((score.ROOT / "research/evidence/candidate-limit.json").read_bytes())
    assert data["caps"] == {"native": 35, "dual64": 42}
    for k, j in data["cells"].items():
        assert len(j) == 12
        values = [v["policies"] for v in j.values()]
        assert all(v["unbounded"]["borrow"] == v["batch"]["borrow"] == 0 for v in values)
        assert all(not v["personal"]["debt"] for v in values)
        assert sum(v["wait20"]["default_loss"] for v in values) == (52 if k == "dual64" else 71)
        assert sum(v["rolling"]["debt"] for v in values) == (752 if k == "dual64" else 664)
