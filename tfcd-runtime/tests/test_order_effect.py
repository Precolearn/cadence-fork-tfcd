"""Timing and order controls, including all orderings of the shortest witnesses."""

import json
import sys
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_order_effect as independent
import order_effect_scores as study


def test_rational_comparison_is_strict_and_resolves_log_four():
    study.bracket()
    with localcontext() as ctx:
        ctx.prec = 65
        x = D(4).ln() * study.SCALE
        assert study.LOW < x < study.LOW + 1
    assert not study.exceeds(study.LOW, study.SCALE)
    assert study.exceeds(study.LOW + 1, study.SCALE)
    with pytest.raises(RuntimeError, match="indeterminate"):
        study.exceeds(2 * study.LOW + 1, 2 * study.SCALE)


@pytest.mark.parametrize("step", [1, 2, 7, 8, 42, 93])
@pytest.mark.parametrize("threshold", [0, 1])
def test_prefix_sums_agree_on_every_six_bit_order(step, threshold):
    times = tuple(4 + i * step for i in range(6))
    for bits in product(range(2), repeat=6):
        assert study.rerun(times, bits, threshold) == independent.recover(times, bits, bool(threshold))


@pytest.mark.parametrize("times", [(0, 1, 7, 8), (0, 1, 2, 3), (2, 5, 10, 11), (0, 1, 2, 679)])
def test_conditional_means(times):
    for bits in product(range(2), repeat=4):
        raw, size, means, contrast = study.summarize(times, bits)
        assert (size, means, contrast) == independent.verify_order(times, bits, raw)
        assert all(Fraction(0) <= x <= 1 for a in means for x in a)


def test_first_hit_survives_gaps_but_the_endpoint_does_not():
    t = (0, 1, 7, 8)
    bits = (1, 1, 0, 0)
    switches, flags, first, choices = study.rerun(t, bits)
    assert switches == first == 1
    assert choices == bytes([0, 1, 1, 1])
    assert flags[0] and flags[3] and not flags[5]
    assert not study.rerun(range(4), bits)[1][0]
    assert study.rerun([v + 671 for v in t], bits)[1][5]
    assert independent.direct(t, bits, choices, 8)[0] == pytest.approx(1.4217031)


def test_alternation_without_excess_and_excess_without_alternation():
    x = study.examples()
    assert x["once"]["flags"][0]
    assert not any(x["apart"]["flags"][:2])
    assert all(x["consecutive"]["flags"][:2])
    assert x["consecutive"]["wrong"] == x["apart"]["wrong"] == 42
    assert max(x["alwaysH"]["wrong"], x["alwaysC"]["wrong"]) == 1
    assert 1 / (1 - 0.9**14) < 1.386
    assert not any(study.rerun(range(42), [1, 0] * 21, 1)[3])


def test_permutations_preserve_both_winner_counts():
    for n in range(1, 14):
        sets = [study.permutations(n, k) for k in range(n + 1)]
        assert sum(map(len, sets)) == 2**n
        assert all(sum(x) == k for k, group in enumerate(sets) for x in group)
    with pytest.raises(RuntimeError, match="length"):
        study.permutations(14, 1)


def test_all_orders_recover_the_original_masks():
    root = study.ROOT / "research/evidence"
    j = json.loads((root / "order-effect.json").read_bytes())
    ref = json.loads((root / "weight-action.json").read_bytes())
    panels = []
    for name, case in j["panels"].items():
        for arm, d in case.items():
            panels.append(d)
            row = ref["panels"][name][arm]
            assert d["moves"]["original"] == row["methods"]["clock"]["moves"]
            assert d["moves"]["dense"] == row["methods"]["event"]["moves"]
            assert d["observed"][:2] == row["diagnostic"]["reported"]["above"][4:]
            assert sum(d["lengths"]) == row["paths"]
            assert sum(k * v for k, v in enumerate(d["lengths"])) == row["events"]
            assert sum(d["first"]) == d["observed"][0]
            assert d["observed"][5:7] == [0, 0]
    assert sum(a["orders"] for a in panels) == 162786
    assert sum(a["first"][1] for a in panels) == 5
    assert sum(a["observed"][0] for a in panels) == 343
    assert sum(Fraction(*a["expected"][1][0]) for a in panels) == Fraction(15, 2)
