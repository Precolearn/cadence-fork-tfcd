"""A worst first mistake costs one, even if all later scores reverse."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_first_risk as other
import first_risk_scores as study


def play(offer, y, rule):
    return study.act([0] * len(y), offer, y.__getitem__, rule)


@pytest.mark.parametrize("rule", study.RULES)
@pytest.mark.parametrize("n", range(1, 8))
def test_exact_debit_with_all_short_alternatives(rule, n):
    for choices in range(1 << n):
        xs = list(other.word(n, choices))
        for bits in range(1 << n):
            y = other.word(n, bits)
            ans = play(xs, y, rule)
            chosen = other.trace(n, choices, bits, rule)
            assert bytes(ans) == other.word(n, chosen)
            assert study.stats(y, [0] * n, ans) == other.summarize(n, chosen, bits)
            if rule == "first" and choices:
                paid = study.build(y, [0] * n, xs, "late", 1)[0]
                j = xs.index(1)
                paid[j] = xs[j]
                assert paid == ans


@pytest.mark.parametrize("rule", study.RULES)
@pytest.mark.parametrize("first", [0, 2, 11])
def test_no_reward_until_five_steps_later(rule, first):
    offer = [0] * first + [1] * 18
    y = [1] * len(offer)
    original = play(offer, y, rule)
    for j in range(len(y)):
        change = y.copy()
        change[j] ^= 1
        assert play(offer, change, rule)[: j + 5] == original[: j + 5]
    assert original[first : first + 5] == [1, 0, 0, 0, 0]
    if rule == "first":
        assert original[first + 5 : first + 7] == [1, 0]
    if rule == "line":
        assert original[first + 5 : first + 7] == [1, 1]
    if rule == "once":
        assert sum(original) == 1


@pytest.mark.parametrize("rule", study.RULES)
def test_first_loss_prevents_any_further_action(rule):
    assert play([1] * 80, [0] + [1] * 79, rule) == [1] + [0] * 79


def test_actual_orders_and_bounds():
    report = json.loads((study.ROOT / "research/evidence/first-risk.json").read_bytes())
    assert report["protocol"] == study.PLAN and report["primary"] == "rolling-first"
    assert report["fields"] == study.COLUMNS and report["refs"] == study.BASE
    for name in study.FAMILIES:
        for cell in report["cells"].values():
            assert set(cell[name]) == set(study.TAGS)
            for v in cell[name].values():
                base = v["ref"]
                assert base[9] >= base[10]
                for row in v["policies"].values():
                    score, tried, won, later, lost, prefix, behind, worst, ahead, equal = row
                    assert worst >= -1 and prefix == behind
                    assert (
                        score == base[1] + 2 * won - tried + later - lost
                        and behind + ahead + equal == 180
                    )
                first = v["policies"]["rolling-first"]
                assert first[0] == base[8] - base[5] + base[6] and first[5] == base[5] - base[6]
    ordered = [v["native"]["full/file"] for v in report["cells"].values()]
    random = [v["native"]["full/draw"] for v in report["cells"].values()]
    assert sum(v["policies"]["rolling-first"][0] >= v["ref"][3] for v in ordered) == 4
    assert sum(v["policies"]["rolling-first"][0] for v in random) == 100522
    assert min(v["ref"][7] - v["ref"][1] - v["ref"][9] for v in random) == 56


@pytest.mark.parametrize("a,b", list(product((0, 1), repeat=2)))
def test_fixed_questions_can_change_result(a, b):
    assert play([1] * 6, [a, 1, 1, 1, 1, b], "first") == [1, 0, 0, 0, 0, a]
    assert play([1] * 6, [b, 1, 1, 1, 1, a], "first") == [1, 0, 0, 0, 0, b]
