"""Which native consumers can read the common component of a binary vote?"""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_vote_offset as other
import vote_offset_eval as build
import vote_offset_scores as study


def centered(a, b):
    return ((a - b) / 2, (b - a) / 2)


@pytest.mark.parametrize("weight", [1, 4, 7, 8, 20])
def test_negative_and_positive_encoding_of_the_same_label(weight):
    w = Fraction(weight, 10)
    lost = (-w, 0)
    won = (0, w)
    assert centered(*lost) == centered(*won)
    assert lost[1] - lost[0] == won[1] - won[0]
    if w > Fraction(1, 5):
        assert max(lost) <= Fraction(1, 5) < max(won)
        assert lost[1] <= Fraction(1, 5) < won[1]


@pytest.mark.parametrize("i", range(-4, 5))
def test_evidence_translation_and_action_gap(i):
    for x, y, offset in product([Fraction(j, 10) for j in (-10, -2, 0, 2, 10)], repeat=3):
        a, b = centered(x + offset, y + offset)
        assert a + b == 0
        assert (a, b) == centered(x, y)
        assert b - a + Fraction(i, 10) == y - x + Fraction(i, 10)


@pytest.mark.parametrize("variant", build.ARMS)
def test_only_the_four_consumers_can_change(variant):
    fam, sites = variant.split("-")
    derived, control = build.ablate(variant)
    native, base = build.sources(fam)
    assert base == control
    assert other.regenerate(variant) == (derived, control)
    assert ("let half =" in derived) == ("A" in sites)
    assert ("0.5 * (self.last_votes[a]" in derived) == ("C" in sites)
    assert ("0.5 * (votes[a]" in derived) == ("W" in sites)
    assert ("(value[0] - value[1]).abs()" in derived) == ("U" in sites)
    assert (
        derived[derived.index("        out.margin =") :] == native[native.index("        out.margin =") :]
    )
    if sites == "base":
        assert derived == native


@pytest.mark.parametrize("family", build.BASE)
def test_account_for_interactions_once_each(family):
    table = {}
    for mask in build.MASKS:
        score = 100 + 5 * int("C" in mask) - int("A" in mask) + 8 * int("C" in mask and "W" in mask)
        table[family + "-" + mask] = [score]
    expected = dict(C=216, A=-24, W=96, U=0)
    assert study.contributions(table, family) == expected == other.allocate(table, family)


def test_compare_first_divergence_even_on_last_settlement():
    initial = {"context": "000", "action": "011", "final": 0}
    last = dict(initial, final=1)
    assert study.contrast(initial, last, "A") == [3, -1]
    assert study.contrast(initial, dict(last, action="010"), "C") == [3, 2]
    with pytest.raises(RuntimeError, match="causality"):
        study.contrast(initial, dict(last, action="010"), "A")


def test_frozen_domains_and_paired_interventions():
    assert len(build.ARMS) == 64 and set(build.ARMS) == set(other.SIZES)
    assert len(set(study.edges())) == 128
    assert len(list(build.tasks())) == 15
    assert build.DRAWS["check1"] == 25122731 and build.DRAWS["check2"] == 25122732
    with pytest.raises(RuntimeError):
        build.ablate("dual64-unknown")


def test_offline_screen_from_published_counts():
    evidence = build.ROOT / "research/evidence"
    saved = json.loads((evidence / "vote-offset.json").read_bytes())
    old = json.loads((evidence / "switch-cause.json").read_bytes())
    assert len(saved["cells"]) == 15 and len(saved["checks"]) == 64
    assert saved["trace"]["extra_restarts"] == 133
    for task, row in saved["cells"].items():
        if task in old["cells"]:
            for fam, size in (("native", "24"), ("original64", "64")):
                assert row["totals"][fam + "-base"] == old["cells"][task]["totals"][size + "-base"]
        assert len(row["moves"]) == 128 and all(len(m) == 20 for m in row["moves"].values())
        for k in build.BASE:
            assert row["units24"][k] == other.allocate(row["totals"], k)
    assert study.qualifies(saved["cells"], saved["times"]) == saved["checks"]
    assert saved["passed"] == sorted(
        k
        for k, (a, b, c, y, r) in saved["checks"].items()
        if a + b + c == 14 and 100 * y >= 98 * 12400 and r == 80
    )
