"""Test the counterfactual edits, the first affected step and the six-order allocation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_switch_cause as audit
import switch_cause_eval as capture
import switch_cause_scores as study


@pytest.mark.parametrize("name", capture.ARMS)
def test_only_the_move_is_conditioned(name):
    src = capture.ablate(name)
    width, rule = name.split("-")
    assert src == audit.reconstruct(width, rule)
    old = capture.sources(capture.BASE[width])
    assert src[1] == old[1]
    assert old[0].split("if best <= 0.2 &&")[0] in src[0]
    assert src[0].split("let mut obs = [0.; 4];")[-1] == old[0].split("let mut obs = [0.; 4];")[-1]
    assert (src == old) == (rule == "base")


@pytest.mark.parametrize("size", ["24", "64"])
@pytest.mark.parametrize("position", range(8))
def test_weights_for_every_single_perturbation(size, position):
    counts = {size + "-" + k: int(i == position) for i, k in enumerate(capture.MASKS)}
    out = study.allocation(counts, size)
    assert out == audit.factorial({k: [v] for k, v in counts.items()}, size)
    assert sum(v[2] for v in out.values()) == 6 * ((position == 7) - (position == 0))
    pairs = list(study.edges(size))
    assert len(set(pairs)) == 15
    assert all(sum(e[-1] == key for e in pairs) == 4 for key in "RDF")


def trace(ctx, y="0011"):
    return dict(context=ctx, action=y, safe="1100", local="0000")


@pytest.mark.parametrize(
    ("guard", "truth"),
    [("R", "1011"), ("D", "1111"), ("F", "0000"), ("gap", "0101"), ("scale", "0101"), ("still", "0001")],
)
def test_testimony_belongs_to_previous_action(guard, truth):
    a, b = trace("0100"), trace("0111", "0000")
    assert study.difference(a, b, truth, 2, guard) == audit.edge(a, b, truth, guard, 2) == 2
    assert study.difference(b, b, truth, 2, guard) == audit.edge(b, b, truth, guard, 2) == -1


@pytest.mark.parametrize(
    ("other", "veto"),
    [
        (trace("0111"), "F"),
        (trace("0111"), "D"),
        (trace("0111", "1110"), "R"),
        (trace("0120"), "R"),
        (trace("0100", "0001"), "R"),
    ],
)
def test_false_cause_or_early_action_is_rejected(other, veto):
    with pytest.raises(RuntimeError):
        study.difference(trace("0100"), other, "0000", 3, veto)
    with pytest.raises(ValueError):
        audit.edge(trace("0100"), other, "0000", veto, 3)


def test_exclude_warmup_only_from_scores_and_count_all_real_moves():
    path = dict(action="0" * 680, context="0" + "1" * 59 + "0" * 620, hold="0" * 680, final=2)
    truth = "1" + "0" * 159 + "1" * 20 + "0" * 500
    assert study.count(path, truth, "1" * 680, True) == [600, 60, 540, 0, 1, 1]
    assert study.count(path, truth, "0" * 680, False) == [600, 0, 600, 680, 1, 1]


@pytest.mark.parametrize("missing", ["final_path", "new_block", "second_margin"])
def test_a_missing_series_cannot_masquerade_as_a_pass(missing):
    keys = [a + "/" + b for a, b in capture.tasks()]
    times = {a: [42] * 80 for a in study.ARMS}
    cells = {k: {"totals": {a: [12152] for a in study.NAMES}} for k in keys}
    assert study.outcomes(cells, times)["24-RDF"] == [8, 2, 12152, 80]
    if missing == "new_block":
        cells.pop("fresh2/fixed")
    elif missing == "second_margin":
        cells.pop("margin/reversing")
    else:
        times["24-RDF"].pop()
    with pytest.raises(RuntimeError):
        study.outcomes(cells, times)
