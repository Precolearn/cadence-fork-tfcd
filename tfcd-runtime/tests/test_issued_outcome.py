"""Check exactly what can be learned about a hypothetical action and when it arrived."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_issued_outcome as check
import issued_outcome_eval as raw
import issued_outcome_scores as score


@pytest.mark.parametrize("rule", raw.RULES)
@pytest.mark.parametrize("a,b,success", list(product((0, 1), repeat=3)))
def test_correction_is_unique_over_all_compatible_pairs(rule, a, b, success):
    true = check.possible(rule, a, success, b)
    if a == b or rule == "copied":
        assert true == success
    elif rule == "unique" or (rule == "atmost" and success) or (rule == "atleast" and not success):
        assert true == 1 - success
    else:
        assert true == -1


def synthetic(mode, phase, misstep, reverse):
    times = np.arange(680)
    y = np.zeros(len(times), bool)
    y[misstep] = True
    fixed = (times < 64) | (times % 4 == phase)
    nominal = fixed.copy()
    if fixed[misstep]:
        nominal[misstep + 5 : misstep + 7] = True
    positions = np.r_[-1, np.flatnonzero(nominal)]
    paths = np.zeros((len(positions), 7, 680), bool)
    for index, pos in enumerate(positions):
        sent, asked, held, use, again, actual, training = paths[index]
        asked[:] = fixed if pos == misstep else nominal
        good = asked & (times != pos) & (times < 676)
        actual[:] = good & ~y
        again[:] = good & reverse
        use[:] = good & ~again
        if mode in ("atmost", "unique", "copied"):
            use |= again & actual
        if mode in ("atleast", "unique", "copied"):
            use |= again & ~actual
        training[:] = use & (actual if mode == "copied" else (actual ^ again))
        assert not sent.any() and not held.any()
    return paths, positions, y


@pytest.mark.parametrize("rule", raw.RULES)
@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("miss", [60, 64, 672, 679])
def test_fault_at_every_requested_time(rule, phase, miss):
    paths, positions, y = synthetic(rule, phase, miss, True)
    ledger = score.split_bits(paths, positions, phase, 0, y, rule)
    checked = check.check_ledger(paths, y, phase, 0, rule)
    for a, b in zip((positions, *ledger), checked, strict=True):
        assert np.array_equal(a, b)
    received, usable, other = ledger
    assert np.array_equal(usable, other) and not received[:, 676:].any()
    if miss == 60:
        # A real failure triggers more checks even if match-only discarded the item.
        assert paths[0, 1, 65:67].all()
        assert np.array_equal(paths[61, 1], raw.mask("delayed", phase, 0))
    result = score.summarize([(0, positions, paths, y, 680, ledger)], np.zeros((1, 680), bool))
    info = check.init()
    digest = hashlib.sha256()
    check.count(info, digest, 0, paths, checked, y, np.zeros(680, bool), 680)
    assert result == dict(**info, record=digest.hexdigest(), passed=False)
    count = result["totals"]
    if rule == "matched":
        assert count["clean_kept"] == 0
    if rule == "copied":
        assert count["clean_invalid"] == count["clean_kept"]


@pytest.mark.parametrize("field,tick", [(1, 5), (3, 4), (4, 676), (5, 9), (6, 64)])
def test_reject_a_tampered_receipt_or_inference(field, tick):
    records, positions, y = synthetic("unique", 0, 60, False)
    records[0, field, tick] ^= True
    with pytest.raises(RuntimeError):
        score.split_bits(records, positions, 0, 0, y, "unique")
    with pytest.raises(ValueError):
        check.check_ledger(records, y, 0, 0, "unique")


def test_held_out_readout_is_never_scored_as_the_replay_choice():
    records, positions, y = synthetic("unique", 0, 60, False)
    records[5, 2, 317] = 1
    masks = score.split_bits(records, positions, 0, 0, y, "unique")
    info = score.summarize([(0, positions, records, y, 680, masks)], np.zeros((1, 680), bool))
    assert info["examples"]["drop"] == [200, 4, 680, 679]
    assert info["totals"]["fault_lost"] == 1 and info["worst"] == 1


def test_same_tick_changed_before_the_missing_answer_is_rejected():
    paths, positions, y = synthetic("matched", 0, 60, False)
    # A conflict at j=0 cannot change what was sent at j+4.
    paths[1, 0, 4] = True
    paths[1, 4, 4] = True
    paths[1, 5, 4] = False
    paths[1, 6, 4] = False
    with pytest.raises(RuntimeError):
        score.split_bits(paths, positions, 0, 0, y, "matched")
    with pytest.raises(ValueError):
        check.check_ledger(paths, y, 0, 0, "matched")


def test_nominal_and_fault_positions_are_pinned_to_the_actual_schedule():
    rows, _, _ = synthetic("unique", 0, 60, False)
    b = np.packbits(rows, bitorder="little").tobytes()
    tape = b * len(raw.RULES)
    assert [n for _, n, _ in raw.parts(tape)] == [len(rows) - 1] * len(raw.RULES)
    assert np.array_equal(check.table(b), rows)
    for blob in (tape[:-1], tape + b"1"):
        with pytest.raises(RuntimeError):
            list(raw.parts(blob))


@pytest.mark.parametrize(
    "errs,first,failed",
    [
        (list(range(1, 24)), 42, False),
        (list(range(1, 25)), 43, False),
        ([*range(1, 24), 43, 62], 42, True),
        ([*range(1, 24), 44, 63], 42, False),
        ([21, 22], 20, True),
        (list(range(1, 141)), 0, False),
    ],
)
@pytest.mark.parametrize("segment", range(4))
def test_first_recovery_and_continuous_hold_use_the_actions_actually_sent(errs, first, failed, segment):
    # A perfect replay stream and perfect retained actions cannot repair a missed live deadline.
    start = score.SWITCHES[segment]
    stop = check.BREAKS[segment + 1]
    err = np.array(errs) - 1
    if not first:
        err = np.arange(stop - start)
    traces = np.zeros((2, 7, 680), bool)
    traces[1, 0, start + err] = True
    truth = np.zeros(680, bool)
    hits = traces[:, 0] == truth
    times = score.recoveries(hits)
    assert times[1, segment] == first and np.array_equal(check.first_hit(hits), times)
    assert score.slips(hits, times).tolist() == [0, int(failed)]
    positions = np.array([-1, 0])
    ledger = (traces[:, 1], traces[:, 1], traces[:, 1])
    row = score.summarize([(0, positions, traces, truth, 680, ledger)], truth[None, :])
    detail = check.init()
    wire = hashlib.sha256()
    check.count(detail, wire, 0, traces, (positions, *ledger), truth, truth, 680)
    assert row == dict(**detail, record=wire.hexdigest(), passed=False)
    assert row["robust"] == 4 - int(first == 0 or first > 42)
    assert row["sustained"] == row["robust"] - int(failed)
    assert row["totals"]["fault_answered"] == 680 - len(err)


@pytest.mark.parametrize("phase", range(4))
def test_unreceived_ballots_are_charged_but_cannot_affect_training(phase):
    traces, positions, y = synthetic("matched", phase, 60, False)
    ledger = score.split_bits(traces, positions, phase, 0, y, "matched")
    row = score.summarize([(0, positions, traces, y, 680, ledger)], np.zeros((1, 680), bool))
    counts = row["totals"]
    assert counts["clean_asked"] - counts["clean_arrived"] == 1
    assert row["peak"] == 2 * int(traces[:, 1].sum(1).max())
    assert positions[-1] == 676 + phase
    assert np.array_equal(traces[-1], traces[0])


def test_skip_still_triggers_queries_and_an_inconsistent_replay_must_not_train():
    traces, positions, y = synthetic("matched", 0, 60, True)
    assert traces[0, 1, 65:67].all() and not traces[0, 3, 60] and traces[0, 4, 60]
    for field, t in [(1, 65), (3, 60), (6, 60), (5, 60), (4, 60)]:
        damaged = traces.copy()
        damaged[0, field, t] ^= True
        with pytest.raises(RuntimeError):
            score.split_bits(damaged, positions, 0, 0, y, "matched")
        with pytest.raises(ValueError):
            check.check_ledger(damaged, y, 0, 0, "matched")


def test_observation_totals_and_full_reproduction():
    report = json.loads((raw.ROOT / "research/evidence/issued-outcome.json").read_bytes())
    assert report["protocol"] == raw.PLAN and report["inputs"]["parent"] == raw.PARENT
    assert len(report["panels"]) == 8 and len(report["inputs"]["counts"]) == 160
    for panel in report["panels"].values():
        assert set(panel) == set(raw.RULES)
        for name, record in panel.items():
            z = record["totals"]
            assert z["clean_paths"] == 20 and z["fault_paths"] == z["clean_asked"]
            for side in ("clean_", "fault_"):
                assert z[side + "different"] == z[side + "on_success"] + z[side + "on_failure"]
                assert (
                    z[side + "settled"] - z[side + "different"] + z[side + "inferred"] == z[side + "kept"]
                )
                assert z[side + "invalid"] == (z[side + "different"] if name == "copied" else 0)
                if name == "matched":
                    assert z[side + "inferred"] == 0
            assert record["sustained"] <= record["robust"] <= 80
            assert record["passed"] == (record["sustained"] == 80 and record["worst"] == 0)
