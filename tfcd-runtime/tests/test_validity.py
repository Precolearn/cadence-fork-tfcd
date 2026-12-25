"""No external data needed. Exercise the pre-action boundary and negative controls."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tfcd.qualification import QualifiedGate
from tfcd.validity import ReportMonitor, ValidityGate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_validity
import validity_eval as study
import validity_inputs as verify_inputs
import validity_scores as scores


def step(gate, tick, candidate=1, local=0, reported=1):
    d = gate.choose(tick, candidate=candidate, local=local)
    gate.settle(d, success=None if reported is None else d.action == reported)
    return d


def test_only_disagreements_build_advantage_and_age_out():
    gate = ValidityGate()
    a, b, c = [step(gate, t) for t in range(3)]
    assert [a.margin, b.margin, c.margin] == [0, 1, 2]
    assert [a.action, b.action, c.action] == [0, 0, 1]
    assert c.reason == "advantage"
    for t in range(3, 11):
        step(gate, t, local=1)
    d = step(gate, 11)
    assert d.margin == 0 and not d.use_candidate and not d.needs_review


def test_common_failure_requires_review_and_does_not_imply_advantage():
    gate = ValidityGate()
    for t in range(4):
        d = step(gate, t, local=1, reported=0)
        assert not d.needs_review
    first = step(gate, 4, local=1)
    assert first.margin == 0 and first.reason == "both_suspect" and first.needs_review
    for t in range(5, 8):
        assert step(gate, t, local=1).needs_review
    restored = step(gate, 8, local=1)
    assert not restored.candidate_suspect and not restored.local_suspect
    assert restored.margin == 0 and not restored.use_candidate


def test_veto_survives_a_single_success_and_stale_wins():
    gate = ValidityGate()
    for t in range(4):
        step(gate, t)
    for t in range(4, 8):
        step(gate, t, local=1, reported=0)
    d = step(gate, 8)
    assert d.candidate_suspect and d.margin == 4 and not d.use_candidate
    assert step(gate, 9).candidate_suspect
    step(gate, 10)
    step(gate, 11)
    assert step(gate, 12).use_candidate


def test_local_alarm_still_requires_a_relative_win():
    gate = ValidityGate()
    for t in range(4):
        step(gate, t, local=1, reported=0)
    for t in range(4, 7):
        step(gate, t, local=1)
    step(gate, 7)
    d = step(gate, 8)
    assert d.local_suspect and not d.candidate_suspect
    assert d.margin == 1 and d.use_candidate and not d.needs_review


def test_mandatory_fallback_and_unobserved_feedback_do_not_train_the_candidate():
    gate = ValidityGate()
    for t in range(4):
        step(gate, t)
    d = step(gate, 4, candidate=None)
    assert d.action == 0 and d.reason == "unavailable" and d.needs_review
    missing = step(gate, 5, reported=None)
    after = step(gate, 6)
    assert missing.margin == 0 and after.margin == 0
    assert missing.candidate_risk == after.candidate_risk == 0
    assert missing.local_risk == after.local_risk == 4
    assert after.needs_review
    for t in range(7, 10):
        step(gate, t)
    assert step(gate, 10, reported=None).use_candidate
    assert not step(gate, 11).use_candidate


def test_decisions_are_single_use_and_stream_bound():
    a, b = ValidityGate(), ValidityGate()
    d = a.choose(0, candidate=1, local=0)
    other = b.choose(0, candidate=1, local=0)
    with pytest.raises(RuntimeError):
        a.choose(1, candidate=0, local=0)
    for fake in (other, replace(d)):
        with pytest.raises(ValueError):
            a.settle(fake, success=True)
    with pytest.raises(ValueError):
        a.settle(d, success=1)
    a.settle(d, success=False)
    with pytest.raises(ValueError):
        a.settle(d, success=False)
    assert step(a, 1).margin == 1


@pytest.mark.parametrize(
    "tick,candidate,local", [(1, 1, 0), (False, 0, 1), (0, True, 0), (0, 2, 1), (0, None, -1)]
)
def test_invalid_inputs_leave_the_tick_available(tick, candidate, local):
    gate = ValidityGate()
    with pytest.raises(ValueError):
        gate.choose(tick, candidate=candidate, local=local)
    assert step(gate, 0).margin == 0


def test_audit_only_counts_actual_checks():
    monitor = ReportMonitor()
    for t, check in enumerate([False, None, True, False, True, None, True]):
        with pytest.raises(ValueError):
            monitor.observe(t + 1, success=True, check=True)
        monitor.observe(t, success=True, check=check)
        assert monitor.suspect == (t != 6)


def test_future_reports_never_change_sealed_decisions(packed, signals):
    y = np.arange(60) % 2
    changed = y.copy()
    changed[21:] ^= 1
    a, b = (study.play(packed, signals[:60], z, np.zeros(5)) for z in (y, changed))
    for name in ("local", "forced", "knn48"):
        assert a[name][:22] == b[name][:22]
    for name, history in a["histories"].items():
        for key, values in history.items():
            assert values[:22] == b["histories"][name][key][:22]
        for i, forced in enumerate(a["forced"]):
            if forced:
                assert not history["use"][i] and history["gate"][i] == a["local"][i]


def test_masking_preserves_all_unaudited_decisions(packed, signals):
    x = signals[:144]

    def rng(i):
        return np.random.default_rng([57, i])

    rows = {
        k: (truth, reported, cuts)
        for k, truth, reported, cuts in study.schedule(x, np.arange(144) % 2, 24, rng)
    }
    truth, seen, cuts = rows["masked"]
    assert not np.array_equal(truth, seen)
    fixed, masked = (study.play(packed, x, rows[k][1], np.ones(5)) for k in ("fixed", "masked"))
    assert fixed == masked
    checks = study.audits(masked["histories"]["shared"]["gate"], seen, truth, rng)
    flags = np.asarray(checks["perfect"]["alarm"])
    assert 1 <= int(scores.delay(flags, *cuts, True)) <= 8
    assert 9 <= int(scores.delay(flags, cuts[1], len(x), False)) <= 16


def test_delay_censors_existing_and_missing_transitions():
    flags = np.asarray([0, 1, 1, 0, 0, 0, 1])
    assert scores.delay(flags, 1, 4, True) == "already"
    assert scores.delay(flags, 3, 6, True) == "missed"
    assert scores.delay(flags, 3, 7, True) == "3"
    assert scores.within({"1": 2, "8": 1, "9": 1, "already": 1, "missed": 1}) == 0.5


def qstep(gate, t, candidate=1, local=0, reported=1):
    d = gate.choose(t, candidate=candidate, local=local)
    gate.settle(d, success=None if reported is None else d.action == reported)
    return d


def test_qualified_choice_needs_prior_evidence_before_trusting_or_expiring():
    gate = QualifiedGate()
    phases = [qstep(gate, i) for i in range(10)]
    assert all(d.candidate_status == "unproven" and not d.use_candidate for d in phases[:9])
    assert phases[4].comparison.action == 1 and phases[4].action == 0
    assert phases[9].candidate_status == "supported" and phases[9].use_candidate
    assert phases[9].local_status == "unproven" and not phases[9].needs_review
    assert gate.established == (True, False)
    for i in range(10, 14):
        assert qstep(gate, i, reported=0).candidate_status == "supported"
    d = qstep(gate, 14)
    assert d.candidate_status == "expired" and not d.use_candidate and d.needs_review
    for i in range(15, 18):
        assert qstep(gate, i).candidate_status == "expired"
    assert qstep(gate, 18).candidate_status == "supported"


def test_no_false_expiry_on_unsupported_source_and_late_admission():
    gate = QualifiedGate()
    for i in range(60):
        d = qstep(gate, i, reported=0)
        assert d.candidate_status == "unproven" and not d.use_candidate
    assert d.local_status == "supported"
    for i in range(60, 100):
        d = qstep(gate, i)
    assert d.local_status == "expired" and d.candidate_status == "supported"
    assert d.action == 1 and not d.needs_review


def test_qualification_does_not_count_misses_duplicates_or_forced_votes():
    gate = QualifiedGate()
    for i in range(12):
        qstep(gate, i, candidate=None, local=1)
    assert gate.established == (False, True)
    for i in range(12, 26):
        qstep(gate, i, reported=None)
    d = gate.choose(26, candidate=1, local=0)
    with pytest.raises(ValueError):
        gate.settle(replace(d), success=True)
    with pytest.raises(ValueError):
        gate.settle(d, success=1)
    gate.settle(d, success=True)
    with pytest.raises(ValueError):
        gate.settle(d, success=False)
    assert gate.established == (False, True)


def test_short_change_may_end_before_a_warning():
    gate = QualifiedGate()
    for i in range(16):
        qstep(gate, i, local=1)
    states = [qstep(gate, i, local=1, reported=0) for i in range(16, 20)]
    assert all(v.candidate_status == "supported" for v in states)
    assert qstep(gate, 20, local=1).candidate_status == "expired"


@pytest.mark.parametrize("qualified", [False, True])
def test_two_replays_reject_false_votes_and_tampered_history(packed, signals, qualified):
    x = signals[:144]
    labels = np.arange(144) % 2
    weights = np.zeros(5)
    ids = np.arange(len(x))
    rng = np.random.default_rng(24)
    pick = np.hstack([rng.choice(ids[labels == b], 72, replace=False) for b in (0, 1)])
    rng.shuffle(pick)
    y = labels[pick]
    ledger = study.play(packed, x[pick], y, weights, qualified=qualified)
    row = dict(
        data="motion",
        person=13,
        warm=24,
        world="fixed",
        changes=[],
        pick=pick.tolist(),
        truth=y.tolist(),
        reported=y.tolist(),
        **ledger,
    )
    ref = verify_inputs.prepare(
        row, np.random.default_rng(24), {13: (x, labels, np.zeros(144, dtype=int))}
    )
    verify_inputs.verify_votes(row, ref)
    for name in ("shared", "native"):
        recomputed, sealed = {}, {}
        check_validity.verify_row(row, name, recomputed, qualified=qualified)
        scores.accumulate(sealed, row, row["histories"][name])
        assert recomputed == sealed
    row["local"][19] ^= 1
    with pytest.raises(ValueError, match="local"):
        verify_inputs.verify_votes(row, ref)
    row["local"][19] ^= 1
    row["histories"]["shared"]["gate"][19] ^= 1
    with pytest.raises(ValueError, match="policy mismatch"):
        check_validity.verify_row(row, "shared", {}, qualified=qualified)


def test_qualified_state_and_current_choice_do_not_see_future_scores(packed, signals):
    a = np.ones(72, dtype=int)
    b = a.copy()
    b[24:] = 0
    for name in ("native", "shared"):
        old, new = (
            study.play(packed, signals[:72], y, np.ones(5), qualified=True)["histories"][name]
            for y in (a, b)
        )
        for k in old:
            # Only the post-settlement accounting field may incorporate report 24.
            n = 24 if k == "admitted" else 25
            assert old[k][:n] == new[k][:n]
