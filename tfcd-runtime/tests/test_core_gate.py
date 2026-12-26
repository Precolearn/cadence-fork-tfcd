"""D never changes a foreground answer, even across bad or delayed messages."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from core_gate import Receipt, Record, Sample, Step, Ticket, Witness, admission


def message(j, correct, label):
    main = Ticket(19, j, 0, 2 * j + 1)
    witness = Witness(Ticket(19, j, 0, 2 * j + 2), label) if label is not None else None
    return Receipt(main, correct, witness)


def issue(r, t, notes=(), *, paid=False, rotate=False, action=1):
    before = r.head
    out = r.issue(Step(Sample(t, action, 1 - action, paid, rotate), notes))
    assert out == action
    assert r.head.actual_advantage == 0
    assert r.head.remaining == before.remaining - (paid and before.remaining >= 2) * 2
    return r.head


def enter(*, two=False):
    book = Record(4 if two else 2, owner=19)
    for t in range(5):
        issue(book, t, paid=t == 0 or (two and t == 1))
    return book


def test_independent_candidate_cannot_spend_its_win():
    r = enter()
    state = issue(r, 5, (message(0, False, 0),))
    assert (state.stable_correct, state.shadow_correct) == (0, 1)
    assert state.candidate.origin == 0 and state.candidate.label == 0
    after = issue(r, 6, paid=True)
    assert after.denied == 1 and not after.pending and after.candidate == state.candidate
    assert issue(r, 7).candidate
    assert issue(r, 8).candidate is None
    assert r.resume(r.head).remaining == 0


def test_switch_does_not_refund_or_blend_evidence():
    r = enter(two=True)
    good = issue(r, 5, (message(0, True, 1),))
    assert good.candidate
    after = issue(r, 6, (message(1, True, 1),), rotate=True)
    assert (after.accepted, after.rejected, after.remaining, after.generation) == (1, 1, 0, 1)
    assert after.candidate is None and after.stable_correct == after.shadow_correct == 0


@pytest.mark.parametrize("time", [1, 3, 4, 5, 6, 7, 8, 9])
def test_age_bound(time):
    r = Record(2, owner=19)
    for t in range(time):
        issue(r, t, paid=t == 0)
    note = (message(0, True, 1),)
    past = r.head
    if time < 5 or time > 8:
        s = issue(r, time, note)
        assert s.invalid_batches == 1 and s.pending == past.pending and s.accepted == 0
    else:
        after = issue(r, time, note)
        assert after.accepted == int(time < 8)
        assert after.rejected == int(time == 8)
    assert r.head.remaining == 0


@pytest.mark.parametrize("wrong,witness", [(False, 1), (True, 0), (True, None), (False, None)])
def test_dispute_or_unverified(wrong, witness):
    r = enter()
    s = issue(r, 5, (message(0, wrong, witness),))
    assert s.candidate is None and s.rejected == 1 and s.accepted == 0


def test_two_correlated_lies_are_a_counterexample():
    # Stable chose 1 and true label was 1. Both sources lie together.
    r = enter()
    s = issue(r, 5, (message(0, False, 0),))
    assert s.candidate.label == 0 and s.stable_correct == 0
    assert s.actual_advantage == 0


def test_late_old_receipt_does_not_replace_newer_evidence():
    r = enter(two=True)
    a = issue(r, 5)
    assert len(a.pending) == 2 and r.resume(a) == a
    b = issue(r, 6, (message(1, False, 0),))
    assert b.candidate.origin == 1
    c = issue(r, 7, (message(0, True, 1),))
    assert c.accepted == 2 and c.candidate == b.candidate
    assert issue(r, 8).candidate
    assert issue(r, 9).candidate is None


def test_duplicate_batch_rejection_is_atomic():
    r = enter()
    before = r.head
    note = message(0, True, 1)
    held = issue(r, 5, (note, note))
    assert held.invalid_batches == 1 and held.pending == before.pending
    accepted = issue(r, 6, (note,))
    again = issue(r, 7, (note,))
    assert r.resume(again).accepted == accepted.accepted == 1
    assert again.invalid_batches == 2


def test_replay_and_rollback_fail_closed():
    r = enter(two=True)
    old = r.head
    now = issue(r, 5, (message(0, True, 1),))
    for fake in (
        old,
        None,
        replace(now, pending=()),
        replace(now, remaining=2),
        replace(now, shadow_correct=64),
        replace(now, generation=4),
    ):
        with pytest.raises(ValueError):
            r.resume(fake)
    assert issue(r, 6, (message(1, True, 1),)).stable_correct == 2


def test_receipt_order_within_one_sealed_batch():
    a = message(0, True, 1)
    b = message(1, False, 0)

    def run(notes):
        r = enter(two=True)
        issue(r, 5)
        return issue(r, 6, notes)

    assert run((a, b)) == run((b, a))


def test_dropped_external_record_invalidates_checkpoint():
    r = enter()
    r._entries.pop()
    with pytest.raises(ValueError, match="missing ledger"):
        r.resume(r.head)


def test_pending_work_and_charges_are_bounded():
    r = Record(496, owner=19)
    for t in range(248):
        s = issue(r, t, paid=True)
        assert len(s.pending) == min(t + 1, 8)
    assert r.resume(r.head).remaining == 0
    assert r.head.rejected == 240
    assert issue(r, 248, paid=True).denied == 1


@pytest.mark.parametrize("budget", [-1, None, 497, 0.0, True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        Record(budget, owner=19)


@pytest.mark.parametrize(
    "note",
    [
        message(-1, True, 1),
        message(0, 1, 1),
        message(0, True, 2),
        message(0, False, True),
        message(0.0, True, 0),
        message(True, True, 0),
    ],
)
def test_bad_receipt_cannot_modify_book(note):
    r = enter()
    before = r.head
    s = issue(r, 5, (note,))
    assert r.resume(s).pending == before.pending
    assert s.invalid_batches == 1 and not s.accepted


@pytest.mark.parametrize("e", [Sample(1, 1, 0), Sample(0, True, 1), Sample(0, 0, 2), Sample(0, 0, 1, 1)])
def test_no_ambiguous_frame(e):
    with pytest.raises(ValueError):
        Record(2, owner=19).issue(Step(e))


@pytest.mark.parametrize("source", ["primary", "witness", "channel", "owner", "generation", "serial"])
@pytest.mark.parametrize("action", [0, 1])
@pytest.mark.parametrize("truth", [0, 1])
def test_wrong_origin_cannot_steal_a_live_ticket(source, action, truth):
    r = Record(4, owner=19)
    for t in range(6):
        issue(r, t, paid=t < 2, action=action)
    p, q = r.head.pending
    # Both answers match; their truths are opposite. At tick 6 either reply is mature.
    actual = Receipt(p.primary, action == truth, Witness(p.verifier, truth))
    second = Receipt(q.primary, action != truth, Witness(q.verifier, 1 - truth))
    bad = {
        "primary": replace(second, ticket=p.primary),
        "witness": replace(second, witness=Witness(p.verifier, 1 - truth)),
        "channel": replace(second, ticket=q.verifier),
        "owner": replace(second, ticket=replace(q.primary, owner=17)),
        "generation": replace(second, ticket=replace(q.primary, generation=1)),
        "serial": replace(second, ticket=replace(q.primary, serial=p.primary.serial)),
    }
    after = issue(r, 6, (bad[source],))
    assert after.accepted == 0 and after.invalid_batches == 1 and after.candidate is None
    assert after.pending == (p, q)
    good = issue(r, 7, (actual, second))
    assert good.accepted == 2 and good.stable_correct == good.shadow_correct == 1
    assert r.resume(good).candidate.origin == 1


def test_broken_batch_cannot_freeze_foreground_or_refresh_exposure():
    r = enter()
    after = issue(r, 5, [None] * 20)
    assert r.resume(after).invalid_batches == 1 and after.remaining == 0
    first = after.pending[0]
    assert first.primary.serial != first.verifier.serial


def test_favorable_offline_ledger_cannot_authorize_field_use():
    assert set(
        admission({"arms": {"candidate": {"founders": True, "prefix": True, "beats_or_ties_k48": True}}})
    ) == {"seen_subjects", "independent_auditor", "qualified_hardware", "formal_acceptance"}


@pytest.mark.parametrize("name", ["owner", "generation", "serial", "channel"])
def test_witness_is_bound_independently(name):
    r = enter()
    p = r.head.pending[0]
    tag = replace(p.verifier, **{name: 99}) if name != "channel" else p.primary
    result = issue(r, 5, (Receipt(p.primary, True, Witness(tag, 1)),))
    assert result.invalid_batches == 1 and result.pending == (p,) and result.candidate is None
    assert issue(r, 6, (Receipt(p.primary, True, Witness(p.verifier, 1)),)).accepted == 1


def test_rotation_and_purchase_share_the_new_generation():
    r = Record(2, owner=7)
    state = issue(r, 0, paid=True, rotate=True)
    token = state.pending[0]
    assert token.primary.generation == token.verifier.generation == state.generation == 1
    for t in range(1, 5):
        issue(r, t)
    assert (
        issue(r, 5, (Receipt(token.primary, True, Witness(token.verifier, 1)),)).candidate.generation == 1
    )


def test_one_remaining_unit_cannot_authorize_two_charges():
    r = Record(3, owner=7)
    assert issue(r, 0, paid=True).remaining == 1
    s = issue(r, 1, paid=True)
    assert s.remaining == 1 and s.denied == 1 and len(s.pending) == 1
    assert r.resume(s) == s


def test_reassigning_both_channels_is_outside_the_trust_model():
    r = Record(4, owner=7)
    for t in range(6):
        issue(r, t, paid=t < 2, action=0)
    p, _ = r.head.pending
    # The second reply is truthful for question one, but both of its
    # original references were replaced upstream with those for zero.
    wrong = Receipt(p.primary, False, Witness(p.verifier, 1))
    got = issue(r, 6, (wrong,), action=0)
    assert got.candidate.origin == 0 and got.candidate.label == 1 and got.actual_advantage == 0


def test_every_ticket_assignment_for_two_matured_answers():
    from itertools import product

    counts = {"valid": 0, "invalid": 0, "swapped": 0, "wrong_label": 0}
    for a, b, y, z in product((0, 1), repeat=4):
        for i, j, k, m in product(range(4), repeat=4):
            r = Record(4, owner=7)
            for t in range(6):
                issue(r, t, paid=t < 2, action=b if t == 1 else a)
            p, q = r.head.pending
            tickets = [p.primary, p.verifier, q.primary, q.verifier]
            got = issue(
                r,
                6,
                (
                    Receipt(tickets[i], a == y, Witness(tickets[j], y)),
                    Receipt(tickets[k], b == z, Witness(tickets[m], z)),
                ),
            )
            if (i, j, k, m) == (0, 1, 2, 3):
                counts["valid"] += 1
                assert got.accepted == 2 and got.candidate.label == z
            elif (i, j, k, m) == (2, 3, 0, 1):
                counts["swapped"] += 1
                counts["wrong_label"] += int(got.candidate is not None and got.candidate.label != z)
            else:
                counts["invalid"] += 1
                assert got.invalid_batches == 1 and got.pending == (p, q) and got.candidate is None
                good = (
                    Receipt(p.primary, a == y, Witness(p.verifier, y)),
                    Receipt(q.primary, b == z, Witness(q.verifier, z)),
                )
                fixed = issue(r, 7, good)
                assert fixed.accepted == 2 and fixed.candidate.label == z and fixed.remaining == 0
    assert counts == {"valid": 16, "invalid": 4064, "swapped": 16, "wrong_label": 4}
