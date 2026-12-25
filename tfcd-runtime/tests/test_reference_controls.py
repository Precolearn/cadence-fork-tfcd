"""Causal switching, independent alert assumptions and delayed-action attribution."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.session import AuditSession
from tfcd.solver import LIBRARY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from calibration_eval import alarm_counts, diagnose, draws
from capacity_build import LAYOUTS, sources
from check_endurance import cycles
from check_origins import plan as check_origins
from check_quorum import anytime
from check_spacing import plan as check_plan
from confirmed_eval import Confirmed, audit
from handset_eval import segment
from late_audit_eval import Tail
from learning_eval import advance
from origins_eval import CASES as ORIGINS
from origins_eval import panel
from paired_eval import DelayedNeighbors, donated, matched
from quorum_eval import majority
from quorum_scores import alarm, detect, triplet, unpack
from reference_policy import Recent, observe_history, route
from return_eval import observe, prefix, worlds
from scope_eval import Limited, simulate
from spacing_eval import schedule as spacing
from witness_route_eval import MISSING, MIXED, OPPOSITE, SAME, choices, panels


@pytest.mark.parametrize("world", ["fixed", "reversing"])
def test_source_identity_and_independent_reconstruction(world):
    masks = {}
    for name in ORIGINS:
        times, values = panel(name, world, 2, 7)
        independent, draws, delay = check_origins(name, 2, 7, world=world)
        assert times == independent and len(times) == 218 and delay == 2
        assert np.array_equal(values, draws)
        masks[name] = values < 0.01
    assert np.all(masks["common100"] == masks["common100"][:, :1])
    clock = np.arange(680)
    changed = ((clock >= 160) & (clock < 300)) | ((clock >= 420) & (clock < 560))
    for stale, ordinary, num in (("stale_one", "independent", 1), ("stale_three", "triple", 3)):
        actual = (masks[stale] != masks[ordinary]).sum(axis=1)
        assert np.array_equal(actual, changed * num * int(world == "reversing"))


def test_three_observations_agreements_expire_and_ties_fall_back():
    r = route([1] * 7, [0, 1, 1, 1, 0, 0, 0], [0] * 7, [1, 1, 0, 0, 1, 0, 0])
    assert r["use"] == [0, 1, 1, 1, 0, 1, 0]
    assert r["gate"] == [0, 1, 1, 1, 0, 1, 0]
    assert r["recent"][4] == 1


def test_gate_requires_the_issued_pair_and_can_recover_from_bad_input():
    gate = Recent()
    for inputs in ((1, 0, 0), (0, True, 0), (0, 1, 2)):
        with pytest.raises(ValueError):
            gate.decide(*inputs)
    first = gate.decide(0, 1, 0)
    with pytest.raises(RuntimeError):
        gate.decide(1, 1, 0)
    with pytest.raises(ValueError):
        gate.settle(replace(first), False)
    with pytest.raises(ValueError):
        gate.settle(first, 1)
    gate.settle(first, False)
    with pytest.raises(ValueError):
        gate.settle(first, False)
    nxt = gate.decide(1, 1, 0)
    assert nxt.use_shared
    gate.settle(nxt, None)
    assert not gate.decide(2, 1, 0).use_shared


def test_forced_local_clears_old_gain_even_if_it_fails():
    r = route([1] * 4, [0] * 4, [0, 0, 1, 0], [1] * 4)
    assert r["use"] == [0, 1, 0, 0]
    assert all(v[2:] == [0, 0] for v in r.values())


def test_reference_is_frozen_and_never_uses_an_unsettled_feedback():
    x = np.ones((11, 4))
    y = np.array([0, 1] + [1] * 4 + [0] * 5)
    vote, flag = observe_history(x, y, 2)
    assert vote.tolist() == [0] * 11
    assert flag.tolist() == [0] * 6 + [1] * 4 + [0]
    for i in range(2, len(x)):
        altered = y.copy()
        altered[i:] ^= 1
        other, flags = observe_history(x, altered, 2)
        np.testing.assert_array_equal(vote, other)
        np.testing.assert_array_equal(flag[: i + 1], flags[: i + 1])
    with pytest.raises(ValueError):
        observe_history(np.zeros_like(x), y, 2)


@pytest.mark.parametrize("q", [0.01, 0.05, 0.16, 0.4])
def test_skipped_queries_leave_mixture_unchanged(q):
    indices = np.arange(3, 680, 8)
    for pattern in (np.zeros(len(indices), bool), np.ones(len(indices), bool), indices % 3 == 0):
        assert alarm(indices, pattern, q) == anytime(indices, pattern, q)


def test_alarm_counterexample_all_successful_selection_is_biased():
    t = np.arange(680)
    r = np.ones_like(t, dtype=bool)
    a = t % 100 != 0
    result = detect(t, r, a, r, 0.01)
    assert result["conditional"][0] is not None
    assert result["joint"][0] is None
    assert result["bounded"][0] is None


def test_triplet_declines_an_undefined_ratio_and_waits_for_complete_window():
    t = np.arange(16) * 8
    r = np.ones(16, bool)
    balanced = t % 16 == 0
    assert triplet(t, r, r, balanced, 16) == (None, 1, 0)
    assert triplet(t, balanced, r, r, 16) == (120, 0, 0)
    assert triplet(t, balanced, r, r, 32) == (None, 0, 0)


@pytest.mark.parametrize(
    "errors,expected",
    [
        ([0, 0, 0, 1, 1], (True, 3)),
        ([1, 0, 0, 0, 1], (True, 4)),
        ([1, 0, 0, 1, 1], (False, 5)),
        ([1, 1, 1, 1, 1], (False, 3)),
    ],
)
def test_stop_at_first_majority(errors, expected):
    assert majority(True, errors) == expected
    assert majority(False, errors) == (not expected[0], expected[1])


@pytest.mark.parametrize("lag", [1, 4])
def test_delayed_corrections_match_an_oracle_prefix_without_reissuing(lag):
    models, raw, labels = fixture()
    model, x = models[0], raw[0]
    tail = Tail(model, LIBRARY)
    real = []
    for t in range(18):
        action = tail.issue(t, x[t])
        real.append(action)
        # Every issued result is initially wrong, including the first one before a checkpoint exists.
        tail.observe(t, x[t], action, action != int(labels[0, t]), True)
        j = t - lag
        tail.resolve(t, j, None if j < 0 else real[j] == int(labels[0, j]))
        clean = AuditSession(model, guarded=True)
        pending = None
        for k in range(t + 1):
            choice = advance(clean, x[k], pending, k, 0)
            pending = choice.action == (int(labels[0, k]) ^ int(k > j))
        if t:
            assert tail.state.checkpoint() == clean.checkpoint()
        assert tail.outcome == pending
        assert len(tail.slots) <= lag
    assert len(real) == 18
    assert tail.steps == (18 - lag) * lag


def test_active_memory_layout_is_isolated_from_the_fallback():
    for name, (width, _, _) in LAYOUTS.items():
        actor, control = sources(name)
        assert "fallback: Hot," in actor
        if width != 24:
            assert f"hot: [Hot<{width}>; {192 // width}]" in actor
            assert "Hot<const N: usize = 24>" in control


def test_unreported_comparison_clears_every_window_without_a_fake_loss():
    r = route([1] * 4, [0] * 4, [0] * 4, [1, None, 1, 0])
    assert all(answers == [0, 1, 0, 1] for answers in r.values())
    for bad in ([1], [1, 1, 0], [2, 1], [0.1, 1]):
        with pytest.raises(ValueError):
            route([1, 1], [0, 0], [0, 0], bad)
    with pytest.raises(ValueError):
        route([1], [0], [2], [0])


def test_frozen_history_rejects_partial_or_non_binary_reports():
    for bad in ([0, None, 1], [0, 1, 2], [0, 0.5, 1], [[1], [0], [1]]):
        with pytest.raises(ValueError):
            observe_history(np.ones((3, 4)), bad, 1)
    for bad_features in (np.ones(3), np.empty((3, 0)), np.full((3, 4), np.nan)):
        with pytest.raises(ValueError):
            observe_history(bad_features, [0, 1, 0], 1)


def test_late_approval_changes_only_the_next_choice_and_never_the_issued_prefix():
    _, raw, _ = fixture()
    x = raw[0, :16]
    # Identical points make the first answered example decisive for the nearest-neighbour vote.
    points = np.repeat(x[:1], len(x), axis=0)
    a = np.ones(16, dtype=int)
    b = a.copy()
    b[0] = 0
    u = np.ones((16, 5))
    cards = [audit(DelayedNeighbors(48), points, target, x, {0, 15}, u, "lag4") for target in (a, b)]
    first, second = (unpack(row, "actions").astype(int).tolist() for row in cards)
    assert first[:5] == second[:5] == [0] * 5
    assert first[5] == 1 and second[5] == 0
    for row in cards:
        assert row["accepted"] == sum(unpack(row, "queries")[:-4])
        assert row["accepted"] < sum(unpack(row, "queries"))
    assert unpack(cards[0], "queries")[5] and not unpack(cards[1], "queries")[5]


def test_donated_answer_matches_recipient_action_even_when_the_donor_disagrees():
    _, raw, _ = fixture()
    x = raw[0, :16]
    target = np.arange(16) % 2
    u = np.ones((16, 5))
    q = np.ones(16, dtype=bool)
    locked = (q, target)
    row = audit(DelayedNeighbors(48), x, target, x, set(), u, "lag4", locked=locked)
    seen, answers = donated(row)
    np.testing.assert_array_equal(seen, q)
    np.testing.assert_array_equal(answers, target)
    assert matched(x, x, row, 48) == {k: row[k] for k in ("actions", "hold")}
    assert row["accepted"] == 12
    assert row["votes"] == 48
    assert row["oldest"] == 5


def test_confirmed_bootstrap_rejects_incomplete_freeze_and_preserves_the_last_state():
    models, raw, _ = fixture()
    state = Confirmed(models[0], LIBRARY)
    x = raw[0, :8]
    for k in range(2):
        with pytest.raises(RuntimeError, match="insufficient confirmations"):
            state.freeze(x)
        before = state.act(x[k])
        assert state.act(x[k]) == before
        state.accept(x[k], before, True)
    saved = state.prefix.checkpoint()
    assert len(state.freeze(x)) == 2 and state.accepted == 2
    assert saved == state.prefix.checkpoint()


def test_long_recovery_includes_complete_intervals_in_an_incomplete_last_cycle():
    _, _, y = fixture()
    z = y[0].astype(np.uint8)
    result = cycles(np.r_[z, z[:560]], z)
    assert (result["total"], result["within42"], result["partial"]) == (7, 7, 0)
    other = cycles(np.r_[z, z[:561]], z)
    assert other["partial"] == 1 and other["total"] == 7
    z[160:300] ^= 1
    assert cycles(z, y[0])["missed"] == 1


def test_supported_alarm_suspends_only_the_supported_shared_choices():
    ref = [1] * 4 + [0] * 3 + [1] * 3
    z = [1] + [0] * 3 + [1] * 6
    result = simulate([1] * 10, [0] * 10, [0] * 10, ref, 1, z)
    assert result["risk"] == [0, 0, 1, 2, 2, 2, 2, 2, 1, 0]
    assert result["flag"] == [0] * 4 + [1] * 5 + [0]
    assert result["action"][6:] == [1, 0, 0, 1]
    assert result["global"][6:] == [0, 0, 0, 1]
    # Both local answers failed. Their opposites restore the shared evidence.
    assert result["use"][7:] == [0, 0, 1]


def test_unsupported_reversal_and_missing_feedback_do_not_manufacture_evidence():
    ref = [1, 1, 1, 0, 0, 1, 1]
    r = simulate([1] * 7, [0] * 7, [0] * 7, ref, 1, [0, 0, None, 0, 0, 0, 0])
    assert r["risk"] == [0, 0, 1, 1, 1, 1, 2]
    assert sum(r["flag"]) == 0
    assert r["use"][3] == 0
    with pytest.raises(ValueError):
        simulate([1] * 7, [0] * 7, [0] * 7, ref, 1, [0] * 6 + [2])


def test_scoped_alarm_rejects_out_of_order_or_repeated_outcomes():
    gate = Limited()
    with pytest.raises(ValueError):
        gate.decide(0, 1, 0, 2)
    d = gate.decide(0, 1, 0, 1)
    with pytest.raises(ValueError):
        gate.settle(replace(d), True)
    with pytest.raises(ValueError):
        gate.settle(d, 1)
    gate.settle(d, True)
    with pytest.raises(ValueError):
        gate.settle(d, True)
    forced = gate.decide(1, None, 0, 0)
    assert not forced.supported and not forced.use_shared
    gate.settle(forced, False)
    assert gate.risk == 1


def test_equal_startup_audit_budget_and_independent_replay():
    phases = set()
    for i in range(20):
        base, samples, _ = spacing("base", 0, i)
        phases.add(min(base))
        assert len(base) == 170
        for kind in ("base", "front", "spread", "front_only", "spread_only"):
            ticks, errors, burst = spacing(kind, 0, i)
            mask, noise, extra = check_plan(kind, 0, i)
            assert ticks == mask and base <= ticks
            assert burst == extra == (0 if kind.endswith("_only") else 2)
            assert len(ticks) == (170 if kind == "base" else 218)
            assert np.array_equal(samples, errors) and np.array_equal(samples, noise)
            if kind.startswith("front"):
                assert ticks == base | set(range(64))
            if kind.startswith("spread"):
                assert len([t for t in ticks - base if t < 64]) < 6
    assert phases == set(range(4))


def test_equally_sized_schedules_distinguish_spacing_from_coverage():
    even, u, extra = spacing("even", 0, 0)
    cluster, v, _ = spacing("cluster", 0, 0)
    burst, w, delay = spacing("burst", 0, 0)
    assert len(even) == len(cluster) == 170 and even == burst
    assert np.all(np.diff(sorted(even)) == 4)
    assert set(np.diff(sorted(cluster))) == {1, 7}
    assert extra == 0 and delay == 2
    np.testing.assert_array_equal(u, v)
    np.testing.assert_array_equal(u, w)


@pytest.mark.parametrize("burst, extra", [(0, []), (2, [5, 6])])
def test_extra_checks_must_follow_the_late_reply_not_the_failure(burst, extra):
    _, raw, _ = fixture()
    x = raw[0, :12]
    # A cold neighbor answers 0. Only the first reply indicates failure.
    y = np.ones(12, dtype=int)
    policy = DelayedNeighbors(48)
    r = audit(policy, x, y, x, {0, 8}, np.ones((12, 5)), "lag4", burst=burst)
    assert np.flatnonzero(unpack(r, "queries")).tolist() == [0, *extra, 8]
    assert r["accepted"] == 1 + len(extra)
    assert r["votes"] == 3 * (2 + len(extra))


def test_permanent_and_returning_worlds_have_the_same_evidence_up_to_the_branch():
    models, x, y = fixture()
    points = x[0, :40]
    labels = y[0, :40]
    wrong = np.arange(len(points)) % 5 == 0
    cases = {k: (truth, seen, cuts) for k, truth, seen, cuts in worlds(points, labels, 8, 10, 24, wrong)}
    first, second = cases["noisy"], cases["stay_noise"]
    np.testing.assert_array_equal(first[0] ^ first[1], wrong)
    np.testing.assert_array_equal(second[0] ^ second[1], wrong)
    np.testing.assert_array_equal(first[0][:24], second[0][:24])
    assert (first[0][24:] != second[0][24:]).all()
    assert first[2] == [10, 24] and second[2] == [10]
    w = np.array([0.4, 1, 0.2, -0.1, 0])
    a, b = [observe(models[0], points, seen, w, 8) for _, seen, _ in (first, second)]
    prefix(a, b, 25)
    # Step 24 was issued before the first differing outcome.
    b["scoped"]["action"][24] ^= 1
    with pytest.raises(RuntimeError, match="future changed action"):
        prefix(a, b, 25)
    np.testing.assert_array_equal(cases["masked"][1], cases["fixed"][1])
    np.testing.assert_array_equal(cases["masked"][0], cases["stay"][0])


def test_phone_segments_never_bridge_a_pause_or_an_unrelated_activity():
    def records(code, n, start=0, g=9.80665):
        return b"".join(f"1630,{code},{i},{g},0,0;\n".encode() for i in range(start, start + n))

    blob = (
        records("D", 49)
        + records("A", 1)
        + records("D", 51, 100)
        + records("E", 50, 151)
        + records("D", 50, 201, 200.0)
    )
    x, y, stats = segment(blob, 1630)
    assert y == [0, 1]
    assert x.shape == (2, 4)
    np.testing.assert_allclose(x[:, 0], 1)
    assert (stats["raw"], stats["tail"], stats["rejected"], stats["runs"]) == (200, 50, 1, 4)
    with pytest.raises(RuntimeError, match="person mismatch"):
        segment(blob, 1631)


def test_three_warmups_share_the_same_questions_but_no_post_warmup_answers():
    y = np.repeat([0, 1], 60)
    contrasts = list(draws(y, 1630, 2))
    assert len(contrasts) == 6
    expected = contrasts[0][2][16:]
    assert len(set(expected)) == 72 and np.all(expected[1:] > expected[:-1])
    assert sum(y[expected]) == 36
    for order, start, ids, a, b, bad in contrasts:
        np.testing.assert_array_equal(np.sort(ids[16:]), expected)
        assert len(set(ids)) == 88
        assert set(ids[:16]) <= set(range(16)) | set(range(60, 76))
        assert sum(y[ids[:16]]) == {"sit": 0, "stand": 16, "both": 8}[start]
        if order == "ordered":
            np.testing.assert_array_equal(ids[16:], expected)
        else:
            np.testing.assert_array_equal(ids[16:], contrasts[3][2][16:])
        assert (a, b) == contrasts[0][3:5] and 21 <= a <= 34 and 53 <= b <= 70
        np.testing.assert_array_equal(bad, contrasts[0][-1])


def test_alerts_already_in_progress_are_not_new_detections():
    flags = [0] * 21 + [1] * 32 + [0] * 35
    early = alarm_counts(flags, [21, 53])
    assert early["already_on"] and early["already_off"] and not early["both"]
    in_time = alarm_counts([0] * 29 + [1] * 32 + [0] * 27, [21, 53])
    assert in_time["early"] and in_time["clear"] and in_time["both"]
    late = alarm_counts([0] * 30 + [1] * 32 + [0] * 26, [21, 53])
    assert not late["early"] and not late["clear"]
    row = dict(
        reported=[0] * 16 + [1, 1, 0],
        truth=[0] * 16 + [1, 1, 0],
        scoped={"flag": [0] * 16 + [0, 1, 1]},
        warning=[0] * 19,
        changes=[],
        history=[0] * 19,
        alternative=[0] * 16 + [1, 1, 0],
    )
    cell = {}
    diagnose(row, cell)
    assert cell["details"] == dict(
        streams=1, both_bits=0, unknown_steps=2, flagged_unknown=1, personal_right=1, alternative=3
    )
    assert cell["limited"]["steps"] == 2 and cell["personal"]["steps"] == 0


def test_five_neighbors_are_one_reference_and_a_current_error_cannot_change_its_own_choice():
    # Three positive outcomes, three negative outcomes, then a late/missing result.
    z = [0] * 5 + [1] * 5 + [1, 1, 1, 0, 0, 0, 1, None, 1, 1, 1, 1]
    n = len(z)

    def run(seen):
        return choices([0] * 10 + [5] * (n - 10), seen, 10, [1] * n, [0] * n, [0] * n, [1] * n)

    r = run(z)
    assert r["state"][10:] == [
        MIXED,
        MIXED,
        MIXED,
        SAME,
        MIXED,
        MIXED,
        OPPOSITE,
        MIXED,
        MIXED,
        MIXED,
        MIXED,
        SAME,
    ]
    assert sum(r["use"]) == 2
    assert r["pick"][13] == 1 and r["pick"][16] == 0
    for i in range(10, n):
        other = run(z[:i] + [0] * (n - i))
        prefix(r, other, i + 1)


def test_no_evidence_cannot_be_reported_as_an_invalidation():
    n = 20
    for init in ([1] * 10, [1] * 6 + [0] * 4):
        r = choices([5] * n, init + [0] * 10, 10, [1] * n, [0] * n, [0] * n, [1] * n)
        assert r["state"] == [MISSING] * n
        assert not any(r["use"]) and not any(r["pick"])
        assert r["mixed_prior"][10:] == [1] * 10
    votes = [5] * n
    votes[13] = 4
    blocked = [0] * n
    blocked[14] = 1
    r = choices(votes, [0] * 5 + [1] * 5 + [0] * 10, 10, [0] * n, [1] * n, blocked, [0] * n)
    assert r["state"][13:19] == [MISSING, MISSING, MIXED, MIXED, MIXED, OPPOSITE]
    assert r["mixed_prior"][14] == 1
    assert r["pick"][18] == 0 and r["same_only"][18] == 1


def test_dual_failure_is_counted_even_if_the_reference_alone_would_be_right():
    n = 16
    r = choices([5] * n, [0] * 5 + [1] * 11, 10, [0] * n, [0] * n, [0] * n, [0] * n)
    assert r["state"][13] == SAME
    assert r["pick"][13] == 0 and r["direct"][13] == 1 and not r["use"][13]


def test_early_spread_and_single_class_warmups_use_the_same_later_samples():
    labels = np.repeat([0, 1], 71)
    cases = list(panels(5, np.ones((len(labels), 4)), labels, 1630, 0))
    assert [k for k, *_ in cases] == ["survey", "first", "spread", "single"]
    tail = cases[1][1][16:]
    assert len(set(tail)) == 72 and np.all(tail % 71 >= 32)
    for name, ids, a, b, noise in cases[1:]:
        np.testing.assert_array_equal(ids[16:], tail)
        assert len(set(ids)) == 88 and np.all(ids[:16] % 71 < 32)
        assert (a, b) == cases[0][2:4]
        np.testing.assert_array_equal(noise, cases[0][-1])
        assert labels[ids[:16]].sum() == (0 if name == "single" else 8)
