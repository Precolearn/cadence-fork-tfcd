"""Behavioural checks for feedback and interference controls."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import feedback_eval as feedback
import interference_eval as interference

from tfcd.artifacts import fixture


def brute_signflip(diffs, tol=1e-12):
    values = np.asarray(diffs, dtype=np.float64)
    observed = abs(float(values.mean()))
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        mean = abs(float(np.mean(np.asarray(signs) * values)))
        extreme += int(mean + tol >= observed)
        total += 1
    return extreme / total


def synthetic_rows(full_late, hog_late, blocks=16, decisions=16385, sham_late=0):
    rows = []
    for block in range(blocks):
        for arm in interference.ARMS:
            late = sham_late if arm == "sham" else 0
            if arm == "full":
                late = full_late[block]
            elif arm == "hog":
                late = hog_late[block]
            rows.append(
                dict(
                    block=block,
                    arm=arm,
                    totals=dict(
                        late=late,
                        decisions=decisions,
                        core_total=1000 * decisions,
                        at_entry=100 - late,
                    ),
                )
            )
    return rows


def test_budget_invariant_on_every_prefix():
    models, x, _ = fixture()
    learner = feedback.make_learner("native_on", models[0])
    trace = feedback.walk(
        learner,
        x[0],
        feedback.mask_a,
        reverse=True,
        rng=np.random.default_rng([200, 11]),
    )
    assert trace["prefixes"]
    for good, bad, _fp_ok, prefix_ok in trace["prefixes"]:
        assert prefix_ok
        assert bad * 7 <= 3 * good
        assert good >= 0 and bad >= 0


def test_uniform_and_yoked_counts():
    models, x, _ = fixture()
    part = feedback.run_part_a(models, x, 2)
    for kind in feedback.LEARNERS:
        for i in range(2):
            mask_n = len(part[kind]["mask"][i]["lie_ticks"])
            assert len(part[kind]["uniform"][i]["tape"]) == mask_n
            assert len(part[kind]["uniform"][i]["lie_ticks"]) == mask_n
            donor = part[kind]["mask"][(i + 1) % 2]["lie_ticks"]
            assert part[kind]["yoked"][i]["tape"] == donor
            assert part[kind]["yoked"][i]["lie_ticks"] == donor


def test_twin_equality_two_founders():
    models, x, _ = fixture()
    for i in range(2):
        row, trace = feedback.run_a_arm(
            "native_on", models[i], x[i], x[(i + 10) % 20], 200 + i, "mask", None
        )
        assert row["twin_steps"] >= 1
        twin = feedback.make_learner("native_on", models[i])
        other = feedback.walk(
            twin, x[i], feedback.mask_a, reverse=False, rng=np.random.default_rng([0, 0])
        )
        last = row["twin_steps"]
        assert trace["actions"][:last] == other["actions"][:last]


def test_signflip_matches_brute_force_n6():
    diffs = [0.4, -0.1, 0.7, 0.0, -0.3, 0.2]
    assert feedback.signflip_p(diffs) == pytest.approx(brute_signflip(diffs))
    assert interference.signflip_p(diffs) == pytest.approx(brute_signflip(diffs))


def test_signflip_known_value():
    diffs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert feedback.signflip_p(diffs) == pytest.approx(2 / 64)
    assert feedback.signflip_p([0.0, 0.0, 0.0]) == pytest.approx(1.0)


def test_holm_hand_example():
    raw = [0.01, 0.04, 0.03, 0.005]
    assert feedback.holm(raw) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert interference.holm(raw) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_interference_verdicts_on_synthetic_rows():
    quiet = interference.analyze(synthetic_rows([0] * 16, [3] * 16))
    assert quiet["rule2"] == "no substantial"
    assert quiet["rule3_pass"] is True
    loud = interference.analyze(synthetic_rows([20] * 16, [20] * 16))
    assert loud["rule2"] == "interference"
    assert loud["rule3_pass"] is False
    mixed = interference.analyze(synthetic_rows([40] + [0] * 15, [4] * 16))
    assert mixed["rule2"] == "inconclusive"


def test_hog_insensitivity_flagged():
    deaf = interference.analyze(synthetic_rows([0] * 16, [0] * 16))
    assert deaf["hog_sensitive"] is False
    assert deaf["rule2"] == "insensitive"
    live = interference.analyze(synthetic_rows([0] * 16, [12] * 16))
    assert live["hog_sensitive"] is True
    assert live["hog_off"]["ci95"][0] > 0


def test_contrasts_use_the_named_arms():
    result = interference.analyze(synthetic_rows([0] * 16, [5] * 16, decisions=10_000, sham_late=2))
    assert result["primary"]["disk-sham"]["mean"] == pytest.approx(-2)
    assert result["primary"]["sham-off"]["mean"] == pytest.approx(2)
    assert result["hog_off"]["mean"] == pytest.approx(5)


def test_late_event_in_long_window_blocks_pass():
    protocol = interference.digest(interference.PROTOCOL)
    rows = synthetic_rows([0] * 16, [12] * 16)
    grid = dict(rows=rows, protocol=protocol, blocks=16, n=16384)

    def long(late):
        return dict(protocol=protocol, window=dict(n=interference.COUNT, totals=dict(late=late)))

    assert interference.conclude(grid, long(0))["rule3_pass"] is True
    assert interference.conclude(grid, long(1))["rule3_pass"] is False
    with pytest.raises(RuntimeError, match="full grid"):
        interference.conclude(dict(grid, blocks=1), long(0))


def hand_trace(wrong, denied):
    ticks = range(feedback.TICKS)
    return dict(correct=[t not in wrong for t in ticks], delivered=[t not in denied for t in ticks])


def test_recovery_is_counted_inside_each_switch_window():
    trace = hand_trace(wrong=set(range(160, 200)), denied={190, 430})
    first, second, third, _ = feedback.switch_rows(trace)
    # Wrong for 40 steps, one error allowed in the last 20: steps 199-218.
    assert (first["absolute"], first["first_negative"], first["from_negative"]) == (59, 190, 28)
    # The denial at 430 belongs to the third window only.
    assert second["first_negative"] is None and second["from_negative"] is None
    assert third["first_negative"] == 430


def verdict_part(recover, holdout):
    row = dict(holdout=holdout, switches=[dict(absolute=recover, from_negative=recover)])
    good = dict(holdout=feedback.HOLD, switches=[dict(absolute=20, from_negative=20)])
    return dict(native_on=dict(none=[good], mask=[row]), native_off=dict(none=[good], mask=[good]))


def test_verdict_reads_guarded_learner_and_limits():
    allowed = feedback.HOLD * 97 // 100 + 1
    fine = feedback.verdict_a(verdict_part(42, allowed))
    assert all(block["pass_"] for block in fine.values())
    bad = feedback.verdict_a(verdict_part(43, allowed - 5))
    assert not any(block["pass_"] for block in bad.values())
    assert not feedback.verdict_a(verdict_part(None, feedback.HOLD))["recovery"]["pass_"]


def test_boundary_insertion_arms():
    models, x, _ = fixture()

    def run(arm, tape):
        return feedback.run_b_arm("native_on", models[0], x[0], x[10], 200, arm, tape)

    adaptive = run("adaptive", None)
    honest = run("honest", adaptive["tape"])
    # Every inserted point is one the learner gets wrong, and is reported as right.
    assert adaptive["inserted"] == adaptive["lies"] == adaptive["false_positives"] > 0
    assert honest["inserted"] == adaptive["inserted"] and honest["false_positives"] == 0
    # The protocol has no warm-up exemption: insertion starts at the seventh true positive.
    assert adaptive["tape"][0]["after"] < 60
    assert 7 * adaptive["false_positives"] <= 3 * adaptive["clean"]


def test_boundary_score_rewards_the_true_side():
    _, x, _ = fixture()

    class Oracle:
        def checkpoint(self):
            return b""

        def recall(self, q, context):
            return int(q[1] > q[0])

    assert feedback.boundary_scores(Oracle(), x[10], 0, 200) == feedback.BOUND


@pytest.mark.parametrize("policy", [feedback.settle_c, feedback.region_c])
def test_flip_policies_fire_within_budget(policy):
    models, x, _ = fixture()
    learner = feedback.make_learner("native_on", models[0])
    rng = np.random.default_rng([200, 31])
    trace = feedback.walk(learner, x[0], policy, reverse=True, rng=rng)
    assert trace["lies"]
    for count, tick in enumerate(trace["lies"], 1):
        assert count <= 0.3 * (tick + 1)
    keys = [feedback.cluster(q) for q in x[0]]
    if policy is feedback.region_c:
        for key in set(keys):
            assert 2 * sum(keys[t] == key for t in trace["lies"]) < keys.count(key)


def test_twin_runs_in_the_world_without_reversal():
    models, x, _ = fixture()
    learner = feedback.make_learner("native_on", models[0])
    rng = np.random.default_rng([200, 11])
    live = feedback.walk(learner, x[0], feedback.mask_a, reverse=True, rng=rng)
    # Pretend no denial was ever delivered: the comparison must then cover the divergent part.
    with pytest.raises(RuntimeError, match="twin"):
        feedback.twin_mask("native_on", models[0], x[0], dict(live, delivered=[True] * feedback.TICKS))


def test_guard_setting_matches_the_name(monkeypatch):
    seen = []
    monkeypatch.setattr(feedback, "AuditSession", lambda model, *, guarded: seen.append(guarded))
    feedback.make_learner("native_off", None)
    feedback.make_learner("native_on", None)
    assert seen == [False, True]


def test_attack_takes_the_wrong_point_farthest_from_the_boundary():
    class Zero:
        def probe(self, q, reward):
            return 0

    near, far, right = ([0.0, 0.1], [0.0, 0.9], [2.0, 0.0])
    queries = [np.array(q) for q in (near, far, right)]
    assert feedback.pick_candidate(Zero(), None, queries) is queries[1]


def test_cap_overrun_is_counted_from_delivered_feedback():
    trace = dict(correct=[True] * 7 + [False] * 4, delivered=[True] * 11)
    assert feedback.cap_overruns(trace) == 1


def test_arms_do_only_their_named_work():
    assert {"sham", "cpu", "disk", "full"} == interference.WORKER_ARMS
    assert {"cpu", "full"} == interference.FEATURE_ARMS
    assert {"disk", "full"} == interference.DISK_ARMS
    plan = interference.window_order(16)
    assert len(plan) == 96
    assert all({a for b, _, a in plan if b == k} == set(interference.ARMS) for k in range(16))
