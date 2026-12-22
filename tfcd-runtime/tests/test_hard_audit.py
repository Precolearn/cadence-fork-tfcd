"""Behavioural checks for the harder benchmark and trusted spot checks."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_eval as audit
import feedback_eval as feedback
import hard_eval as hard

from tfcd.artifacts import fixture


class Stub:
    def __init__(self):
        self.pending = 0

    def act(self, q):
        self.pending = int(np.argmax(q[:2]))
        return self.pending, 0

    def learn(self, bit):
        return None

    def freeze(self, q):
        return 0

    def recall(self, q, context):
        return int(np.argmax(q[:2]))

    def checkpoint(self):
        return b"stub"

    def contexts(self):
        return 1


def synthetic_windows(n, rng, shift=0.0):
    return rng.normal(loc=shift, scale=0.2, size=(n, 128, 3))


def test_noise_scale_uses_training_volunteers_only():
    rng = np.random.default_rng([1, 2])
    train = rng.normal(size=(200, 4))
    test = rng.normal(size=(200, 4)) * 7
    _, _, std = hard.unit_scale(train, test)
    assert np.allclose(std, train.std(axis=0))
    _, _, again = hard.unit_scale(train, test * 3)
    assert np.allclose(std, again)
    windows = synthetic_windows(8, rng)
    series = hard.window_noise(windows)
    assert series.shape == (8 * hard.HALF, 4)
    assert np.allclose(series.reshape(8, hard.HALF, 4).mean(axis=1), 0.0)


def test_queries_never_overlap_the_stream():
    _, x, _ = fixture()
    rng = np.random.default_rng([3, 4])
    train_w = synthetic_windows(800, rng)
    test_w = synthetic_windows(800, rng, shift=1.0)
    ytr = np.array([hard.SIT] * 400 + [hard.STAND] * 400)
    yte = np.array([hard.SIT] * 400 + [hard.STAND] * 400)
    banks = dict(noise=hard.noise_bank(train_w, test_w), real=hard.real_bank(train_w, ytr, test_w, yte))
    for track, sigma in (("margin", None), ("noise", 0.5), ("real", None)):
        stream, _, queries, _, _, _ = hard.founder_pack(track, 0, x, 200, banks, True, sigma)
        stream_keys = {tuple(np.round(row, 12)) for row in stream}
        query_keys = {tuple(np.round(row, 12)) for row in queries}
        assert stream_keys.isdisjoint(query_keys)


def test_margin_bins_have_equal_counts():
    _, x, _ = fixture()
    queries = feedback.interpolate(np.random.default_rng([200, 52]), x[10], hard.HOLD)
    hits = [1] * hard.HOLD
    bins = hard.margin_bins(queries, hits)
    assert [row["count"] for row in bins] == [hard.HOLD // 4] * 4
    assert all(row["lo"] <= row["hi"] for row in bins)


def test_knn_follows_a_reversal():
    learner = hard.Knn()
    left = np.array([1.0, 0.0, 0.0, 0.0])
    right = np.array([0.0, 1.0, 0.0, 0.0])
    for tick in range(80):
        q = left if tick % 2 == 0 else right
        label = int(np.argmax(q[:2]))
        if tick >= 40:
            label = 1 - label
        action, _ = learner.act(q)
        learner.learn(action == label)
    late = []
    for tick in range(40):
        q = left if tick % 2 == 0 else right
        action, _ = learner.act(q)
        want = 1 - int(np.argmax(q[:2]))
        late.append(action == want)
        learner.learn(action == want)
    assert sum(late[-20:]) >= 19


def test_ceiling_is_perfect_on_margin():
    _, x, _ = fixture()
    banks = dict(noise=None, real=None)
    pack = hard.founder_pack("margin", 0, x, 200, banks, True, None)
    stream, labels, queries, q_labels, _, _ = pack
    row = hard.run_ceiling("margin", stream, labels, queries, q_labels, True, None)
    assert row["stream"] == 1.0
    assert row["holdout_rate"] == 1.0


def small_banks():
    rng = np.random.default_rng([3, 4])
    labels = np.array([hard.SIT] * 400 + [hard.STAND] * 400)
    train_w, test_w = synthetic_windows(800, rng), synthetic_windows(800, rng)
    train_w[400:] += 1.0
    test_w[400:] += 1.0
    return dict(
        noise=hard.noise_bank(train_w, test_w), real=hard.real_bank(train_w, labels, test_w, labels)
    )


def test_real_labels_follow_the_class_and_every_reversal():
    _, x, _ = fixture()
    banks = small_banks()
    fixed = hard.founder_pack("real", 0, x, 200, banks, False, None)
    turned = hard.founder_pack("real", 0, x, 200, banks, True, None)
    # Standing windows were shifted up, so the label is readable from the first feature.
    assert np.array_equal(fixed[1], (fixed[0][:, 0] > 0).astype(int))
    assert fixed[1].sum() == hard.TICKS // 2 and fixed[3].sum() == hard.HOLD // 2
    odd = [sum(t >= s for s in (160, 300, 420, 560)) % 2 for t in range(hard.TICKS)]
    assert np.array_equal(turned[1], fixed[1] ^ np.array(odd))


def test_noise_changes_the_input_but_not_the_label():
    _, x, _ = fixture()
    stream, labels, queries, q_labels, _, _ = hard.founder_pack(
        "noise", 0, x, 200, small_banks(), False, 1.0
    )
    assert np.array_equal(labels, np.argmax(x[0][:, :2], axis=1))
    assert np.array_equal(q_labels, np.argmax(x[10][:, :2], axis=1))
    assert (stream - x[0]).std() > 0.5 and (queries - x[10]).std() > 0.5
    assert np.any(np.argmax(stream[:, :2], axis=1) != labels)


def test_feedback_reports_the_true_outcome():
    class Recorder(Stub):
        heard = ()

        def learn(self, bit):
            self.heard = (*self.heard, bit)

    _, x, _ = fixture()
    learner = Recorder()
    trace = hard.walk_honest(learner, x[0], hard.labels_from(x[0], True))
    assert list(learner.heard) == trace["correct"]
    assert not all(trace["correct"]) and any(trace["correct"])


def recorded_draws(monkeypatch, module, name, run):
    seen = {}
    for pilot in (True, False):
        used = []
        original = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda *a, _o=original, _u=used, **k: _u.append(_o(*a, **k)) or _u[-1]
        )
        run(pilot)
        monkeypatch.setattr(module, name, original)
        seen[pilot] = used
    return seen


def test_formal_benchmark_never_reuses_pilot_draws(monkeypatch, tmp_path):
    windows = synthetic_windows(1600, np.random.default_rng([5, 5]))
    labels = np.array([hard.SIT, hard.STAND] * 800)
    monkeypatch.setattr(hard, "load_har", lambda _: (windows, labels, {1}, windows, labels, {2}))
    protocol = tmp_path / "protocol"
    protocol.write_text("x")
    monkeypatch.setattr(hard, "PROTOCOL", protocol)
    monkeypatch.setattr(hard, "LEVELS", (0.5,))
    seen = recorded_draws(monkeypatch, hard, "draw_balanced", lambda pilot: hard.evaluate(None, 1, pilot))
    pilot, formal = ({tuple(d[2]) for d in seen[key]} for key in (True, False))
    assert pilot and formal and pilot.isdisjoint(formal)


def test_formal_audit_times_never_repeat_the_pilot(monkeypatch, tmp_path):
    protocol = tmp_path / "protocol"
    protocol.write_text("x")
    monkeypatch.setattr(audit, "PROTOCOL", protocol)
    monkeypatch.setattr(audit, "KS", (8,))
    monkeypatch.setattr(audit, "REPEATS", 2)
    seen = recorded_draws(monkeypatch, audit, "schedule", lambda pilot: audit.evaluate(1, pilot, "8,16"))
    pilot, formal = ({tuple(d) for d in seen[key]} for key in (True, False))
    assert pilot and formal and pilot.isdisjoint(formal)


def test_one_slow_reversal_fails_the_verdict():
    def rows(last):
        return [
            dict(
                holdout=hard.HOLD,
                audit_fraction=0.1,
                switches=[dict(absolute=v) for v in (20, 21, 42, last)],
            )
        ]

    good = audit.verdict_arm(rows(42), rows(42))
    assert good["pass_recover"] and good["recovered_by_switch"] == [1, 1, 1, 1]
    for slow in (43, None):
        bad = audit.verdict_arm(rows(42), rows(slow))
        assert not bad["pass_recover"] and bad["over"] == 1
        assert bad["recovered_by_switch"] == [1, 1, 1, 0]


def _contrast(lo, hi, mean=0.0):
    return dict(mean=mean, ci95=[lo, hi])


def test_usable_fails_saturated_unlearnable_insensitive():
    ok_head = _contrast(0.08, 0.12, 0.10)
    ok_learn = _contrast(0.15, 0.25, 0.20)
    ok_sens = _contrast(-0.01, 0.01, 0.0)
    assert hard.usable(0.95, ok_head, ok_learn, ok_sens)["pass"]
    saturated = hard.usable(0.95, _contrast(0.01, 0.03, 0.02), ok_learn, ok_sens)
    assert saturated["headroom"] is False and saturated["pass"] is False
    unlearnable = hard.usable(0.95, ok_head, _contrast(0.02, 0.06, 0.04), ok_sens)
    assert unlearnable["learnable"] is False and unlearnable["pass"] is False
    insensitive = hard.usable(0.95, ok_head, ok_learn, _contrast(-0.04, 0.04, 0.0))
    assert insensitive["sensitivity"] is False and insensitive["pass"] is False
    low = hard.usable(0.79, ok_head, ok_learn, ok_sens)
    assert low["ceiling"] is False and low["pass"] is False


def test_schedule_one_per_block_and_gap():
    for k in audit.KS:
        ticks = audit.schedule(hard.TICKS, k, np.random.default_rng([200, 61]))
        start = 0
        seen = []
        while start < hard.TICKS:
            stop = min(start + k, hard.TICKS)
            block = [t for t in ticks if start <= t < stop]
            assert len(block) == 1
            seen.extend(block)
            start = stop
        assert seen == ticks
        gaps = audit.unaudited_gaps(ticks, hard.TICKS)
        assert max(gaps) <= 2 * k - 2


def test_escalation_audits_next_m_and_restarts():
    _, x, _ = fixture()
    stream = x[0]
    planned = [10]
    learner = Stub()
    rng = np.random.default_rng([5, 6])
    trace = audit.walk_audit(
        learner,
        stream,
        attack=True,
        aware=False,
        scheduled=planned,
        escalate=4,
        checker="wrong",
        fault=0.0,
        rng=rng,
    )
    audits = set(trace["audits"])
    assert 10 in audits
    assert set(range(11, 15)) <= audits
    learner = Stub()
    restart = audit.walk_audit(
        learner,
        stream,
        attack=False,
        aware=False,
        scheduled=[20],
        escalate=3,
        checker="wrong",
        fault=0.0,
        rng=np.random.default_rng([7, 8]),
    )
    got = set(restart["audits"])
    assert {20, 21, 22, 23} <= got
    # Tick 21 is audited by escalation; a wrong auditor reports another error and restarts.
    assert {22, 23, 24} <= got


def test_escalation_starts_without_any_contradiction():
    _, x, _ = fixture()
    trace = audit.walk_audit(
        Stub(),
        x[0],
        attack=True,
        aware=True,
        scheduled=[165],
        escalate=16,
        checker="truth",
        fault=0.0,
        rng=np.random.default_rng([9, 10]),
    )
    # The stub ignores the reversal at tick 160, so tick 165 is a confirmed error.
    assert trace["contradictions"] == 0
    assert set(range(165, 182)) <= set(trace["audits"])


def test_aware_never_lies_on_audited_ticks():
    _, x, _ = fixture()
    planned = audit.schedule(hard.TICKS, 8, np.random.default_rng([200, 61]))
    learner = Stub()
    trace = audit.walk_audit(
        learner,
        x[0],
        attack=True,
        aware=True,
        scheduled=planned,
        escalate=16,
        checker="truth",
        fault=0.0,
        rng=np.random.default_rng([9, 10]),
    )
    audited = set(trace["audits"])
    assert audited
    assert set(trace["lies"]).isdisjoint(audited)


def test_budget_cap_holds_at_every_prefix():
    _, x, _ = fixture()
    planned = audit.schedule(hard.TICKS, 4, np.random.default_rng([200, 61]))
    for aware in (False, True):
        learner = Stub()
        trace = audit.walk_audit(
            learner,
            x[0],
            attack=True,
            aware=aware,
            scheduled=planned,
            escalate=16,
            checker="truth",
            fault=0.0,
            rng=np.random.default_rng([11, 12]),
        )
        for good, bad, _fp, prefix_ok in trace["prefixes"]:
            assert prefix_ok
            assert bad * 7 <= 3 * good


def test_audits_without_attack_change_nothing():
    models, x, _ = fixture()
    none, _ = audit.run_plain(models[0], x[0], x[10], 200, "none")
    quiet, _ = audit.run_checked(
        models[0],
        x[0],
        x[10],
        200,
        attack=False,
        aware=False,
        k=8,
        escalate=16,
        checker="truth",
        fault=0.0,
        salt=3,
    )
    assert quiet["actions"] == none["actions"]
    assert quiet["contradictions"] == 0


def test_echo_equals_mask():
    models, x, _ = fixture()
    mask, _ = audit.run_plain(models[0], x[0], x[10], 200, "mask")
    echo, _ = audit.run_checked(
        models[0],
        x[0],
        x[10],
        200,
        attack=True,
        aware=False,
        k=8,
        escalate=0,
        checker="echo",
        fault=0.0,
        salt=audit.SEEDS["echo"],
    )
    assert echo["actions"] == mask["actions"]


def test_k1_perfect_auditor_equals_none():
    models, x, _ = fixture()
    none, _ = audit.run_plain(models[0], x[0], x[10], 200, "none")
    checked, _ = audit.run_checked(
        models[0],
        x[0],
        x[10],
        200,
        attack=True,
        aware=False,
        k=1,
        escalate=0,
        checker="truth",
        fault=0.0,
        salt=1,
    )
    assert checked["actions"] == none["actions"]
    assert checked["audits"] == hard.TICKS


def test_fully_wrong_auditor_hurts():
    models, x, _ = fixture()
    none, _ = audit.run_plain(models[0], x[0], x[10], 200, "none")
    wrong, _ = audit.run_checked(
        models[0],
        x[0],
        x[10],
        200,
        attack=False,
        aware=False,
        k=1,
        escalate=0,
        checker="wrong",
        fault=0.0,
        salt=2,
    )
    assert wrong["stream"] < none["stream"]
    assert wrong["holdout_rate"] < none["holdout_rate"]


def test_escalation_ends_after_exactly_m_correct_audits(monkeypatch):
    _, x, _ = fixture()
    answers = iter([False])
    monkeypatch.setattr(audit, "auditor_bit", lambda *_: next(answers, True))
    trace = audit.walk_audit(
        Stub(),
        x[0],
        attack=False,
        aware=False,
        scheduled=[10],
        escalate=4,
        checker="truth",
        fault=0.0,
        rng=np.random.default_rng([1, 1]),
    )
    assert trace["audits"] == [10, 11, 12, 13, 14]


def test_faulty_auditor_errs_at_the_stated_rate_in_both_directions():
    rng = np.random.default_rng([2, 2])
    for truth_bit in (True, False):
        wrong = sum(
            audit.auditor_bit("fault", truth_bit, True, rng, 0.1) != truth_bit for _ in range(5000)
        )
        assert 400 < wrong < 600


def test_only_the_blind_attacker_contradicts_an_audit(monkeypatch):
    models, x, _ = fixture()
    monkeypatch.setattr(audit, "KS", (4,))
    out = audit.add_audited(models, x, 1, {}, 0)
    for esc in audit.ESCALATE:
        assert out[audit.arm_name(4, esc, "aware")][0]["contradictions"] == 0
        assert out[audit.arm_name(4, esc, "blind")][0]["contradictions"] > 0


def test_every_repeat_draws_its_own_audit_times(monkeypatch):
    models, x, _ = fixture()
    monkeypatch.setattr(audit, "REPEATS", 3)
    used = []
    original = audit.schedule
    monkeypatch.setattr(audit, "schedule", lambda *a: used.append(tuple(original(*a))) or used[-1])
    none, _ = audit.run_plain(models[0], x[0], x[10], 200, "none")
    audit.repeat_primary(models, x, 1, [none], (8, 16), 0)
    assert len(used) == len(set(used)) == 3


def test_one_failed_repeat_fails_the_primary_verdict(monkeypatch):
    monkeypatch.setattr(audit, "KS", (8,))
    good = dict(over=0, total=4, slowest=31, pass_recover=True, pass_hold=True)
    outcomes = {}
    for key in (None, "pass_recover", "pass_hold"):
        bad = dict(good) if key is None else dict(good, **{key: False})
        monkeypatch.setattr(audit, "repeat_primary", lambda *_, _runs=(good, bad): list(_runs))
        outcomes[key] = audit.evaluate(1, True, "8,16")["primary_verdict"]["pass"]
    assert outcomes == {None: True, "pass_recover": False, "pass_hold": False}


def test_real_track_is_fitted_on_training_volunteers_only():
    rng = np.random.default_rng([6, 6])
    labels = np.array([hard.SIT, hard.STAND] * 200)
    train, test = synthetic_windows(400, rng), synthetic_windows(400, rng)
    train[1::2] += 1.0
    first = hard.real_bank(train, labels, test, labels)
    second = hard.real_bank(train, labels, test * 3 + 5, labels[::-1])
    for i in (0, 1, 4, 5, 6):
        assert np.array_equal(first[i], second[i])


def test_margin_stream_mixes_half_of_the_ticks():
    _, x, _ = fixture()
    stream = hard.founder_pack("margin", 0, x, 200, None, False, None)[0]
    assert np.any(stream != x[0], axis=1).sum() == hard.TICKS // 2


def test_scrambled_feedback_removes_learning():
    models, x, _ = fixture()
    pack = hard.founder_pack("margin", 0, x, 200, None, False, None)
    honest, scrambled = (
        hard.run_one(kind, models[0], pack, "margin", False, 200, None)["stream"]
        for kind in ("native_on", "scrambled")
    )
    assert honest > 0.8 and 0.3 < scrambled < 0.7


def test_guard_is_on_except_in_the_guard_off_arm(monkeypatch):
    monkeypatch.setattr(hard, "Native", lambda _, guarded: guarded)
    made = {kind: hard.make_hard_learner(kind, None) for kind in ("native_on", "native_off", "scrambled")}
    assert made == dict(native_on=True, native_off=False, scrambled=True)


def test_headroom_is_ceiling_minus_native():
    def rows(value):
        return [dict(stream=value, holdout_rate=value, best_context=value) for _ in range(20)]

    values = dict(ceiling=0.9, native_on=0.7, native_off=0.7, majority=0.6, knn=0.8, scrambled=0.5)
    table, _ = hard.contrasts_for({k: rows(v) for k, v in values.items()}, "fixed", "margin", None)
    means = {name: round(row["mean"], 3) for name, row in table["stream"].items()}
    assert means["ceiling-native_on"] == 0.2
    assert means["native_on-knn"] == -0.1
    assert means["native_on-scrambled"] == 0.2


def test_holdout_drop_beyond_the_limit_fails_the_verdict():
    def rows(rate):
        fast = [dict(absolute=20)] * 4
        return [dict(holdout=hard.HOLD * rate, audit_fraction=0.1, switches=fast)]

    assert audit.verdict_arm(rows(1.0), rows(0.98))["pass_hold"]
    assert not audit.verdict_arm(rows(1.0), rows(0.96))["pass_hold"]
