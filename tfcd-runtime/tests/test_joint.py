import json
import subprocess
import sys
from copy import deepcopy
from itertools import product
from random import Random

import pytest

from tfcd.joint import METHODS, Joint, Schedule
from tfcd.joint_rules import POSSIBLE, Relation, Relations, dependencies, insert, key_of
from tfcd.joint_stream import Feed, Window, hypothetical, reading
from tfcd.journal import Record
from tfcd.movement import CHANNELS
from tfcd.selective import SITES, Attention


def take(x, y, *, gap=False):
    p = x.request()
    return x.receive(reading(p.mask, y), gap=gap)


def full(table, k, target=2):
    return insert(target, k, table >> k & 1)


@pytest.mark.parametrize("method", METHODS)
def test_budget_at_every_prefix_including_the_unfinished_tail(method):
    g = Joint(Schedule(method))
    rng = Random(1469)
    expected = [0] * 8
    latest = 0
    steps = set()
    for t in range(1, 1718):
        req = g.request()
        if t % 3 == 1:
            latest = 0
        y = rng.randrange(8)
        gap = rng.randrange(13) == 0
        old = deepcopy(g) if t % 17 == 0 else None
        est = take(g, y, gap=gap)
        if old is not None:
            other = take(old, y ^ (7 ^ req.mask), gap=gap)
            assert other == est and old == g
        assert est.plan == req and est.measured == y & req.mask
        assert est.proposed & req.mask == y & req.mask
        assert est.proposed in POSSIBLE[est.reasoning.compatible]
        assert y in POSSIBLE[est.reasoning.observed]
        if gap:
            assert est.changed is None
        assert not latest & (7 ^ req.mask)
        latest |= 7 ^ req.mask
        if t % 3 == 0:
            assert latest == 7
        if req.mask == 7:
            steps.add((t - 2) % 12)
        for i in range(8):
            expected[i] += int((req.mask & i) == i)
        assert all(expected[1 << i] == g.schedule.seen(i) for i in SITES)
        assert all(expected[7 ^ (1 << i)] == g.schedule.together((i + 1) % 3, (i + 2) % 3) for i in SITES)
        assert expected[7] == g.schedule.joint
        assert sum(g.schedule.seen(i) for i in SITES) == 2 * t - int(g.schedule.pending)
        if t % 12 == 0:
            assert expected[7] == (0 if method == "pairs" else t // 12)
        if t <= 192 or t % 19 == 0:
            assert Joint.read(g.pack()) == g
    if method == "adaptive":
        assert steps == {0, 3, 6, 9}


def test_no_audits_matches_original_pair_model_including_risk_and_saturated_counts():
    g = Joint(Schedule("pairs"))
    a = Attention()
    rng = Random(9876543)
    for t in range(3500):
        value = rng.randrange(8) if t < 1847 else 7
        gap = t % 419 == 17
        req = a.request()
        row = reading(req.visible, value)
        before = a.receive(row, gap=gap)
        after = g.receive(row, gap=gap)
        assert after.direct == after.proposed == before.guess
        assert before.request.risk == after.plan.risks
        assert after.scores[before.request.missing] == before.likelihood
        assert before.changed == after.changed
        assert a.counts == g.associations.counts and a.recent == g.associations.recent
    assert Joint.read(g.pack()) == g and g.rules.active() == 0


def test_all_boolean_relations_derive_only_observed_inputs_and_minimal_edges():
    for target, table in product(SITES, range(16)):
        outputs = {full(table, j, target) for j in range(4)}
        assert len(outputs) == 4
        model = Relation()
        for t, k in enumerate(range(8), 1):
            value = full(table, k % 4, target)
            assert key_of(target, value) == k % 4
            model.update(target, value, t)
            assert model.code == (table if t == 8 else None)
        assert model.promoted == 1 and model.lost == 0
        family = Relations()
        family.tables[target].rows = model.rows
        family.tables[target].code = table
        family.tables[target].promoted = 1
        edges = 0
        for j in SITES:
            if j != target and any((v ^ (1 << j)) not in outputs for v in outputs):
                edges |= 1 << j
        assert dependencies(target, table) == edges
        for mask, bits in product(range(8), repeat=2):
            obs = reading(mask, bits)
            raw = {v for v in range(8) if (v ^ bits) & mask == 0}
            result = family.project(obs)
            expected = raw & outputs
            assert set(POSSIBLE[result.observed]) == raw
            assert set(POSSIBLE[result.compatible]) == (expected or raw)
            assert result.conflict == (0 if expected else 1 << target)
            forced = sum(
                1 << k for k in SITES if not mask >> k & 1 and len({(v >> k) & 1 for v in expected}) == 1
            )
            assert result.constrained == forced


def test_repetition_of_one_condition_cannot_teach_unseen_rows():
    model = Relations()
    for t in range(1, 201):
        model.apply(7, 0, t)
        model.apply(3, 3, t)
    assert not model.active()
    assert model.tables[2].rows[0] == (0, 199, 200)
    assert model.tables[2].rows[3] is None


def test_joint_relation_changes_only_after_actual_evidence_and_recovers():
    learner = Joint(Schedule("fixed"))
    i = 0
    for tick in range(1, 214):
        if learner.request().mask == 7:
            i += 1
        relation = 6 if tick < 112 else 9
        value = full(relation, i % 4)
        record = take(learner, value)
        if tick == 86:
            assert learner.rules.active() == record.promoted == 7
            assert [r.code for r in learner.rules.tables] == [6] * 3
        if tick == 112:
            assert learner.rules.active() == 7 and record.proposed != value
        if tick == 122:
            assert record.reasoning.conflict == 7 and not learner.rules.active()
            assert all(r.lost == 1 for r in learner.rules.tables)
        learner = Joint.read(learner.pack())
    assert [r.code for r in learner.rules.tables] == [9] * 3


def test_partial_evidence_retires_an_impossible_rule_without_fabricating_a_replacement():
    family = Relations()
    for t in range(8):
        family.apply(7, t % 4, t + 1)
    assert family.active() == 4
    assert dependencies(2, 0) == 0
    old = deepcopy(family)
    preview = hypothetical(family, "??1", CHANNELS)
    assert preview["contradicted"] == ["leg"] and family == old
    evidence, promoted = family.apply(4, 4, 9)
    assert evidence.conflict == 4 and not promoted and family.active() == 0
    assert not any(family.tables[2].rows)


def test_two_individually_plausible_but_incompatible_rules_require_abstention():
    family = Relations()
    # A=B and B=A can each fit any single bit. C=A XOR B
    # then contradicts the sole observation C=1 when all are applied.
    for i, code in enumerate((10, 10, 6)):
        for k in range(8):
            family.tables[i].update(i, full(code, k % 4, i), k + 1)
    assert family.inspect(0, 0).conflict == 0
    d, added = family.apply(4, 4, 9)
    assert d.conflict == 7 and not added and family.active() == 0
    assert d.observed == d.compatible and d.constrained == 0


def test_bad_arguments_or_unrequested_data_cannot_change_the_model():
    g = Joint()
    for t in range(30):
        old = g.pack()
        mask = g.request().mask
        row = reading(mask, 5)
        bad = [
            (True, True, True),
            (None, None, None),
            (1, None, 3),
            reading(mask ^ 1, 7),
            list(row),
            None,
        ]
        for item in bad:
            with pytest.raises(ValueError):
                g.receive(item, gap=False)
        with pytest.raises(ValueError):
            g.receive(row, gap=0)
        assert g.pack() == old
        take(g, t % 8)


def test_restore_rejects_altered_data_even_when_the_outer_record_was_reencoded():
    g = Joint()
    n = 0
    for _ in range(182):
        n += int(g.request().kind == "joint")
        take(g, full(6, n % 4))
    assert g.rules.active() == 7 and g.schedule.joint >= 15
    raw = g.pack()
    assert Joint.read(raw) == g

    def reject(part, key, value):
        bad = deepcopy(raw)
        part(bad)[key] = value
        with pytest.raises((TypeError, ValueError)):
            Joint.read(bad)

    reject(lambda d: d["schedule"], 2, 7)
    reject(lambda d: d["schedule"], 3, 4)
    reject(lambda d: d["schedule"], 4, [2] * 17)
    reject(lambda d: d["schedule"], 5, [1, 1, 1])
    reject(lambda d: d["tables"][0], 0, False)
    reject(lambda d: d["tables"][0], 1, 1)
    reject(lambda d: d["tables"][0][2][1], 1, 13)
    reject(lambda d: d["tables"][1][2][2], 0, 1 - g.rules.tables[1].rows[2].outcome)
    reject(lambda d: d["recent"][0], 1, 4)
    reject(lambda d: d, "counts", "A" * len(raw["counts"]))
    reject(lambda d: d, "extra", 1)


def test_only_accepted_rows_are_quantized_across_interruptions():
    f = Feed("motion")
    at = -40000000
    for y in list(range(8)) * 6:
        w = Window(f)
        mask = w.plan.mask
        selected = [c for i, c in enumerate(CHANNELS) if mask >> i & 1]
        for j in range(30):
            at += 40000000
            if j == 5:
                if y % 2:
                    w.append({"segment": True})
                else:
                    at += 370000000
            row = {
                "at_ns": at,
                **{v: [(-1) ** j * 2 if y >> CHANNELS.index(v) & 1 else 0, 0, 9] for v in selected},
            }
            if j == 6:
                with pytest.raises(ValueError):
                    w.append({**row, "unknown": [1, 2, 3]})
                with pytest.raises(ValueError):
                    w.append({**row, selected[0]: [1, 2, 157]})
            seen = w.append(row)
            if j < 29:
                assert seen is None
        assert w.gap and w.discarded == 5 and w.n == 0 and seen == reading(mask, y)
        result = f.learner.receive(seen, gap=w.gap)
        assert result.changed is None
        f.through = w.last


def test_duplex_restart_and_read_only_preview(tmp_path):
    state = tmp_path / "stream"
    cmd = [sys.executable, "-m", "tfcd.joint_stream", "--store", str(state)]
    previous = None
    k = 0
    for start, end in [(0, 1), (1, 13), (13, 41), (41, 216)]:
        with subprocess.Popen(
            [*cmd, "--bits"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as p:
            data = json.loads(p.stdout.readline())
            assert data["kind"] == "start" and data["step"] == start
            if previous:
                assert data["sha256"] == previous["sha256"] and data["next"] == previous["next"]
            for t in range(start, end):
                if data["next"]["kind"] == "joint":
                    k += 1
                truth = full(6, k % 4)
                line = {"at": t, **{s: truth >> "abc".index(s) & 1 for s in data["next"]["need"]}}
                p.stdin.write(json.dumps(line) + "\n")
                p.stdin.flush()
                data = json.loads(p.stdout.readline())
                assert data["kind"] == "durable" and not data["physical_authority"]
                assert data["step"] == t + 1 and data["through"] == t
            previous = data
            p.stdin.close()
            assert json.loads(p.stdout.readline())["kind"] == "end"
            assert p.wait(timeout=10) == 0
    raw = (state / "state").read_bytes()
    preview = json.loads(subprocess.check_output([*cmd, "--given", "10?"]))
    assert preview["inference"]["under_remaining_rules"] == [5]
    assert preview["inference"]["possible"] == [1, 5]
    r = Record.decode(raw)
    assert Feed.read(r).learner.rules.active() == 7
    for args in (["--given", "1x0"], ["--min-step", "217"], [], ["--bits"]):
        assert (
            subprocess.run(
                cmd + args, input=b'{"at":215,"a":1,"b":1,"c":0}\n', capture_output=True, timeout=10
            ).returncode
            == 2
        )
    assert (state / "state").read_bytes() == raw


def test_ordinal_gaps_and_floor_on_new_store(tmp_path):
    f = Feed("bits")
    for t in (0, 1, 2, 4, 5, 6):
        window = Window(f)
        line = {"at": t, **{f.channels[i]: i % 2 for i in SITES if window.plan.mask >> i & 1}}
        row = window.append(line)
        assert row is not None and window.gap == (t in (0, 4))
        f.learner.receive(row, gap=window.gap)
        f.through = t
        with pytest.raises(ValueError):
            Window(f).append(line)
    root = tmp_path / "unmade"
    cmd = [sys.executable, "-m", "tfcd.joint_stream", "--store", str(root)]
    for flag in (["--min-step", "1"], ["--status"], ["--given", "???"]):
        assert subprocess.run(cmd + flag, input=b"", capture_output=True).returncode == 2
        assert not root.exists()
