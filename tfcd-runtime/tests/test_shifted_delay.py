"""Test observable classes, including labels revealed only by an extra query after a fault."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_shifted_delay as check
import shifted_delay_eval as source
import shifted_delay_scores as score

CUTS = source.positions()
PACKED = np.packbits(source.flips(CUTS), axis=1, bitorder="little")


def packed(data):
    return np.packbits(data, bitorder="little").tobytes()


@pytest.mark.parametrize("seed", range(32))
def test_equivalence_includes_union_of_faulted_queries(seed):
    rng = np.random.default_rng(seed)
    records = np.zeros((4, 8, 680), np.uint8)
    records[:, 1] = rng.random((4, 680)) < 0.05 * (seed % 6)
    k = int(rng.integers(4096))
    same = source.matches(packed(records), k, PACKED)
    keys = check.intervals(records[:, 1].any(0), CUTS[k])
    assert np.array_equal(np.flatnonzero(same), keys)
    assert same[k] and np.array_equal(source.matches(packed(records), keys[-1], PACKED), same)
    complement = check.label(np.zeros(680, bool), CUTS[k])
    assert np.array_equal(np.packbits(complement, bitorder="little"), PACKED[k])
    assert np.array_equal(CUTS, check.LAYOUT)


@pytest.mark.parametrize("j,width", [(159, 8), (160, 1), (161, 2), (166, 7), (167, 8), (168, 8)])
def test_unforeseen_query_can_split_an_entire_set(j, width):
    t = np.zeros((2, 8, 680), bool)
    t[0, 1, [159, 167]] = True
    assert source.matches(packed(t), 0, PACKED).all()
    t[1, 1, j] = True
    equivalent = source.matches(packed(t), 0, PACKED)
    assert equivalent.sum() == width * 512
    assert np.array_equal(np.flatnonzero(equivalent), np.arange(width * 512))


def scalar(found, truth, cuts):
    times = []
    dips = []
    for a, b in zip(cuts, [*cuts[1:], 680], strict=True):
        right = found[a:b] == truth[a:b]
        ok = np.convolve(right.astype(int), np.ones(20, int), "valid") >= 19
        ii = np.flatnonzero(ok)
        times.append(20 + int(ii[0]) if len(ii) else 0)
        dips.append(len(ii) > 0 and ii[0] < 43 and not ok[ii[0] : 43].all())
    return times, dips


@pytest.mark.parametrize("seed", range(18))
def test_windows_equal_literal_per_switch_scores(seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(2, size=680, dtype=np.uint8)
    layouts = CUTS[rng.choice(len(CUTS), size=9, replace=False)]
    act = np.concatenate([base ^ source.flips(layouts), rng.integers(2, size=(3, 680), dtype=np.uint8)])
    act ^= rng.random(act.shape) < seed / 100
    t, d = score.windows(act, base, layouts)
    tt, dd = check.recover(act, base, layouts)
    assert np.array_equal(t, tt.transpose(2, 0, 1))
    assert np.array_equal(d, dd.transpose(2, 0, 1))
    for i, cuts in enumerate(layouts):
        truth = check.label(base.astype(bool), cuts)
        for j, row in enumerate(act):
            a, b = scalar(row, truth, cuts)
            assert a == t[j, i].tolist() and b == d[j, i].tolist()


def test_same_action_does_not_imply_same_delay():
    origin = np.zeros(680, np.uint8)
    two = CUTS[[0, 7 * 512]]
    action = source.flips(two[1:])
    when, _ = score.windows(action, origin, two)
    assert when[0, :, 0].tolist() == [26, 20]
    assert np.all(when[0, :, 1:] == 20)


@pytest.mark.parametrize("mode", source.RULES)
def test_no_vote_surcharge_before_conflict_is_known(mode):
    block = np.zeros((3, 8, 680), np.uint8)
    block[:, 1] = 1
    extra = int(mode in ("wait", "alert"))
    assert score.prices(
        block[:, 1].sum(1)[:, None], mode, np.array([671, 675, 676])
    ).ravel().tolist() == [
        1360 + extra,
        1360 + extra,
        1360,
    ]


def test_failure_reasons_and_first_position_are_kept_separate():
    bundle = score.new_phase()
    row = bundle["ignore"]
    dt = np.full((3, 2, 4), 23)
    dt[1, :, 1] = [43, 41]
    dt[2, 0, 2] = 0
    score.collect(
        row,
        2,
        np.array([4, 19]),
        np.array([2, 4, 90]),
        dt,
        np.zeros_like(dt, bool),
        np.array([679, 680, 680]),
        np.array([400, 400, 601]),
        200,
        680,
    )
    out = score.report(bundle)["ignore"]
    assert not out["pass"]
    assert out["examples"]["first"][:3] == [202, 4, 2]
    assert out["examples"]["slow"][:3] == [202, 4, 90]
    assert out["totals"]["over"] == out["totals"]["lower"] == 2
    assert out["totals"]["bad"] == 5
    assert out["totals"]["vulnerable"] == 2 and out["totals"]["none"] == 1


def exercise_patch(canonical=False):
    keys = np.array([0, 288] if canonical else [0, 512, 1024, 1536, 2048, 3584])
    base = np.zeros((3, 8, 680), np.uint8)
    src = np.zeros(680, np.uint8)
    base[:, 1, 159] = 1
    if canonical:
        base[1, 1, 297] = 1
    else:
        base[1, 1, 160] = 1
        base[2, 1, 165] = 1

    def one(j, k):
        row = base[j].copy()
        if not canonical and j == 1:
            row[1, 162] = 1
        observed = source.flips(CUTS[k : k + 1])[0] & row[1]
        row[2, 400 : 400 + int(observed.sum()) + 1] = 1
        row[0, 300:600] = 1
        return packed(row)

    data = packed(base)
    blob, total = source.variants(data, keys, source.cut_code(source.flips(CUTS)), one)
    assert total == (1 if canonical else 3)
    truth = packed(base[:1]) + one(1, 288) + packed(base[2:]) if canonical else None
    return keys, base, blob, truth, src, one


def parse_patch(keys, base, blob, truth):
    stamp = hashlib.sha256()
    items = score.read_variants(io.BytesIO(blob), stamp, keys, CUTS, packed(base), truth)
    assert stamp.digest() == hashlib.sha256(blob).digest()
    return items


@pytest.mark.parametrize("canonical", [False, True])
def test_visible_change_only_after_error(canonical):
    keys, base, blob, truth, src, one = exercise_patch(canonical)
    updates = parse_patch(keys, base, blob, truth)
    time, lost, hold, count = score.apply_changes(base, src, src, CUTS[keys], updates)
    codes = source.cut_code(source.flips(CUTS))
    for col, k in enumerate(keys):
        for j in range(len(base)):
            row = base[j]
            if (codes[k] ^ codes[0]) & source.query_codes(packed(row))[0]:
                row = np.unpackbits(np.frombuffer(one(j, k), "u1"), bitorder="little").reshape(8, 680)
            want, slips = scalar(row[0], check.label(src.astype(bool), CUTS[k]), CUTS[k])
            assert np.array_equal(time[j, col], want) and np.array_equal(lost[j, col], slips)
            assert hold[j, col] == int((row[2] == 0).sum())
            assert count[j, col] == int(row[1].sum())


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "incomplete variants"),
        ("truncated", "truncated extra records"),
        ("count", "short split count"),
        ("repeat", "variant index"),
        ("replaced", "variant overlap"),
        ("reference", "different canonical replay"),
        ("not-clean", "clean coverage"),
    ],
)
def test_changed_visibility_cannot_be_silently_merged(fault, reason):
    keys, base, blob, truth, _, _ = exercise_patch(fault == "reference")
    start = source.COUNT_FIELD.size
    width = source.PATCH.size + source.BYTES
    if fault == "missing":
        blob = source.COUNT_FIELD.pack(0)
    elif fault == "truncated":
        blob = blob[:-1]
    elif fault == "count":
        blob = blob[: start - 1]
    elif fault == "repeat":
        blob = blob[: start + width] + blob[start : start + width] + blob[start + width * 2 :]
    elif fault == "replaced":
        blob = blob[: start + source.PATCH.size] + bytes(source.BYTES) + blob[start + width :]
    elif fault == "reference":
        truth = packed(base)
    elif fault == "not-clean":
        base[0, 1, 160] = 1
    with pytest.raises(RuntimeError, match=reason):
        parse_patch(keys, base, blob, truth)


def test_all_founders_and_phases_in_record():
    report = json.loads((score.ROOT / "research/evidence/shifted-delay.json").read_bytes())
    assert report["protocol"] == source.PLAN and report["inputs"]["parent"] == source.PARENT
    assert len(report["inputs"]["families"]) == 80 and len(report["panels"]) == 4
    assert sum(v[2] for v in report["inputs"]["families"]) == sum(
        row["totals"]["paths"] for panel in report["panels"] for row in panel.values()
    )
    for phase in report["panels"]:
        assert phase["clean"]["totals"]["paths"] == 20 * 4096
        for rule in source.RULES:
            row = phase[rule]
            assert row["pass"] == bool(phase["clean"]["failed_layouts"] == row["failed_layouts"] == 0)
            assert row["totals"]["paths"] == phase["clean"]["totals"]["tickets"] // 2
            assert row["totals"]["vulnerable"] <= row["totals"]["misses"]


def test_reported_timeout_sets_and_neighboring_relapses(tmp_path):
    """Same bad vote, a one-step move can change a relapse into a late first recovery."""
    records = json.loads((score.ROOT / "research/evidence/shifted-delay.json").read_bytes())
    for phase, first in ((0, 165), (2, 167)):
        expected = hashlib.sha256((CUTS[:, 0] == first).astype("u1").tobytes()).hexdigest()
        for rule in ("ignore", "drop"):
            case = records["panels"][phase][rule]
            assert case["signature"] == expected and case["failed_layouts"] == 512
            assert case["totals"]["slips"] == (2048 if phase == 0 else 0)
    exe = source.partial_program(source.build(tmp_path, "native"))
    models, x, y = score.fixture()
    for phase, i, j, first, delay, slip in [
        *((0, 19, 172, t, 189 - t, True) for t in range(161, 165)),
        (0, 19, 172, 165, 43, False),
        (2, 12, 174, 167, 50, False),
    ]:
        h = (i + 10) % 20
        cuts = np.asarray([[first, 296, 416, 560]])
        base = np.argmax(x[i, :, :2], axis=1).astype("u1")
        target = base ^ source.flips(cuts)[0]
        data = b"".join(
            a.tobytes()
            for a in (models[i], x[i], target.astype("<u8"), x[h], y[h], source.mask("delayed", phase, i))
        )
        for mode in ("ignore", "drop", "wait", "alert"):
            single = subprocess.check_output([exe, str(j), str(source.RULES.index(mode))], input=data)
            trace = np.unpackbits(np.frombuffer(single, "u1"), bitorder="little").reshape(8, 680)
            assert trace[1, j]
            found, dips = check.recover(trace[:1], base, cuts)
            if mode in ("ignore", "drop"):
                assert found[0, 0, 0] == delay and bool(dips[0, 0, 0]) == slip
            else:
                assert np.all((found > 0) & (found <= 42)) and not dips.any()
