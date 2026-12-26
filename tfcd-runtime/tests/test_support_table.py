"""Reject changed training data, verify the sealed decision table and exhaust all masks."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import shutil
import subprocess
from itertools import product

import check_support_table as audit
import support_table_scores as scores
import support_table_select as select
from support_table_eval import SEEDS, STARTS, boundaries, generate


def make(items):
    row = np.zeros((5, 620), "u1")
    for t, (sign, tag) in enumerate(items):
        row[:, t] = [1, 0, tag % 2, tag // 2, sign > 0]
    return row


def reference(items, k):
    up = best = 0
    active = False
    paid = used = 0
    for v, tag in items:
        if active and paid >= 0 and ((k % 16 if paid else k // 16) & (1 << tag)):
            paid += v
            used += 1
        up += v
        if active:
            best = max(best, up)
            if best - up >= 2:
                active = False
                best = up
        else:
            best = min(best, up)
            if up - best >= 2:
                active = True
                best = up
    return [paid, used]


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_short_walks_against_extrema(n):
    cases = [[(v, t % 4) for t, v in enumerate(item)] for item in product((-1, 1), repeat=n)]
    rows = audit.walk(np.stack([make(x) for x in cases]))
    for i, x in enumerate(cases):
        assert rows[i].tolist() == [reference(x, k) for k in range(256)]


@pytest.mark.parametrize("idx", [0, 134, 136, 143, 175, 204, 207, 255])
def test_nonconsecutive_tags(idx):
    rng = np.random.default_rng([idx, 40])
    items = [(int(rng.choice([-1, 1])), int(rng.integers(4))) for _ in range(620)]
    assert audit.walk(make(items)[None])[0, idx].tolist() == reference(items, idx)


def test_transition_on_next_disagreement_only():
    items = [(1, 3), (1, 3), (1, 3), (1, 3), (1, 2), (-1, 1), (-1, 3)]
    assert audit.walk(make(items)[None])[0, 134].tolist() == [1, 3]
    assert reference(items, 255) == [1, 5]


def test_no_reopening_after_first_unfunded_miss():
    items = [(1, 3), (1, 3), (-1, 3)] + [(1, 3)] * 617
    assert reference(items, 134) == [-1, 1]
    assert audit.walk(make(items)[None])[0, 134].tolist() == [-1, 1]


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("gcc"), reason="native control built on Linux"
)
def test_native_matches_all_masks_at_every_prefix(tmp_path):
    exe = select.build(tmp_path)
    rng = np.random.default_rng(9126)
    x = rng.integers(0, 2, (40, 5, 680), dtype="u1")
    for j in range(40):
        x[j, :, 60 + j :] = 0
    raw = np.packbits(x, axis=-1, bitorder="little").tobytes()
    assert np.array_equal(select.play(exe, raw).reshape(40, 256, 2), audit.walk(x[..., 60:]))
    assert subprocess.run([exe], input=raw[:424], stdout=subprocess.PIPE).returncode != 0
    bad = bytearray(raw)
    bad[0] ^= 127
    assert np.array_equal(select.play(exe, raw), select.play(exe, bytes(bad)))


@pytest.mark.parametrize("size", [0, 1, 16999, 17001])
def test_refuse_partial_group(size):
    with pytest.raises(RuntimeError, match="group size"):
        select.play(None, bytes(size))


def test_ranking_order():
    data = np.array([[[1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 0, 2]], [[4, 4, 4, 4, 9, 1], [2, 1, 2, 2, 9, 1]]])
    mask = np.ones(6, bool)
    count = np.array([8, 1, 2, 2, 0, 0])
    world = data.sum(0)
    for want in (2, 3, 0, 1, 5, 4):
        got, _ = select.rank(data, world, count, mask)
        assert got == want
        mask[got] = False
    with pytest.raises(RuntimeError, match="no active"):
        select.rank(data, world, count, mask)


@pytest.mark.parametrize("delta,issued,ok", [(1, 1, True), (0, 2, False), (-1, 1, False), (0, 0, False)])
def test_floor_alone_is_insufficient(delta, issued, ok):
    r = np.zeros((2, 20, 256, 2), int)
    r[:, 0, 134, :] = [delta, issued]
    h = np.array([4, 0])
    b, good = scores.summary([1, 2], r, h, 134)
    assert b["passed"] == good[134] == ok
    assert b["no_worse_H"] is False
    assert b == audit.report([1, 2], r, h, 134)[0]


@pytest.mark.parametrize("serial", [STARTS[0], STARTS[255] + 19, STARTS[256], STARTS[-1] + 19])
def test_new_cuts(serial):
    g = np.random.default_rng([serial, 9126])
    assert list(boundaries(serial)) == [g.integers(k, k + 80) for k in [100, 240, 380, 520]]
    assert len(set(STARTS + SEEDS)) == 2056


def test_refuse_edited_choice_before_reading_holdout(tmp_path):
    draft = tmp_path / "choice"
    draft.write_text('{"candidate": 134}')
    with pytest.raises(RuntimeError, match="locked"):
        generate(draft, None, tmp_path / "never", 1)
    assert not (tmp_path / "never").exists()
    with pytest.raises(RuntimeError, match="selection"):
        scores.score(None, None, draft, None)
