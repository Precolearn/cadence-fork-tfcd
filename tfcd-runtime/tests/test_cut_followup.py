"""Check locked representatives, first-failure gating and request-specific reuse."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import io
import struct

from check_cut_cache import frame
from check_followup_immediate import representatives
from cut_followup_eval import select
from cut_followup_scores import grade, result
from cut_shift_cache import bits, expand, reconstruct
from independent_cuts_eval import flips, positions


@pytest.mark.parametrize(
    "lo,hi", [(0.0, 1.0), (-1.0, 3.0), (0.0, 5e-324), (1.0000000000000002, 1.0000000000000004)]
)
def test_representable_midpoint_and_preserved_order(lo, hi):
    old = {f"{m}/{v}": [] for m in [250, 254] for v in ["vote_low", "fast_high", "gap_low"]}
    old["250/fast_high"] = [[lo, hi]]
    old["254/gap_low"] = [[-3.0, -2.0], [2.0, 3.0]]
    picked = select(dict(surviving=old))
    assert picked == representatives(old)
    assert list(picked) == ["fast5-0", "gap7-0", "gap7-1"]
    assert lo <= picked["fast5-0"][3] < hi


@pytest.mark.parametrize("penalty", ["fixed", "reversing", "normal", "delay", "none"])
@pytest.mark.parametrize("idx", [0, 199, 200, 263])
def test_eligibility_is_separate_per_world_and_order(penalty, idx):
    views = {world: [[90, 100, 110, 90, 1, 2] for _ in range(264)] for world in ("fixed", "reversing")}
    if penalty in views:
        views[penalty][idx][3] = 89
    base = [dict(normal=[0] * 4 + [680])]
    paths = [
        dict(
            normal=[0] * 4 + [680 - int(penalty == "normal")],
            stages=[0, 0, 0, int(penalty == "delay")],
            paths=3,
        )
    ]
    report = grade(views, 0, paths, base)
    assert report["eligible"] == (penalty == "none")
    if penalty in views:
        assert report["comparisons"]["history" if idx < 200 else "held"][penalty]["K48"][:3] == [
            -1,
            -1,
            1,
        ]


def test_extra_challenge_disallowed(tmp_path):
    (tmp_path / "x.gz").touch()
    with pytest.raises(RuntimeError, match="ineligible"):
        result(tmp_path, dict(graded={"x": {"eligible": False}}), False)


def artificial(extra=()):
    buf = bytearray(850)
    for j in [*range(218), *extra]:
        buf[85 + j // 8] |= 1 << (j % 8)
    return bytes(buf)


def test_each_dispute_has_a_distinct_request_history():
    codes = list(map(bits, flips(positions())))
    buf = io.BytesIO()
    cache = []
    expected = []
    for layout in range(4):

        def generate(need, sites, layout=layout):
            rows = []
            for j in need:
                t = sites[j]
                extra = [560 + t] if t in (0, 1) else []
                v = bytearray(artificial(extra))
                if extra:
                    v[0] = (codes[layout] >> extra[0]) & 1
                rows.append(bytes(v))
            return rows

        raw, computed = reconstruct(cache, layout, codes, buf, generate)
        assert computed == [219, 1, 1, 0][layout]
        expected.append((raw, computed))
    buf.seek(0)
    state = {}
    for layout in range(4):
        assert frame(buf, state, layout) == expected[layout]
    assert buf.read() == b""
    buf.seek(0)
    recycled = []
    for layout in range(4):
        assert reconstruct(recycled, layout, codes, buf, None) == expected[layout]


@pytest.mark.parametrize(
    "payload",
    [b"", b"00", b"\xff\xff", b"\xff\xff" + bytes(850), b"\xff\xff" + artificial() + bytes(850)],
)
def test_malformed_records_are_rejected(payload):
    with pytest.raises(ValueError):
        frame(io.BytesIO(payload), {}, 0)


def test_disagreement_patch_tag_is_checked():
    sample = artificial()
    buf = io.BytesIO(b"\xff\xff" + sample * 219 + struct.pack("<H", 1))
    states = {}
    frame(buf, states, 0)
    with pytest.raises(ValueError, match="branch count"):
        frame(buf, states, 1)


def test_no_unneeded_batches_spawned():
    assert expand(None, None, None, [], [], 3) == []
