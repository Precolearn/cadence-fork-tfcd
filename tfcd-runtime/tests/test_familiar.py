import itertools
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tfcd.familiar import HIGH, LOW, RECENT, Discovery, Profiles, distances, profile
from tfcd.journal import initialize, journal
from tfcd.live import Live
from tfcd.notices import Notices


def matrix(n):
    return np.full((5, 36), n, dtype=np.int16)


def learned(**examples):
    return Profiles(
        SimpleNamespace(clips={w: np.vstack([matrix(v) for v in xs]) for w, xs in examples.items()})
    )


def test_five_codes_keep_integer_range_and_scale():
    rng = np.random.default_rng(913)
    for _ in range(40):
        q = rng.integers(-1280, 1281, size=(5, 36), dtype=np.int16)
        columns = list(zip(*q.tolist(), strict=True))
        s = [sum(v) for v in columns]
        spread = [round(sum(abs(5 * x - t) for x in v) / 5) for v, t in zip(columns, s, strict=True)]
        assert profile(q).tolist() == s + spread
    lo, hi = profile(matrix(-1280)), profile(matrix(1280))
    val = int(distances(lo[None], hi[None])[0, 0])
    assert val == 36 * 12800**2 > 2**32
    for bad in (matrix(-1290), matrix(1)[:4], matrix(1).astype(np.int32)):
        with pytest.raises(ValueError):
            profile(bad)
    with pytest.raises(ValueError):
        distances(lo[None], (hi + 1)[None])


def test_match_rejects_ties_rivals_far_inputs_and_does_not_invent():
    same = learned(A=[10], B=[10])
    assert same.match(profile(matrix(10)), "A").reason == "ambiguous"
    m = learned(A=[0, 1, 2], B=[120, 220])
    assert m.radii == (LOW, LOW, LOW, HIGH, HIGH)
    assert m.match(profile(matrix(119)), None).reason == "silent"
    assert m.match(profile(matrix(119)), "A").reason == "different"
    assert m.match(profile(matrix(119)), "B").reason == "supported"
    assert m.match(profile(matrix(61)), "A").reason == "ambiguous"
    assert m.match(profile(matrix(18)), "A").reason == "supported"
    assert m.match(profile(matrix(19)), "A").reason == "distant"
    with pytest.raises(ValueError):
        m.match(profile(matrix(0)), "C")
    lone = learned(A=[0])
    assert lone.match(profile(matrix(16)), "A").reason == "supported"
    assert lone.match(profile(matrix(17)), "A").reason == "distant"


def test_short_summary_handles_negative_halves_and_gaps(tmp_path):
    from fractions import Fraction
    from math import floor

    from tfcd.familiar import partial_profile

    values = np.array(
        [[-1, 0, 1279, -1280], [0, 1, 1280, 0], [2, 4, -1, 8], [-1280, 1280, 5, 4]], dtype=np.int16
    )
    for n in range(2, 5):
        scaled = partial_profile(np.tile(values[:n], (1, 9)))
        for j, row in enumerate(values[:n].T.tolist()):
            mean = Fraction(sum(row), n)
            dev = sum(abs(x - mean) for x in row) / n
            assert scaled[j] == floor(mean * 5 + Fraction(1, 2))
            assert scaled[j + 36] == floor(dev * 5 + Fraction(1, 2))
    for n in (0, 1, 5):
        with pytest.raises(ValueError):
            partial_profile(matrix(0)[:n])
    state = tmp_path / "short"
    initialize(state)
    with journal(state) as owner:
        r = Live(owner, learn=True, short=True)
        token = feed(r, 0, 1250)[-1]["question"]["token"]
        r.accept(dict(answer=token, word="靠右"))
        a, b = feed(r, 1250, 50)
        assert a["observed"] is None and b["observed"] == "靠右"
        assert "2 秒" in r.ask("熟悉嗎")["text"]
        gap, a = feed(r, 1301, 25)
        assert gap["event"] == "gap" and a["observed"] is None
        assert a["familiarity"]["seconds"] == 1
        assert "兩秒" in r.ask("熟悉嗎")["text"]


def test_coverage_asks_about_repeated_unknowns_and_bounds_unnamed_history():
    search = Discovery()
    memory = learned(A=[0])
    current = np.stack([profile(matrix(v)) for v in [0] * 5 + [120] + [210] * 4])
    for i in range(1, 10):
        k, gains = search.choose(memory, current)
        assert k == 6 and gains[k] == 4 * HIGH * min(5, i) and gains[0] == 0
        assert len(search.recent) == min(RECENT, i * 10)
    current.fill(0)
    assert search.recent[-1][0] == 1050
    assert Discovery().choose(memory, current) == (0, [0] * 10)


def frames(offset, n):
    for i in range(offset, offset + n):
        yield dict(at_ns=i * 40_000_000, torso=[7, 0, 0], leg=[7, 0, 0], arm=[7, 0, 0])


def feed(reader, offset, n):
    return [v for frame in frames(offset, n) if (v := reader.accept(frame))]


def test_discovery_and_familiarity_gap_reteach_and_reopen(tmp_path):
    folder = tmp_path / "movement"
    initialize(folder)
    with journal(folder) as owner:
        with pytest.raises(ValueError):
            Live(owner, discover=True)
        r = Live(owner, learn=True, discover=True, familiar=True, incremental=True)
        first = feed(r, 0, 1250)
        q = first[-1]["question"]
        assert q["choice"] == 0 and len(set(q["coverage_gain"])) == 1
        assert first[-1]["familiarity"]["reason"] == "silent"
        r.accept(dict(answer=q["token"], word="右"))
        assert r.ask("熟悉嗎")["source"] is None
        seq = feed(r, 1250, 150)
        assert [v["observed"] for v in seq] == [None] * 4 + ["右"] * 2
        assert seq[-1]["stable"] == "右"
        seq[-1]["familiarity"]["nearest2"] = -100
        assert "平方距離 0" in r.ask("熟悉嗎")["text"]
        after = feed(r, 1401, 25)
        assert after[0]["event"] == "gap" and after[1]["observed"] is None
        assert after[1]["familiarity"]["primary"] == "右"
        digest = r.digest
    with journal(folder) as owner:
        r = Live(owner, familiar=True)
        notices = Notices("cautious")
        events = feed(r, 0, 200)
        assert [notices.apply(e)["notice"] for e in events] == [None] * 7 + ["右"]
        assert digest == r.digest


def test_cli_combination(tmp_path):
    lines = itertools.chain(frames(0, 1250), [{"ask": "熟悉嗎"}])
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.live",
            str(tmp_path / "cli"),
            "--learn",
            "--incremental",
            "--familiar",
            "--discover",
            "--notices",
            "cautious",
        ],
        input="".join(json.dumps(x) + "\n" for x in lines),
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    question, reply = map(json.loads, p.stdout.splitlines()[-2:])
    assert len(question["question"]["coverage_gain"]) == 10 and question["notice"] is None
    assert "不足" in reply["text"] or "沒有足夠" in reply["text"]
