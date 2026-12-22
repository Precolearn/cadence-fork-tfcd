import json
import subprocess
import sys

import numpy as np
import pytest

from tfcd.field import CHANNELS, Lexicon, encode
from tfcd.grounding import describe
from tfcd.journal import initialize, journal
from tfcd.watch import Watch, recent

UP = (0, 0, 9.80665)
DOWN = (0, 0, -9.80665)


def sample(i, v):
    return dict(at_ns=i * 40_000_000, **{k: list(v) for k in CHANNELS})


def create(path):
    initialize(path)
    with journal(path) as disk:
        book = Lexicon()
        for name, vector in zip(("抬高", "垂下"), (UP, DOWN), strict=True):
            point = encode(describe(np.tile(vector, (125, 1)), native=True))
            book.teach(name, np.stack([point] * 3))
            np.testing.assert_allclose(
                recent(np.tile(vector, (25, 3, 1))), np.stack([point[:12]] * 3), atol=1e-6
            )
        disk.publish(book.lessons, book.pack())
        return disk.current.digest


def test_changed_posture_debounce_dense_equality_and_gaps(tmp_path):
    path = tmp_path / "sensors"
    signature = create(path)
    with journal(path) as disk:
        a, b = Watch(disk), Watch(disk, dense=True)
        events = []
        for i in range(25 * 40):
            v = DOWN if 25 * 12 <= i < 25 * 24 else UP
            x = a.accept(sample(i, v))
            y = b.accept(sample(i, v))
            if not x:
                assert not y
                continue
            assert x["clip"] == i // 25 + 1 and x["sha256"] == signature
            assert all(x[k] == y[k] for k in ("agreement", "stable", "candidate", "short"))
            events.append(x)
        triggers = [(e["clip"], e["stable"]) for e in events if e["stable"]]
        assert triggers == [(6, "抬高"), (18, "垂下"), (30, "抬高")]
        assert [e["feature_calls"] for e in events[:12]] == [0] * 4 + [3, 3] + [0] * 6
        assert a.accept(sample(1015, UP))["event"] == "gap"
        for i in range(1016, 1015 + 150):
            msg = a.accept(sample(i, UP))
            if msg and i < 1015 + 149:
                assert msg["stable"] is None
        assert msg["stable"] == "抬高"
        with pytest.raises(ValueError):
            a.accept(sample(i, DOWN))
        assert disk.current.digest == signature


def test_watch_cli_is_read_only_and_requires_a_book(tmp_path):
    path = tmp_path / "sensors"
    cmd = [sys.executable, "-m", "tfcd.field_stream", "--triple", "--store", str(path), "--watch"]
    check = subprocess.run(cmd, text=True, input="", capture_output=True, timeout=20)
    assert check.returncode and not path.exists()
    signature = create(path)
    frames = [sample(i, UP) for i in range(125)]
    frames += [{"word": "不能改名", "answer": "bogus"}]
    frames.extend(sample(i, UP) for i in range(125, 275))
    result = subprocess.run(
        cmd,
        text=True,
        input="".join(json.dumps(row) + "\n" for row in frames),
        capture_output=True,
        timeout=20,
        check=True,
    )
    messages = [json.loads(s) for s in result.stdout.splitlines()]
    assert messages[5]["event"] == "invalid"
    assert all(not r.get("stable") for r in messages[:-1])
    assert messages[-1]["stable"] == "抬高" and messages[-1]["clip"] == 11
    assert not any(r["physical_authority"] for r in messages)
    with journal(path) as disk:
        assert disk.current.digest == signature


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -157, 157])
def test_no_invalid_projection(value):
    with pytest.raises(ValueError):
        recent(np.full((25, 3, 3), value))
