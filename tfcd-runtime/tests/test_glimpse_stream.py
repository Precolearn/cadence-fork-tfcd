import json

import pytest

from tfcd.glimpse_stream import Listener, load, main
from tfcd.journal import journal
from tfcd.motion_data import foundation
from tfcd.motion_stream import start
from tfcd.scout import Reader


def sample(i):
    return dict(at_ns=40000000 * i, torso=[9.8, 0, 0], arm=[0, -9.8, 0], leg=[0, 9.8, 0])


def test_change_and_invalid_sample():
    s = Listener(Reader.build(foundation()), changes=True)
    lines = [s.accept(sample(i)) for i in range(125)]
    assert [i for i, r in enumerate(lines) if r] == [49]
    assert lines[49]["consecutive"] == 2
    with pytest.raises(ValueError):
        s.accept({**sample(125), "label": "滲漏"})
    assert s.accept(sample(126))["event"] == "gap"
    out = [s.accept(sample(i)) for i in range(127, 176)]
    assert out[-1]["guess"] == lines[49]["guess"] and not any(out[:-1])


def test_snapshot_only(tmp_path, monkeypatch, capsys):
    import io
    import sys

    path = tmp_path / "local"
    reader = Reader.build(foundation())
    start(path, reader)
    model, version, reminders = load(path, False)
    assert model == reader and not reminders
    payload = b"".join((json.dumps(sample(i)) + "\n").encode() for i in range(75))
    results = []
    for extra in ([], ["--dense"]):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(payload)))
        monkeypatch.setattr(sys, "argv", ["tfcd-glimpse", "--store", str(path), *extra])
        assert main() == 0
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert all(not v["physical_authority"] for v in events)
        assert events[0]["snapshot"] == version and len(events) == 4
        results.append([e["guess"] for e in events[1:]])
    assert results[0] == results[1]
    with journal(path) as w:
        assert w.current.digest == version
