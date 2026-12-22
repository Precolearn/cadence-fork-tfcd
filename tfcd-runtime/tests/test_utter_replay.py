from pathlib import Path

import pytest

from tfcd import intervention


def test_nibbles_are_isolated_and_incomplete_replay_fails(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import utter_replay as replay

    initial = intervention._FRESH
    with replay.stream(bytes([10, 7])) as tape:
        assert intervention._FRESH() == 10
        assert intervention._FRESH() == 7
        assert intervention._FRESH() == 16
        assert bytes(tape) == bytes([10, 7])
    assert intervention._FRESH is initial
    with pytest.raises(ValueError, match="unconsumed"), replay.stream(b"\x00\x01"):
        assert intervention._FRESH() == 0
    assert intervention._FRESH is initial
    for invalid in (b"", b"\x10", b"\xff"):
        with pytest.raises(ValueError, match="invalid simulation"), replay.stream(invalid):
            pytest.fail("malformed replay accepted")
    assert intervention._FRESH is initial


def test_replay_matches_actions_and_memory(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import utter_replay as replay

    initial = intervention._FRESH
    with replay.stream() as draw:
        first, state = replay.u.fresh(600, replay.u.SIGNS, None)
    with replay.stream(bytes(draw)):
        again, last = replay.u.fresh(600, replay.u.SIGNS, None)
    assert first == again and state == last
    replay.inspect(first)
    first["trace"][1][2]["observed"] = "錯誤"
    with pytest.raises(ValueError, match="invalid practice"):
        replay.inspect(first)
    with pytest.raises(ValueError, match="invalid reading"), replay.stream(bytes(draw[:-1])):
        replay.u.fresh(600, replay.u.SIGNS, None)
    assert intervention._FRESH is initial
