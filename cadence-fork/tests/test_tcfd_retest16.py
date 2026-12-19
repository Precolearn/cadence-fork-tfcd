import pytest

from benchmarks.tcfd import retest16


def test_sample_unaffected_by_outcomes():
    rows = [dict(game=i, fen=f"{i}{j} b - - 0 1") for i in retest16.arena16.IDS for j in "abc"]
    picked = retest16.select(rows)
    assert len({r["fen"] for r in picked}) == 60
    assert all(sum(r["game"] == i for r in picked) == 2 for i in retest16.arena16.IDS)
    assert picked == retest16.select(rows)
    with pytest.raises(ValueError):
        retest16.select(rows[:-2])


def test_retest_distinguishes_repair_from_retention():
    a = dict(uci="a", success=True, major=False)
    b = dict(uci="b", success=True, major=False)
    c = dict(uci="c", success=False, major=True)
    d = dict(uci="d", success=False, major=False)
    counts = retest16.summary([(a, a), (a, b), (c, c), (c, a), (d, d)])
    assert counts == dict(
        memory=[2, 5], retained=[1, 2], repaired=[1, 3], repeated=[1, 2], success=[3, 5]
    )


def test_invalid_replies_no_partial_write(tmp_path):
    cases = [dict(fen="x", prefix=[])] * 2
    for reply in ["1=e2e4", "1=e2e4 1=d2d4", "1=e2e5 2=e2e4", "0=e2e4 2=e2e4"]:
        with pytest.raises(ValueError):
            retest16.submit(tmp_path, cases, reply)
    retest16.submit(tmp_path, cases, "2=d2d4 1=e2e4")
    assert retest16.read(tmp_path / "recall.json")["moves"] == ["e2e4", "d2d4"]
