"""Paired stopping rules, replay and multi-turn regression checks."""

import pytest

chess = pytest.importorskip("chess")
d = pytest.importorskip("benchmarks.tcfd.depth14")
v = pytest.importorskip("benchmarks.tcfd.depthview14")
c = pytest.importorskip("benchmarks.tcfd.credit14")


def mock_series(w, a):
    def arm(strata):
        rows = []
        for depth, hits in zip((1, 3, 5, 7), strata, strict=True):
            for i in range(20):
                rows.append(dict(id=len(rows) + 1, depth=depth, fen=str(depth), correct=i < hits))
        return dict(
            correct=sum(strata),
            cases=rows,
            by_depth={
                k: dict(correct=h, total=20) for k, h in zip((1, 3, 5, 7), strata, strict=True)
            },
        )

    return dict(v14=arm(w), agent=arm(a))


def test_paired_thresholds_include_every_stratum():
    perfect = mock_series([20] * 4, [16] * 4)
    assert d.assess([perfect] * 2)["passed"]
    assert d.assess([perfect] * 2) == d.assess([perfect] * 2)
    low = mock_series([20, 20, 20, 13], [10] * 4)
    assert not d.assess([low, perfect])["passed"]
    low = mock_series([15] * 4, [1] * 4)
    assert not d.assess([low, perfect])["passed"]
    loss = mock_series([20, 20, 16, 16], [15, 15, 19, 19])
    assert d.assess([loss] * 2)["deep_lower"] < 0
    with pytest.raises(ValueError):
        d.assess([perfect])
    perfect["agent"]["cases"][0]["id"] = 100
    with pytest.raises(ValueError):
        d.assess([perfect] * 2)


def test_fully_paired_even_at_tie():
    same = mock_series([19] * 4, [19] * 4)
    result = d.assess([same] * 2)
    assert result["passed"] and result["deep_lower"] == 0


def test_immediate_finish_replay_uses_checker():
    board = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    first = d.ladder14.canonical(*d.ladder14.triple_for(board))
    child = board.copy()
    child.push_san("Qg7#")
    last = d.ladder14.canonical(child.king(True), chess.lsb(child.queens), child.king(False))
    table = {(first, True): 1, (last, False): 0}
    assert v.line(board.fen(), 1, table)[-1]["san"] == "Qg7#"
    with pytest.raises(ValueError):
        v.line(board.fen(), 3, table)


def events(line):
    b = chess.Board()
    steps = []
    for san in line.split():
        steps.append(dict(actor="tcfd" if b.turn else "agent"))
        b.push_san(san)
    return c.trace(dict(id=1, moves=steps, tcfd_color="white"), b, [100, 300, 300, 500, 900, 0])


def test_attribution_stops_at_three_and_allows_recovery():
    assert events("e4 d5 exd5 Qxd5") == []
    [loss] = events("e3 d5 Qh5 Nf6 Qxf7+ Kxf7")
    assert loss["channels"] == [4] and loss["loss"] == 800
    assert [x["ply"] for x in loss["window"]] == [5, 3, 1]
    assert [x["weight"] for x in loss["window"]] == [1, 0.5, 0.25]


def test_guard_rejects_neutral_and_harmful_changes():
    def row(a, b):
        return dict(before=dict(risk=a), after=dict(risk=b))

    assert not c._accept([], [])
    assert not c._accept([row(4, 3)], [])
    assert not c._accept([row(4, 4)], [row(1, 0)])
    assert not c._accept([row(4, 0)], [row(0, 1)])
    assert c._accept([row(4, 3)], [row(0, 0)])
