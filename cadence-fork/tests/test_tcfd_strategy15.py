"""Does not require tournament data, a judge or an engine."""

import json
from pathlib import Path

import numpy as np
import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import learn15

    return learn15


@pytest.fixture
def examples():
    b = chess.Board()
    paths = []
    for m in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]:
        paths.append((b.fen(), m))
        b.push_uci(m)
    return [("won", paths)]


def test_exclusions_are_orbit_wide(lib, examples):
    b = chess.Board()
    blocked = {lib.key(b.mirror())}
    assert lib.key(b.transform(chess.flip_horizontal)) in blocked
    x, y, stats = lib.examples(examples * 2, blocked, 21)
    assert stats == dict(won=4)
    assert x.shape == (32, 29)
    assert y.tolist() == [1, 0] * 16
    assert np.isfinite(x).all()
    assert np.array_equal(x, lib.examples(examples, blocked, 21)[0])


def test_half_budget_and_readonly_learning(lib, tmp_path, examples):
    receipt = lib.fit(examples, set(), tmp_path, 15)
    assert receipt["model"] == lib.digest(tmp_path / "path.npz")
    strategy = lib.strategy15
    p = strategy.Player(tmp_path)
    assert p.budget == 1619 == lib.strategy14.BUDGET // 2
    with pytest.raises(ValueError):
        strategy.Player(tmp_path, budget=1620)
    b = chess.Board()
    snapshot = b.fen()
    before = p.reader.save(tmp_path / "before")
    for limit in [1, 20, 39, 40, 500, 4000]:
        chosen = p.choose(b, budget=limit)
        assert chosen in b.legal_moves and b.fen() == snapshot
        assert p.last["leaves"] <= min(limit, 1619)
        assert p.last["reads"] == (20 if limit >= 40 else 0)
        assert p.last["leaves"] >= p.last["reads"] + min(limit, 20)
    assert chosen == p.choose(b)
    after = p.reader.save(tmp_path / "after")
    with np.load(before) as a, np.load(after) as z:
        assert set(a.files) == set(z.files)
        for k in a:
            np.testing.assert_array_equal(a[k], z[k])
    json.dumps(p.last, allow_nan=False)


def test_disabled_does_not_read_model(lib, tmp_path):
    p = lib.strategy15.Player(tmp_path, learn=False)
    b = chess.Board()
    assert p.choose(b, budget=64) in b.legal_moves and p.last["reads"] == 0
    with pytest.raises(ValueError):
        p.choose(b, budget=0)


def test_final_symmetry_key(lib):
    b = chess.Board("7k/8/1Q6/8/4K3/8/8/8 w - - 0 1")
    key = lib.strategy15.symmetric_key
    for f in [
        chess.flip_vertical,
        chess.flip_diagonal,
        chess.flip_horizontal,
        chess.flip_anti_diagonal,
    ]:
        assert key(b) == key(b.transform(f)) == key(b.mirror())
    other = b.copy()
    other.set_piece_at(chess.B6, chess.Piece(chess.ROOK, True))
    assert key(other) != key(b)
    other = b.copy()
    other.turn = False
    assert key(other) != key(b)


def test_directional_states_bypass_fold(lib, tmp_path, monkeypatch):
    p = lib.strategy15.Player(tmp_path, learn=False)
    monkeypatch.setattr(lib.strategy15, "symmetric_key", lambda b: pytest.fail("cannot fold"))
    for b in [chess.Board(), chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")]:
        p.path, p.proofs, p.failed = {}, {}, set()
        p.limit = p.proof_limit = 200
        p.leaves = p.reuse = p.nodes = 0
        p._force(b, 1)
        assert not p.failed


def test_witness_is_replayed_and_invalid_certificate_rejected(lib):
    b = chess.Board("7k/4Q3/6K1/8/8/8/8/8 w - - 0 1")
    p = lib.strategy15.Player(None, learn=False)
    move = p.choose(b)
    assert p.last["leaves"] == 0 and p.last["reason"] == "terminal"
    key = b._transposition_key(), 1
    assert list(lib.trace(b, 1, {key: move})) == [(b.fen(), move.uci())]
    with pytest.raises(ValueError):
        list(lib.trace(b, 1, {key: None}))
    with pytest.raises(ValueError):
        list(lib.trace(b, 1, {key: chess.Move.from_uci("e7e5")}))


def test_paired_comparison_checks_alignment(lib):
    from benchmarks.tcfd import depth15

    old = [dict(id=i, fen=str(i), correct=True, depth=7) for i in range(20)]
    group = dict(v14=dict(cases=old), v15=dict(cases=[dict(r) for r in old]))
    assert depth15.paired([group], [7])["noninferior"]
    group["v15"]["cases"][2]["correct"] = False
    result = depth15.paired([group], [7])
    assert result["losses"] == 1 and not result["noninferior"]
    group["v15"]["cases"].reverse()
    with pytest.raises(ValueError, match="unpaired"):
        depth15.paired([group], [7])


@pytest.mark.parametrize(
    "improves,lost,effort,accepted",
    [
        (True, False, 105, True),
        (True, True, 95, False),
        (False, False, 100, False),
        (True, False, 106, False),
    ],
)
def test_consolidation_needs_all_checks(lib, improves, lost, effort, accepted):
    from benchmarks.tcfd.consolidate15 import decide

    original = [dict(correct=True, leaves=100)]
    candidate = [dict(correct=not lost, leaves=effort)]
    gate = decide(original, candidate, [0.2, 0.3 if improves else 0.2])
    assert gate["accepted"] is accepted
    assert gate["selected"] == ("candidate" if accepted else "arena/model")


def test_consolidation_refuses_active_tournament(lib, tmp_path):
    from benchmarks.tcfd.consolidate15 import demonstrations

    (tmp_path / "status.json").write_text('{"state":"waiting"}')
    with pytest.raises(ValueError, match="final"):
        demonstrations(tmp_path)
