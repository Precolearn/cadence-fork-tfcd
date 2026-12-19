"""Offline controller, correction and guard tests with no judge or online opponent."""

import json

import numpy as np
import pytest

chess = pytest.importorskip("chess")
s = pytest.importorskip("benchmarks.tcfd.strategy13")


def play(san):
    game = chess.Board()
    for word in san.split():
        game.push_san(word)
    return game


@pytest.mark.parametrize(
    "counts", [[0] * 5, [False] * 6, [1.5] * 6, [-1] * 6, ["0"] * 6, [1000001] * 6]
)
def test_memory_is_bounded_and_typed(counts):
    with pytest.raises(ValueError):
        s.Player(memory=dict(format=s.FORMAT, counts=counts))


def test_sparse_update_is_local_and_saturates():
    mem = s.empty()
    assert not s._weights(mem).any()
    mem["counts"][1] = 1
    weight = s._weights(mem)
    assert list(np.flatnonzero(weight)) == [1]
    mem["counts"][1] += 1
    assert weight[1] < s._weights(mem)[1] < 2 * weight[1]
    with pytest.raises(ValueError):
        s._weights(dict(mem, fen="location"))


def test_dynamic_search_and_tactical_endings(monkeypatch):
    player = s.Player()
    game = chess.Board()
    monkeypatch.setattr(s.base, "_score", lambda brain, rows: np.zeros(len(rows)))
    first = player.choose(game)
    assert first in game.legal_moves and not game.move_stack
    assert player.last["depth"] == 4 and player.last["hits"] == 0
    assert len(player.last["probes"]) == 4 and player.last["leaves"] > 400
    assert json.loads(json.dumps(player.last, allow_nan=False)) == player.last
    assert player.choose(game) == first
    mate = play("f3 e5 g4")
    assert player.choose(mate).uci() == "d8h4"
    assert player.last["depth"] == 2 and not player.last["probes"]
    mate.push_san("Qh4#")
    with pytest.raises(ValueError):
        player.choose(mate)


def test_frozen_cadence_and_recalled_channels():
    game = play("e4 d5 exd5 Qxd5")
    reference = s.base.Player()
    empty = s.Player()
    memory = s.empty()
    memory["counts"][0] = 1
    active = s.Player(memory=memory)
    before = s.base.state(game)
    empty.choose(game)
    assert empty.last["shallow"] == reference.choose(game).uci()
    assert empty.last["hits"] == 0
    active.choose(game)
    assert active.last["hits"] > 0 and s.base.state(game) == before
    assert active.training == empty.training == reference.training


def test_evidence_is_causal_and_guard_excludes_target_positions():
    game = play("e4 d5 exd5 Qxd5 Nc3 Qe5+")
    [(prior, lost)] = list(s._cases(game))
    assert prior.ply() == 2 and lost.tolist() == [1, 0, 0, 0, 0, 0]
    boards = list(s._holdout(21, set()))
    assert [b.ply() for b in boards] == list(range(6, 30, 4))
    exclude = {b.fen() for b in boards}
    assert all(b.fen() not in exclude for b in s._holdout(21, exclude.copy()))
    assert s._risk(play("f3 e5"), chess.Move.from_uci("g2g4")) == 10


def test_gate_demands_gain_and_no_guard_regression_or_new_mate():
    def group(a, b, c):
        return dict(targets=[dict(risk=a), dict(risk=b)], guard=[dict(risk=c)])

    old = group(10, 0.5, 0.5)
    assert s._gate(old, group(9, 0.5, 0.5))
    assert not s._gate(old, group(10, 0.5, 0.5))
    assert not s._gate(old, group(9, 0.5, 0.6))
    assert not s._gate(old, group(0, 10, 0.0))


def test_end_only_and_rollback(monkeypatch):
    memory = s.empty()
    with pytest.raises(ValueError):
        s.learn(chess.Board(), memory=memory)
    for line in ("f3 e5 g4 Qh4#", "e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#", "Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1"):
        state, receipt = s.learn(play(line), memory=memory)
        assert not receipt["accepted"] and state == s.empty()
    loss = play("a4 b5 axb5 a6 bxa6 Nxa6 f3 e5 g4 Qh4#")

    def credit(player, cases):
        return [dict(risk=0.0, leaves=2) for _ in cases]

    monkeypatch.setattr(s, "_evaluate", credit)
    state, receipt = s.learn(loss, memory=memory)
    assert receipt["reason"] == "rollback"
    assert receipt["trial"]["counts"] == [1, 0, 0, 0, 0, 0]
    assert receipt["leaves"] == 28
    assert state == memory == s.empty()
    monkeypatch.setattr(s, "_gate", lambda *_: True)
    state, receipt = s.learn(loss, memory=memory)
    assert state == receipt["trial"] and state != memory == s.empty()
