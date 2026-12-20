"""Offline tests for the paired tournament and its automatic rematches."""

import pytest

chess = pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena16")


def test_prepare(tmp_path):
    (tmp_path / "model").mkdir()
    a.prepare(tmp_path)
    assert a.ids(tmp_path) == list(range(1, 31))
    games = a._series(tmp_path)
    assert not list(a._next(games))
    assert len({board.fen() for _, board in games}) == 5
    for i, (data, board) in enumerate(games):
        assert data["slot"] == i + 1 and data["attempt"] == 0
        assert data["tcfd_version"] == (14 + (i % 6) // 2)
        assert data["tcfd_color"] == ("white" if i % 2 == 0 else "black")
        assert board.ply() == data["opening_plies"]
        assert all(row["actor"] == "opening" and row["seconds"] is None for row in data["moves"])
        assert data["result"] == "*" and data["state"] == "ready"
        assert board == games[(i // 6) * 6][1]
    with pytest.raises(ValueError):
        a.prepare(tmp_path)


def _move(board):
    if board.move_stack[0].uci() == "g1f3":
        return board.parse_uci(("g1f3", "g8f6", "f3g1")[board.ply() - 4])
    return board.parse_uci("h5f7")


@pytest.fixture
def scripted(tmp_path, monkeypatch):
    repeat = ("repetition", "g1f3 g8f6 f3g1 f6g8")
    mate = ("mate", "e2e3 e7e5 f1c4 b8c6 d1h5 g8f6")
    # A repeated position becomes claimable in the second round. All versions
    # draw a pair, convert both rematches, then each needs one extra game.
    monkeypatch.setattr(a, "OPENINGS", (repeat, *([mate] * 4)))
    monkeypatch.setattr(a, "EXTRAS", (mate,) * 10)

    class Player:
        def __init__(self, version):
            self.version = version

        def choose(self, board):
            self.last = dict(depth=1, leaves=2, hits=0, learned=int(self.version - 14))
            return _move(board)

    monkeypatch.setattr(a, "_controllers", lambda root: {v: Player(v) for v in (14, 15, 16)})
    monkeypatch.setattr(a.store.grok12, "_exchange", lambda *args: pytest.fail("network"))
    a.prepare(tmp_path)
    return tmp_path


def _play(root, monkeypatch, respond):
    status = a._status

    def publish(root, state, turn, pending=()):
        status(root, state, turn, pending)
        if state == "waiting":
            respond(turn, pending)

    with monkeypatch.context() as m:
        m.setattr(a, "_status", publish)
        a.play(root)


def _answers(root, pending):
    return " ".join(f"{i}={_move(a.load(root / f'game{i}')[1]).uci()}" for i in pending)


def test_earned_draws_generate_new_games_and_playoff(scripted, monkeypatch, capsys):
    rounds = []

    def respond(turn, pending):
        rounds.append(turn)
        capsys.readouterr()
        a.read_turn(scripted, timeout=1)
        out = capsys.readouterr().out
        assert "TCFD" not in out and "learned" not in out and "actor" not in out
        assert out.startswith(f"Round {turn}\n")
        assert a.submit(scripted, turn, _answers(scripted, pending))

    _play(scripted, monkeypatch, respond)
    assert rounds == [1, 2, 3]
    assert a.verify(scripted) == ["1/2-1/2"] * 6 + ["1-0"] * 33
    assert a._batch(scripted)[0] == "over"
    games = a._series(scripted)
    for i in range(6):
        base = games[i][0]
        rematch = next(game for game, _ in games if game["parent"] == base["id"])
        assert base["termination"] == "threefold_repetition"
        assert rematch["phase"] == "rematch" and rematch["parent"] == base["id"]
        assert rematch["slot"] == base["slot"] and rematch["opening"] != base["opening"]
        assert rematch["tcfd_version"] == base["tcfd_version"]
        assert rematch["tcfd_color"] == base["tcfd_color"]
        assert rematch["round"] == base["round"] + 1
    for i in (36, 37, 38):
        d, b = games[i]
        assert d["phase"] == "playoff" and d["tcfd_color"] == "white"
        assert d["slot"] == i - 5 and b.is_checkmate()
        turn = d["moves"][-1]
        assert turn["search"]["learned"] == i - 36
        assert turn["energy"]["cpu_joules"] == turn["joules"]
        assert turn["meter"]["start"]["monotonic_ns"] <= turn["meter"]["stop"]["monotonic_ns"]
    assert not list(a._next(games))


def test_stale_partial_no_resign_and_restart(scripted, monkeypatch, capsys):
    def interrupt(turn, pending):
        assert not a.submit(scripted, turn, "1=resign 2=g1f3 3=0000")
        assert "1 legal:" in capsys.readouterr().out
        assert not a._receipt(scripted, 1, turn).exists()
        assert a._receipt(scripted, 2, turn).exists()
        with pytest.raises(ValueError, match="stale"):
            a.submit(scripted, turn + 1, "1=g8f6")
        assert not a.submit(scripted, turn, "2=g1f3")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _play(scripted, monkeypatch, interrupt)
    assert a._batch(scripted)[0] == "paused"

    def resume(turn, pending):
        if turn == 1:
            assert 2 not in pending
        assert a.submit(scripted, turn, _answers(scripted, pending))

    _play(scripted, monkeypatch, resume)
    assert len(a.verify(scripted)) == 39
    path = a._receipt(scripted, 2, 1)
    a._write(path, dict(a._read(path), uci="d2d4"))
    with pytest.raises(ValueError, match="receipt"):
        a.verify(scripted)


def test_repeated_draws_continue_and_pairing_is_preserved(tmp_path):
    a.prepare(tmp_path)
    games = a._series(tmp_path)
    d = games[2][0]
    for i in range(1, 13):
        d.update(result="1/2-1/2", round=i + 1)
        [spec] = a._next(games)
        old = d
        d = a._identity(30 + i, **spec)
        assert old["opening"] != d["opening"]
        assert d["parent"] == old["id"]
        assert d["slot"] == 3 and d["tcfd_color"] == "white" and d["tcfd_version"] == 15
        games.append((d, None))
    d.update(result="0-1")
    assert not list(a._next(games))


def test_initial_and_auxiliary_openings_are_new_standard_positions():
    from benchmarks.tcfd import arena14, arena15

    def position(line):
        board = chess.Board()
        for uci in line.split():
            board.push_uci(uci)
        assert board.turn and 4 <= board.ply() <= 8
        assert board.outcome(claim_draw=True) is None
        return tuple(board.fen().split()[:4])

    previous = {position(line) for _, line in arena14.OPENINGS + arena15.OPENINGS + arena15.EXTRAS}
    current = [position(line) for _, line in a.OPENINGS + a.EXTRAS]
    assert len(set(current)) == len(current)
    assert previous.isdisjoint(current)


@pytest.mark.parametrize("version", [15, 16])
def test_half_budget_is_checked_before_committing_a_move(scripted, monkeypatch, version):
    players = a._controllers(scripted)
    player = players[version]
    decide = player.choose

    def overrun(board):
        move = decide(board)
        player.last["leaves"] = 1620
        return move

    monkeypatch.setattr(player, "choose", overrun)
    monkeypatch.setattr(a, "_controllers", lambda root: players)
    with pytest.raises(ValueError, match="budget"):
        _play(scripted, monkeypatch, lambda *_: pytest.fail("should pause before submission"))
    target = 3 if version == 15 else 5
    data, board = a.load(scripted / f"game{target}")
    assert data["opening_plies"] == board.ply()
    assert a._batch(scripted)[0] == "paused"
