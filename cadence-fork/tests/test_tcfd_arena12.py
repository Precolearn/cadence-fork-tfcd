"""End-to-end arena checks with scripted players and no network or external engine."""

import json
import shutil
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
a = pytest.importorskip("benchmarks.tcfd.arena12")
MODEL = "grok-test"
LINE = "e2e3 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7".split()


@pytest.fixture(autouse=True)
def match(monkeypatch, tmp_path):
    """Mate in four. Every black API attempt must already be on disk before dispatch."""
    turn = SimpleNamespace(calls=[], failures=[], sleeps=[])

    class Player:
        def __init__(self, seed):
            self.seed = seed

        def choose(self, board):
            assert self.seed == (21 if board.turn else 32)
            self.last = {"leaves": 12}
            return board.parse_uci(LINE[board.ply()])

    def request(board, model, *, correction=False):
        data, committed = a.load(tmp_path / "match.json")
        assert committed == board and committed.move_stack == board.move_stack
        assert board.turn == chess.BLACK and model == MODEL
        assert len(data["requests"]) <= data["cap"]
        call = data["requests"][-1]
        assert call["status"] == "pending" and call["ply"] == board.ply() + 1
        turn.calls.append((call["ply"], correction))
        if turn.failures:
            raise turn.failures.pop(0)
        return board.parse_uci(LINE[board.ply()])

    monkeypatch.setenv("XAI_API_KEY", "private-test-key")
    monkeypatch.delenv("XAI_MODEL", raising=False)
    monkeypatch.setattr(a.grok12.urllib.request, "build_opener", lambda *_: pytest.fail("network"))
    monkeypatch.setattr(a.rules, "Player", Player)
    monkeypatch.setattr(a.grok12, "request_move", request)
    monkeypatch.setattr(a.time, "sleep", turn.sleeps.append)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    return turn


def check_files(folder, data, count):
    game, seed, label = a.rules.resume(folder / "game.pgn")
    stored, board = a.load(folder / "match.json")
    assert stored == data and seed == 21 and label == a.label(data)
    assert board == game and board.move_stack == game.move_stack
    assert [m.uci() for m in game.move_stack] == LINE[:count]
    assert [m["uci"] for m in data["moves"]] == LINE[:count]
    assert "private-test-key" not in json.dumps(stored)
    return board


def test_automatic_match_from_opening_no_duplicate_spending_after_mate(match, tmp_path):
    board = chess.Board()
    board.push_uci(LINE[0])
    opening = tmp_path / "opening.pgn"
    initial = a.rules.pgn(board, black="Manual relay")
    opening.write_text(initial, encoding="utf-8")
    data = a.run(tmp_path, model=MODEL, cap=3, opening=opening)
    assert opening.read_text(encoding="utf-8") == initial
    assert data["state"] == "over"
    assert check_files(tmp_path, data, 7).is_checkmate()
    data = a.run(tmp_path, model=MODEL, cap=3, resume=True)
    assert check_files(tmp_path, data, 7).result() == "1-0"
    assert match.calls == [(2, False), (4, False), (6, False)]


def test_wrong_opening_leaves_no_resumable_game(tmp_path, match):
    board = chess.Board()
    board.push_uci("d2d4")
    opening = tmp_path / "opening.pgn"
    opening.write_text(a.rules.pgn(board), encoding="utf-8")
    with pytest.raises(ValueError):
        a.run(tmp_path, model=MODEL, cap=3, opening=opening)
    assert not match.calls and not (tmp_path / "match.json").exists()


def test_correction_survives_rate_limit_and_resets_after_move(match, tmp_path):
    match.failures.extend([a.grok12.GrokError("invalid"), a.grok12.GrokError("rate", 10)])
    data = a.run(tmp_path, model=MODEL, cap=5)
    assert check_files(tmp_path, data, 7).is_checkmate()
    assert match.calls == [(2, False), (2, True), (2, True), (4, False), (6, False)]
    assert match.sleeps == [2, 10]
    assert [c["status"] for c in data["requests"]] == ["invalid", "rate", "ok", "ok", "ok"]


@pytest.mark.parametrize(
    ("code", "retry", "attempts"),
    [
        ("invalid", None, 3),
        ("rate", 61, 1),
        ("auth", None, 1),
        ("model", None, 1),
        ("denied", None, 1),
        ("server", None, 1),
        ("network", None, 1),
    ],
)
def test_refusal_pauses_without_substitute_or_loss(match, tmp_path, code, retry, attempts):
    match.failures.extend(a.grok12.GrokError(code, retry) for _ in range(4))
    data = a.run(tmp_path, model=MODEL, cap=5)
    assert data["state"] == "paused" and data["reason"] == code
    assert check_files(tmp_path, data, 1).result() == "*"
    assert len(match.calls) == len(data["requests"]) == attempts
    assert all(r["status"] == code for r in data["requests"])


def test_retries_count_towards_the_same_budget_after_restart(match, tmp_path):
    match.failures.append(a.grok12.GrokError("invalid"))
    data = a.run(tmp_path, model=MODEL, cap=1)
    assert data["reason"] == "budget" and not match.sleeps
    check_files(tmp_path, data, 1)
    data = a.run(tmp_path, model=MODEL, cap=2, resume=True)
    assert data["reason"] == "budget" and len(match.calls) == 2
    check_files(tmp_path, data, 3)
    ledger = tmp_path / "match.json"
    original = ledger.read_bytes()
    for options in [
        dict(model=MODEL, cap=4),
        dict(model="grok-other", cap=4, resume=True),
        dict(model=MODEL, cap=1, resume=True),
        dict(model=MODEL, cap=4, resume=True, opening=tmp_path / "game.pgn"),
        dict(resume=True),
    ]:
        with pytest.raises(ValueError):
            a.run(tmp_path, **options)
        assert ledger.read_bytes() == original and len(match.calls) == 2
    data = a.run(tmp_path, model=MODEL, cap=4, resume=True)
    assert len(match.calls) == 4 and check_files(tmp_path, data, 7).is_checkmate()


def test_crash_during_dispatch_never_refunds_a_pending_request(match, tmp_path):
    match.failures.append(SystemExit(9))
    with pytest.raises(SystemExit):
        a.run(tmp_path, model=MODEL, cap=1)
    data, _ = a.load(tmp_path / "match.json")
    assert data["requests"][0]["status"] == "pending"
    data = a.run(tmp_path, model=MODEL, cap=1, resume=True)
    assert data["requests"][0]["status"] == "unknown" and data["reason"] == "budget"
    assert len(match.calls) == 1
    check_files(tmp_path, data, 1)


def test_crash_after_record_before_pgn_republishes_without_replaying_move(
    match, tmp_path, monkeypatch
):
    write = a.write

    def crash(path, content):
        if path.name == "game.pgn" and "1. e3 e5" in content:
            raise SystemExit(8)
        write(path, content)

    with monkeypatch.context() as m:
        m.setattr(a, "write", crash)
        with pytest.raises(SystemExit):
            a.run(tmp_path, model=MODEL, cap=3)
    assert a.rules.resume(tmp_path / "game.pgn")[0].ply() == 1
    assert a.load(tmp_path / "match.json")[1].ply() == 2
    data = a.run(tmp_path, model=MODEL, cap=3, resume=True)
    assert check_files(tmp_path, data, 7).is_checkmate()
    assert match.calls == [(2, False), (4, False), (6, False)]


def test_invalid_request_ledger_cannot_resume(tmp_path, match):
    data = a.run(tmp_path, model=MODEL, cap=1)
    path = tmp_path / "match.json"
    for diff in [
        dict(requests=[]),
        dict(requests=data["requests"] * 2),
        dict(requests=[dict(ply=3, status="ok")]),
        dict(cap=True),
        dict(cap=2, requests=data["requests"] + [dict(ply=4, status="bad")]),
    ]:
        path.write_text(json.dumps({**data, **diff}), encoding="utf-8")
        with pytest.raises(ValueError):
            a.run(tmp_path, model=MODEL, cap=3, resume=True)
    assert len(match.calls) == 1


def test_incomplete_authorization_or_concurrent_writer_never_dispatches(
    tmp_path, match, monkeypatch
):
    for model, cap in [(None, 1), ("bad id", 2), (MODEL, 0), (MODEL, True), (MODEL, 201)]:
        with pytest.raises(ValueError):
            a.run(tmp_path, model=model, cap=cap)
    with a.exclusive(tmp_path), pytest.raises(ValueError):
        a.run(tmp_path, model=MODEL, cap=3)
    for key in ("", "invalid key"):
        monkeypatch.setenv("XAI_API_KEY", key)
        with pytest.raises(a.grok12.GrokError, match="config"):
            a.run(tmp_path, model=MODEL, cap=3)
    assert not match.calls and not (tmp_path / "match.json").exists()


def test_cli_interactive_selection_resumes_from_ledger_without_prompt(
    tmp_path, match, monkeypatch, capsys
):
    args = ["--grok", "--dir", str(tmp_path), "--delay", "0"]
    answers = iter(["1", "1"])
    monkeypatch.setattr(a.grok12, "list_models", lambda: [MODEL])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert a.main(args) == 2
    assert a.main([*args, "--resume", "--max-requests", "3"]) == 0
    assert len(match.calls) == 3
    output = capsys.readouterr()
    assert "private-test-key" not in output.out + output.err
    assert "Qxf7#" in output.out


def test_cli_local_game_requires_no_key_and_rejects_paid_options(tmp_path, match, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY")
    args = ["--self-play", "--dir", str(tmp_path), "--delay", "0"]
    with pytest.raises(SystemExit):
        a.main([*args, "--max-requests", "1"])
    assert a.main(args) == 0
    data, _ = a.load(tmp_path / "match.json")
    assert not match.calls and not data["requests"] and data["model"] is None
    assert check_files(tmp_path, data, 7).is_checkmate()


def test_cli_only_judges_the_complete_game(tmp_path, match, monkeypatch):
    from benchmarks.tcfd import judge12

    def review(pgn, engine):
        game, _, black = a.rules.resume(pgn)
        assert game.is_checkmate() and black == f"Grok {MODEL}"
        assert len(match.calls) == 4 and engine == "test-engine"
        return {"result": game.result()}

    monkeypatch.setattr(judge12, "find_engine", lambda _: "test-engine")
    monkeypatch.setattr(judge12, "evaluate", review)
    monkeypatch.setenv("XAI_MODEL", MODEL)
    args = ["--grok", "--dir", str(tmp_path), "--delay", "0"]
    match.failures.append(a.grok12.GrokError("network"))
    assert a.main([*args, "--max-requests", "3"]) == 2
    result = tmp_path / "judge.json"
    assert not result.exists()
    assert a.main([*args, "--resume", "--max-requests", "4"]) == 0
    assert json.loads(result.read_text(encoding="utf-8")) == {"result": "1-0"}
