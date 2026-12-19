"""No network or live credentials are used in the arena transport tests."""

import io
import json
import urllib.error
from types import SimpleNamespace

import pytest

chess = pytest.importorskip("chess")
from benchmarks.tcfd import grok12 as g  # noqa: E402

MODEL = "grok-test-model"


def position(*moves):
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    return board


def reply(move, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": move}}]}


@pytest.fixture(autouse=True)
def transport(monkeypatch):
    test = SimpleNamespace(requests=[], body=reply("e7e5"))

    def send(req, timeout):
        test.requests.append(req)
        assert timeout == 45
        assert req.get_header("Authorization") == "Bearer private-test-key"
        if isinstance(test.body, Exception):
            raise test.body
        body = test.body if isinstance(test.body, bytes) else json.dumps(test.body).encode()
        response = io.BytesIO(body)
        response.status = 200
        return response

    def opener(handler):
        assert handler.redirect_request() is None
        return SimpleNamespace(open=send)

    monkeypatch.setenv("XAI_API_KEY", "private-test-key")
    monkeypatch.setattr(g.urllib.request, "build_opener", opener)
    return test


@pytest.mark.parametrize("correction", [True, False])
def test_history_fen_and_legal_moves_are_public_and_board_is_unchanged(transport, correction):
    board = position("e2e3", "d7d5", "d2d4")
    saved = board.copy()
    assert g.request_move(board, MODEL, correction=correction).uci() == "e7e5"
    assert board == saved and board.move_stack == saved.move_stack
    (req,) = transport.requests
    assert req.get_method() == "POST" and req.full_url == "https://api.x.ai/v1/chat/completions"
    assert b"private-test-key" not in req.data
    payload = json.loads(req.data)
    assert payload["model"] == MODEL and payload["stream"] is False
    assert payload["max_tokens"] == 1024
    (message,) = payload["messages"]
    assert message["role"] == "user"
    prompt = message["content"]
    assert "e2e3 d7d5 d2d4" in prompt
    assert board.fen(en_passant="fen") in prompt
    assert sorted(m.uci() for m in board.legal_moves) == prompt.split("Legal UCI: ")[1].split()
    assert ("previous reply" in prompt) is correction


def test_candidates_are_bounded_unique_and_have_no_path_syntax(transport):
    names = [MODEL, "grok-demo", MODEL, "grok-test/video", "other", "grok-2-image", None]
    transport.body = {"data": [{"id": name} for name in names] + [False, {}]}
    assert g.list_models() == ["grok-demo", MODEL]
    (req,) = transport.requests
    assert req.get_method() == "GET" and req.full_url == "https://api.x.ai/v1/models"
    assert req.data is None


@pytest.mark.parametrize(
    "model", ["grok-", "grok-" + "a" * 71, "grok-imagine-video", "grok-x\n", None]
)
def test_bad_model_never_dispatches(transport, model):
    with pytest.raises(ValueError):
        g.validate_model(model)
    with pytest.raises(g.GrokError, match="model"):
        g.request_move(position("e2e3"), model)
    assert not transport.requests


@pytest.mark.parametrize("key", ["", "bad\r\nKey", "a" * 4097])
def test_bad_or_absent_credentials_fail_locally(transport, key, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", key)
    with pytest.raises(g.GrokError, match="config"):
        g.list_models()
    assert not transport.requests


def test_no_dispatch_if_not_blacks_turn_finished_or_missing_history(transport):
    finished = position("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7")
    assert finished.is_checkmate() and finished.turn == chess.BLACK
    missing = chess.Board(position("e2e3").fen())
    for board in (chess.Board(), finished, missing, position("0000")):
        with pytest.raises(g.GrokError, match="config"):
            g.request_move(board, MODEL)
    assert not transport.requests


@pytest.mark.parametrize(
    "body",
    [
        reply("0000"),
        reply("e2e4"),
        reply("e7e6 or e7e5"),
        reply(None),
        reply("e7e5", reason="length"),
        {"choices": [{}, {}]},
        {"choices": None},
        reply("x" * 66000),
        b'{"bad":',
        b"\xff",
        b"[]",
    ],
)
def test_refusals_have_no_fallback_or_retry(transport, body):
    transport.body = body
    board = position("e2e3")
    with pytest.raises(g.GrokError, match="invalid"):
        g.request_move(board, MODEL)
    assert board.ply() == 1 and len(transport.requests) == 1


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "auth"),
        (403, "denied"),
        (302, "denied"),
        (404, "model"),
        (429, "rate"),
        (503, "server"),
    ],
)
def test_http_errors_do_not_leak_response_details_or_retry(transport, status, code):
    transport.body = urllib.error.HTTPError(
        "https://api.x.ai/v1/models",
        status,
        "private-test-key",
        {"Retry-After": "15"},
        io.BytesIO(),
    )
    with pytest.raises(g.GrokError) as exc:
        g.list_models()
    assert exc.value.code == code and exc.value.retry_after == (15 if status == 429 else None)
    assert str(exc.value) == code and exc.value.__context__ is None
    assert len(transport.requests) == 1


def test_deadline_and_timeout(transport, monkeypatch):
    monkeypatch.setattr(g.time, "time", lambda: 0.5)
    assert g._retry_seconds("Thu, 01 Jan 1970 00:00:17 GMT") == 17
    assert g._retry_seconds("invalid") is None
    transport.body = TimeoutError("private-test-key")
    with pytest.raises(g.GrokError) as exc:
        g.request_move(position("e2e3"), MODEL)
    assert str(exc.value) == "network" and exc.value.__context__ is None
    assert len(transport.requests) == 1
