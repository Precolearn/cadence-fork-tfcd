"""One xAI request per call for the TCFD 12 chess arena.

The caller owns the request budget, recovery policy and board. Grok sees public
game history on every move. No model conversation or private analysis is stored.
"""

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from typing import Any

import chess

from benchmarks.tcfd.chess12 import MAX_PLIES, _NoRedirect, _validate, relay_prompt

_API = "https://api.x.ai/v1/"
_LIMIT = 65536
_MODEL = re.compile(r"grok-[A-Za-z0-9][A-Za-z0-9_.-]{0,69}")
_NON_CHAT = re.compile(r"-(?:imagine|image|video|voice|audio|tts|stt|embed)(?:-|$)", re.I)


class GrokError(RuntimeError):
    """Local status only. Never expose provider replies or transport diagnostics."""

    def __init__(self, code: str, retry_after: int | None = None):
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


def validate_model(model: str) -> None:
    """Accept a single Grok chat candidate that can safely round-trip in a PGN header."""
    if not isinstance(model, str) or not _MODEL.fullmatch(model) or _NON_CHAT.search(model):
        raise ValueError("invalid Grok model")


def _retry_seconds(header: str | None) -> int | None:
    if not header:
        return None
    if re.fullmatch(r"[0-9]{1,10}", header):
        return int(header)
    try:
        deadline = parsedate_to_datetime(header)
        if deadline.tzinfo is not None:
            return max(0, int(deadline.timestamp() - time.time()) + 1)
    except (ValueError, OverflowError, OSError):
        pass
    return None


def _refusal(status: int, retry: str | None) -> GrokError:
    if status == 429:
        return GrokError("rate", _retry_seconds(retry))
    if status == 401:
        return GrokError("auth")
    if status in (400, 404, 422):
        return GrokError("model")
    if status == 408:
        return GrokError("network")
    return GrokError("server" if status >= 500 else "denied")


def _exchange(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    key = os.getenv("XAI_API_KEY", "")
    if not re.fullmatch(r"[!-~]{1,4096}", key):
        raise GrokError("config")
    request = urllib.request.Request(_API + ("models" if payload is None else "chat/completions"))
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    if payload is not None:
        request.data = json.dumps(payload).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=45) as response:
            if response.status != 200:
                raise _refusal(response.status, response.headers.get("Retry-After"))
            raw = response.read(_LIMIT + 1)
    except urllib.error.HTTPError as exc:
        with exc:
            error = _refusal(exc.code, exc.headers.get("Retry-After") if exc.headers else None)
    except (http.client.HTTPException, OSError, ValueError, OverflowError):
        error = GrokError("network")
    else:
        if len(raw) <= _LIMIT:
            try:
                result = json.loads(raw)
                if isinstance(result, dict):
                    return result
            except (ValueError, RecursionError):
                pass
        error = GrokError("invalid")
    raise error


def list_models() -> list[str]:
    """List syntactically valid candidates. Account access can still vary by endpoint."""
    data = _exchange().get("data")
    if not isinstance(data, list):
        raise GrokError("invalid")
    models = set()
    for item in data:
        if not isinstance(item, dict) or not isinstance(model := item.get("id"), str):
            continue
        try:
            validate_model(model)
        except ValueError:
            continue
        models.add(model)
    return sorted(models)


def request_move(board: chess.Board, model: str, *, correction: bool = False) -> chess.Move:
    """Ask for a single legal black move, preserving the supplied position on every path."""
    try:
        validate_model(model)
    except ValueError:
        raise GrokError("model") from None
    if (
        type(board) is not chess.Board
        or board.turn != chess.BLACK
        or board.chess960
        or not board.is_valid()
        or not 0 < len(board.move_stack) < MAX_PLIES
        or board.root().fen() != chess.STARTING_FEN
    ):
        raise GrokError("config")
    # Rebuild from public moves. Even a valid FEN can result from a null or illegal move.
    game = chess.Board()
    for played in board.move_stack:
        if played not in game.legal_moves:
            raise GrokError("config")
        game.push(played)
    if game != board:
        raise GrokError("config")
    position = relay_prompt(game)  # type: ignore[no-untyped-call]
    if not position:
        raise GrokError("config")
    history = " ".join(move.uci() for move in game.move_stack)
    prompt = (
        "You play Black to win. Both sides claim any available draw immediately.\n"
        f"UCI history from the standard initial position: {history}\n"
    )
    if correction:
        prompt += "Your previous reply was invalid. The position is unchanged.\n"
    reply = _exchange(
        dict(
            model=model,
            messages=[dict(role="user", content=prompt + position)],
            stream=False,
            max_tokens=1024,
        )
    )
    try:
        (choice,) = reply["choices"]
        if choice["finish_reason"] == "stop":
            content = choice["message"]["content"]
            move: chess.Move = _validate(game, content)  # type: ignore[no-untyped-call]
            return move
    except (KeyError, TypeError, ValueError):
        pass
    raise GrokError("invalid")
