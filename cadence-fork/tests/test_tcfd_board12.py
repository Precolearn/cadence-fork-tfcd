"""Board transport, legal turn boundaries, private games and offline replay."""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest

chess = pytest.importorskip("chess")
web = pytest.importorskip("benchmarks.tcfd.board12")


class Script:
    seed = 32

    def choose(self, board):
        return chess.Move.from_uci("g2g4" if board.move_stack else "f2f3")


@pytest.fixture
def server():
    with web.make_server(0, player=Script()) as srv:
        thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield srv
        finally:
            srv.shutdown()
            thread.join()


def call(server, body=None, *, path=None, headers=None):
    port = server.server_port
    default = {
        "Origin": f"http://127.0.0.1:{port}",
        "X-TCFD-Board": "12",
        "Content-Type": "application/json",
    }
    connection = HTTPConnection("127.0.0.1", port, timeout=4)
    data = json.dumps(body) if isinstance(body, dict) else body
    try:
        if body is None:
            connection.request("GET", path or "/", headers=headers or {})
        else:
            connection.request("POST", path or "/game", data, default | (headers or {}))
        result = connection.getresponse()
        return result.status, result.headers, result.read().decode()
    finally:
        connection.close()


def game(server, **body):
    code, _, payload = call(server, body)
    assert code == 200
    return json.loads(payload)


def test_protected_loopback(server):
    assert server.server_address[0] == "127.0.0.1"
    code, headers, page = call(server)
    assert code == 200 and "西洋棋" in page
    assert headers["Cache-Control"] == "no-store"
    nonce = headers["Content-Security-Policy"].split("nonce-")[1].split("'")[0]
    assert page.count(f'nonce="{nonce}"') == 2 and nonce not in call(server)[2]
    assert call(server, path="/local.pgn")[0] == 404
    for header in (
        {"Origin": "https://other.invalid"},
        {"X-TCFD-Board": "wrong"},
        {"Host": "localhost.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert call(server, {}, headers=header)[0] == 403
    assert call(server, {}, path="/files")[0] == 404
    assert call(server, {}, headers={"Content-Type": "text/plain"})[0] == 415
    assert call(server, "x" * 257)[0] == 413
    for body in ('{"token":null,"token":null}', {"url": "remote"}, {"token": 6}, "[]"):
        assert call(server, body)[0] == 400
    assert not server.games


def test_turns_are_isolated_and_atomic(server, tmp_path):
    a = game(server)
    b = game(server)
    assert a["last"] == b["last"] == "f2f3"
    assert a["token"] != b["token"]
    assert a["turn"] == "black" and a["moves"] == ["f2f3"]
    assert "e7e5" in a["prompt"] and a["token"] not in a["prompt"]
    key = dict(token=a["token"])
    for invalid in ("0000", "e7e5 g2g4", "а7а5", "e7e4", "a3b4", "f2f4", "pass"):
        assert call(server, dict(**key, ply=1, move=invalid))[0] in (400, 422)
    assert game(server, **key) == a
    tx = dict(**key, ply=1, move="e7e5")
    old = server.player.choose
    server.player.choose = lambda board: chess.Move.from_uci("a1a7")
    assert call(server, tx)[0] == 500
    assert game(server, **key) == a
    server.player.choose = old
    next_turn = game(server, **tx)
    assert next_turn["moves"] == ["f2f3", "e7e5", "g2g4"]
    output = tmp_path / "relay.pgn"
    output.write_text(next_turn["pgn"], encoding="utf-8")
    resumed, seed, black = web.chess12.resume(output)
    assert [m.uci() for m in resumed.move_stack] == next_turn["moves"]
    assert seed == 32 and black == "Manual relay"
    assert next_turn["frames"][2].split()[3] == "e6"
    assert call(server, tx)[0] == 409
    end = game(server, **key, ply=3, move="d8h4")
    assert end["over"] and end["result"] == "0-1" and end["ply"] == 4
    assert not end["prompt"] and not end["legal"] and end["san"][-1] == "Qh4#"
    assert '[TCFDSeed "32"]' in end["pgn"]
    assert "Qh4# 0-1" in end["pgn"]
    assert call(server, dict(**key, ply=4, move="b2b3"))[0] == 409
    assert game(server, token=b["token"]) == b
    fresh = game(server, **key, restart=True)
    assert fresh["token"] != a["token"] and fresh["ply"] == 1
    assert call(server, key)[0] == 410


def test_expiration_and_busy(server, monkeypatch):
    key = game(server)["token"]
    with server.lock:
        assert call(server, {})[0] == 429
    monkeypatch.setattr(web, "LIFETIME", 0)
    assert call(server, {"token": key})[0] == 410


def test_local_replay(tmp_path):
    pgn = tmp_path / "game.pgn"
    html = tmp_path / "offline.html"
    pgn.write_text('[Black "Local random"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n')
    web.export(pgn, html)
    package = json.loads(html.read_text().split("const offline = ")[1].split(";\n", 1)[0])
    assert package["opening"]["last"] == "f2f3"
    assert "e7e5" in package["opening"]["prompt"]
    assert package["replay"]["termination"] == "checkmate"
    assert len(package["replay"]["frames"]) == 5
    pgn.write_text("")
    with pytest.raises(ValueError):
        web.export(pgn, html)
