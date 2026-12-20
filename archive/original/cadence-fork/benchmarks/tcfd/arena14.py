"""Twenty paired games with an external chess player and one frozen TCFD controller.

Opening plies are inputs. Each batch waits for a per-game, position-bound agent
receipt before processing any submissions. No automatic opponent or adjudicator.
"""

import argparse
import json
import math
import time
from pathlib import Path

import chess
import chess.pgn

from benchmarks.tcfd import arena12 as store
from benchmarks.tcfd import chess12 as rules
from benchmarks.tcfd import duel13, meter

TCFD = "TCFD 14"
AGENT = store.AGENT
OPENINGS = (
    ("西班牙開局", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"),
    ("義大利開局", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("西西里防禦", "e2e4 c7c5 g1f3 d7d6"),
    ("法蘭西防禦", "e2e4 e7e6 d2d4 d7d5"),
    ("卡羅康防禦", "e2e4 c7c6 d2d4 d7d5"),
    ("斯堪地那維亞防禦", "e2e4 d7d5 e4d5 d8d5"),
    ("后翼棄兵拒絕變例", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("斯拉夫防禦", "d2d4 d7d5 c2c4 c7c6"),
    ("古印度防禦", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"),
    ("英格蘭開局", "c2c4 e7e5 b1c3 g8f6"),
)
IDS = range(1, 2 * len(OPENINGS) + 1)
MEASURES = ("search", "leaves", "depth", "hits", "cpu_s", "joules", "meter")


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    store.write(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def _folder(root, number):
    return root / f"game{number}"


def _receipt(root, number, turn):
    return _folder(root, number) / "replies" / f"{turn:04d}.json"


def _identity(number):
    if type(number) is not int or number not in IDS:
        raise ValueError("invalid game number")
    opening, line = OPENINGS[(number - 1) // 2]
    white, black = (TCFD, AGENT) if number % 2 else (AGENT, TCFD)
    return dict(
        version=1,
        id=number,
        opening=opening,
        opening_plies=len(line.split()),
        white=white,
        black=black,
        tcfd_color="white" if number % 2 else "black",
        opponent="agent",
        cap=0,
        requests=[],
        model=None,
    )


def _tcfd(data, board):
    return board.turn == (data["tcfd_color"] == "white")


def _round(data, board):
    return 1 + (board.ply() - data["opening_plies"]) // 2


def _result(data, board):
    end = rules.outcome(board)
    if end:
        return end.result(), end.termination.name.lower()
    if data.get("resignation") and not _tcfd(data, board):
        return ("0-1" if board.turn else "1-0"), "resignation"
    return "*", None


def pgn(data, board):
    """Render the complete score including presets. Resignation adds no artificial move."""
    game = chess.pgn.Game.from_board(board)
    game.headers.update(
        Event=TCFD,
        Site="Local",
        Round=str(data["id"]),
        White=data["white"],
        Black=data["black"],
        Result=data["result"],
        Opening=data["opening"],
        OpeningPlies=str(data["opening_plies"]),
        TCFDTermination=data["termination"] or "unfinished",
    )
    return str(game) + "\n"


def _publish(root, data, board, state):
    folder = _folder(root, data["id"])
    result, termination = _result(data, board)
    data.update(
        result=result,
        termination=termination,
        state="over" if termination else state,
        updated=time.time(),
    )
    _write(folder / "match.json", data)
    store.write(folder / "game.pgn", pgn(data, board))


def _append(data, board, move, actor, turn, at, seconds=None, **measures):
    row = dict.fromkeys(MEASURES)
    row.update(
        actor=actor,
        round=turn,
        at=at,
        seconds=seconds,
        uci=move.uci(),
        san=board.san(move),
        **measures,
    )
    rules.play(board, move.uci())
    data["moves"].append(row)
    data["round"] = turn


def _status(root, state, turn, pending=()):
    _write(
        root / "status.json",
        dict(state=state, round=turn, pending=list(pending), updated=time.time()),
    )


def prepare(root):
    with store.exclusive(root):
        if any(p.name != "writer.lock" for p in root.iterdir()):
            raise ValueError("use an empty series directory")
        created = time.time()
        for number in IDS:
            folder = _folder(root, number)
            (folder / "replies").mkdir(parents=True)
            data = dict(**_identity(number), created=created, moves=[], resignation=None)
            board = chess.Board()
            for uci in OPENINGS[(number - 1) // 2][1].split():
                _append(data, board, board.parse_uci(uci), "opening", 0, created)
            _publish(root, data, board, "ready")
        _status(root, "ready", 0)


def load(folder):
    """Read one atomic match.json snapshot, independent of concurrent PGN publication."""
    data = _read(folder / "match.json")
    number = data["id"]
    if any(data[k] != v for k, v in _identity(number).items()):
        raise ValueError("incorrect game assignment")
    opening = OPENINGS[(number - 1) // 2][1].split()
    board = chess.Board()
    for i, row in enumerate(data["moves"]):
        preset = i < len(opening)
        actor = "opening" if preset else ("tcfd" if _tcfd(data, board) else "agent")
        if (
            row["actor"] != actor
            or row["round"] != (0 if preset else _round(data, board))
            or (preset and row["uci"] != opening[i])
        ):
            raise ValueError("incorrect actor, opening or round")
        move = board.parse_uci(row["uci"])
        if not move or move.uci() != row["uci"] or row["san"] != board.san(move):
            raise ValueError("invalid move record")
        board.push(move)
    if board.ply() < len(opening) or (data["result"], data["termination"]) != _result(data, board):
        raise ValueError("incorrect result")
    if bool(data["resignation"]) != (data["termination"] == "resignation") or (
        data["state"] == "over"
    ) != bool(data["termination"]):
        raise ValueError("inconsistent termination")
    return data, board


def _batch(root):
    status = _read(root / "status.json")
    turn = status["round"]
    ids = [n for n in status["pending"] if not _receipt(root, n, turn).exists()]
    return status["state"], turn, ids


def read_turn(root, timeout=None):
    """Show only public positions still awaiting the agent's reply."""
    start = time.monotonic()
    while True:
        state, turn, ids = _batch(root)
        if state in ("over", "paused"):
            print(state)
            return
        if state == "waiting" and ids:
            lines = [f"Round {turn}"]
            for number in ids:
                _, board = load(_folder(root, number))
                recent = " ".join(m.uci() for m in board.move_stack[-4:])
                lines.append(f"{number} {board.fen()} | {recent}")
            if (state, turn, ids) == _batch(root):
                print("\n".join(lines))
                return
        if timeout is not None and time.monotonic() - start >= timeout:
            raise TimeoutError("waiting for agent turn")
        time.sleep(0.12)


def submit(root, turn, text):
    """Commit each valid answer independently. A stale batch can never advance a board."""
    with store.exclusive(root / "submissions"):
        state, current, ids = _batch(root)
        if state != "waiting" or turn != current:
            raise ValueError("stale round or no pending turn")
        accepted, errors = [], []
        for item in text.replace(",", " ").split():
            key, _, uci = item.partition("=")
            if not key.isascii() or not key.isdecimal() or len(key) > 2 or int(key) not in ids:
                errors.append(f"{key}: not pending")
                continue
            number = int(key)
            data, board = load(_folder(root, number))
            if (
                data["state"] != "waiting"
                or data["round"] != turn
                or _tcfd(data, board)
                or _round(data, board) != turn
            ):
                raise ValueError("stale position")
            if uci != "resign":
                try:
                    rules._validate(board, uci)
                except ValueError:
                    errors.append(
                        f"{number} legal: " + " ".join(sorted(m.uci() for m in board.legal_moves))
                    )
                    continue
            path = _receipt(root, number, turn)
            if path.exists() or path.is_symlink():
                raise ValueError("already answered")
            now = time.time()
            _write(
                path,
                dict(
                    id=number,
                    round=turn,
                    ply=board.ply(),
                    fen=board.fen(),
                    uci=uci,
                    at=now,
                    seconds=max(0, now - data["waiting_since"]),
                ),
            )
            accepted.append(number)
            ids.remove(number)
        print("accepted", *accepted)
        for error in errors:
            print(error)
        return bool(accepted) and not errors


def _answer(root, data, board):
    number, turn = data["id"], _round(data, board)
    path = _receipt(root, number, turn)
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing receipt")
    reply = _read(path)
    if (reply["id"], reply["round"], reply["ply"], reply["fen"]) != (
        number,
        turn,
        board.ply(),
        board.fen(),
    ):
        raise ValueError("receipt does not match the position")
    if not all(math.isfinite(reply[k]) and reply[k] >= 0 for k in ("at", "seconds")):
        raise ValueError("invalid receipt time")
    return reply


def _collect(root, games):
    """Finish the oldest pending batch first, including after a mid-batch restart."""
    turn = min(_round(d, b) for d, b in games)
    batch = [(d, b) for d, b in games if _round(d, b) == turn]
    now = time.time()
    for data, board in batch:
        if data["state"] != "waiting":
            data.update(round=turn, waiting_since=now)
            _publish(root, data, board, "waiting")
    old = None
    while True:
        pending = [d["id"] for d, _ in batch if not _receipt(root, d["id"], turn).exists()]
        if not pending:
            break
        if pending != old:
            _status(root, "waiting", turn, pending)
            old = pending
        time.sleep(0.12)
    _status(root, "thinking", turn)
    for data, board in batch:
        reply = _answer(root, data, board)
        if reply["uci"] == "resign":
            data["resignation"] = reply
        else:
            move = rules._validate(board, reply["uci"])
            _append(data, board, move, "agent", turn, reply["at"], reply["seconds"])
        _publish(root, data, board, "moved")


def _controller():
    from benchmarks.tcfd.strategy14 import Player

    return Player()


def play(root):
    with store.exclusive(root):
        games = [load(_folder(root, n)) for n in IDS]
        try:
            _status(root, "thinking", max(d["round"] for d, _ in games))
            for data, board in games:
                store.write(_folder(root, data["id"]) / "game.pgn", pgn(data, board))
            player = _controller() if any(d["state"] != "over" for d, _ in games) else None
            while True:
                for data, board in games:
                    if data["state"] != "over" and _tcfd(data, board):
                        turn = _round(data, board)
                        data["round"] = turn
                        _publish(root, data, board, "thinking")
                        move, row = duel13._decision(player, board)
                        _append(data, board, move, "tcfd", turn, time.time(), **row)
                        _publish(root, data, board, "moved")
                active = [(d, b) for d, b in games if d["state"] != "over"]
                if not active:
                    _status(root, "over", max(d["round"] for d, _ in games))
                    return
                _collect(root, active)
        except (KeyboardInterrupt, Exception):
            _status(root, "paused", max(d["round"] for d, _ in games))
            raise


def _prefetch(root, player):
    """Recompute public move prefixes while play continues. Never write to the arena."""
    checked = {}
    past = {}
    while True:
        state = _read(root / "status.json")["state"]
        if state in ("over", "paused"):
            return checked
        for i in IDS:
            folder = _folder(root, i)
            stamp = (folder / "match.json").stat().st_mtime_ns
            if past.get(i) == stamp:
                continue
            past[i] = stamp
            data, _ = load(folder)
            board = chess.Board()
            for row in data["moves"]:
                if row["actor"] == "tcfd":
                    key = tuple(board.move_stack)
                    if key not in checked:
                        move = player.choose(board.copy())
                        checked[key] = move, duel13._metadata(player)
                    if checked[key][0].uci() != row["uci"]:
                        raise ValueError("live move mismatch")
                board.push_uci(row["uci"])
        time.sleep(2)


def verify(root, *, follow=False):
    """Check canonical PGNs, external receipts and repeat each TCFD decision."""
    player = _controller()
    checked = _prefetch(root, player) if follow else {}
    results = []
    for number in IDS:
        folder = _folder(root, number)
        data, board = load(folder)
        if (
            data["id"] != number
            or data["state"] != "over"
            or (folder / "game.pgn").read_text("utf-8") != pgn(data, board)
        ):
            raise ValueError("wrong or unfinished PGN")
        cursor = chess.Board()
        expected = set()
        for row, move in zip(data["moves"], board.move_stack, strict=True):
            if row["actor"] != "tcfd" and any(row[k] is not None for k in MEASURES):
                raise ValueError("attributed measurements to another player")
            if row["actor"] == "agent":
                reply = _answer(root, data, cursor)
                expected.add(_receipt(root, number, row["round"]))
                if any(row[k] != reply[k] for k in ("uci", "at", "seconds")):
                    raise ValueError("agent receipt mismatch")
            elif row["actor"] == "tcfd":
                key = tuple(cursor.move_stack)
                if key in checked:
                    replay, metadata = checked[key]
                else:
                    replay = player.choose(cursor.copy())
                    metadata = duel13._metadata(player)
                if replay != move:
                    raise ValueError("TCFD replay mismatch")
                start, stop = row["meter"]["start"], row["meter"]["stop"]
                if (
                    any(row[k] != v for k, v in metadata.items())
                    or not all(
                        math.isfinite(row[k]) and row[k] >= 0 for k in ("seconds", "cpu_s", "at")
                    )
                    or row["joules"] != meter.interval(start, stop)
                ):
                    raise ValueError("invalid TCFD measurement")
            rules.play(cursor, move.uci())
        if data["resignation"]:
            reply = _answer(root, data, cursor)
            expected.add(_receipt(root, number, _round(data, cursor)))
            if reply != data["resignation"] or reply["uci"] != "resign":
                raise ValueError("invalid resignation")
        if expected != set((folder / "replies").glob("*.json")):
            raise ValueError("unexpected extra receipt")
        results.append(data["result"])
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "play", "turn", "verify"):
        mode.add_argument("--" + name, action="store_true")
    mode.add_argument("--reply", metavar="'1=e7e5 2=d2d4 ...'")
    parser.add_argument("--round", type=int)
    parser.add_argument("--follow", action="store_true", help="replay while waiting for all games")
    args = parser.parse_args(argv)
    if (args.round is not None) != (args.reply is not None):
        parser.error("supply --round N with --reply")
    try:
        if args.prepare:
            prepare(args.dir)
        elif args.play:
            play(args.dir)
        elif args.turn:
            read_turn(args.dir)
        elif args.verify:
            print(json.dumps(verify(args.dir, follow=args.follow)))
        elif not submit(args.dir, args.round, args.reply):
            return 1
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
