"""Witnessed TCFD 12 or 13 versus an agent, with per-decision measurements."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import chess

from benchmarks.tcfd import arena12 as store
from benchmarks.tcfd import chess12 as rules
from benchmarks.tcfd import duel12, meter

_WHITE_ONLY = ("search", "leaves", "depth", "hits", "cpu_s", "joules", "meter")


def _publish(folder, data, board, state, reason=None):
    data.update(state=state, reason=reason, updated=time.time())
    store.write(folder / "match.json", json.dumps(data, indent=2, allow_nan=False) + "\n")
    store.write(folder / "game.pgn", rules.pgn(board, white=data["white"], black=store.AGENT))


def prepare(folder, version, memory=None):
    if version not in (12, 13) or (version == 13) != (memory is not None):
        raise ValueError("only version 13 requires a memory file")
    with store.exclusive(folder):
        if any(p.name != "writer.lock" for p in folder.iterdir()):
            raise ValueError("use a new game directory")
        data = dict(version=1, opponent="agent", model=None, cap=0, moves=[], requests=[])
        data.update(white=f"TCFD {version}", memory_sha256=None)
        if memory is not None:
            raw = Path(memory).read_bytes()
            if not isinstance(json.loads(raw), dict):
                raise ValueError("expected memory object")
            store.write(folder / "memory.json", raw.decode("utf-8"))
            data["memory_sha256"] = hashlib.sha256(raw).hexdigest()
        _publish(folder, data, chess.Board(), "ready")


def _load(folder):
    data, board = duel12._load(folder)
    if data.get("white") not in ("TCFD 12", "TCFD 13") or "memory_sha256" not in data:
        raise ValueError("expected a duel13 game")
    return data, board


def _player(folder, data):
    if data["white"] == "TCFD 12":
        if data["memory_sha256"] is not None:
            raise ValueError("unexpected memory")
        return rules.Player(21)
    from benchmarks.tcfd import strategy13

    raw = (folder / "memory.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["memory_sha256"]:
        raise ValueError("changed memory snapshot")
    return strategy13.Player(21, json.loads(raw))


def _metadata(player):
    # Use the same JSON types in the saved receipt and deterministic replay.
    search = json.loads(json.dumps(player.last, allow_nan=False))
    return dict(
        search=search,
        leaves=search["leaves"],
        depth=search.get("depth", 2),
        hits=search.get("hits", 0),
    )


def _decision(player, board):
    """Bound the decision only, excluding pacing, persistence and the other player's turn."""
    position = board.copy()
    start = meter.sample()
    begin = time.monotonic()
    cpu = time.process_time()
    move = player.choose(position)
    used = time.process_time() - cpu
    elapsed = time.monotonic() - begin
    stop = meter.sample()
    return move, dict(
        **_metadata(player),
        seconds=elapsed,
        cpu_s=used,
        joules=meter.interval(start, stop),
        meter=dict(start=start, stop=stop),
    )


def play(folder, delay=1.35):
    if not 0 <= delay <= 60:
        raise ValueError("delay must be between 0 and 60 seconds")
    with store.exclusive(folder):
        data, board = _load(folder)
        if rules.outcome(board):
            _publish(folder, data, board, "over")
            return
        player = _player(folder, data)
        try:
            while not rules.outcome(board):
                _publish(folder, data, board, "thinking")
                white = board.turn
                if white:
                    move, row = _decision(player, board)
                    time.sleep(delay)
                else:
                    start = time.monotonic()
                    path = duel12._reply_file(folder, board.ply())
                    while not path.is_file():
                        time.sleep(0.1)
                    move = rules._validate(board, path.read_text("utf-8").strip())
                    row = dict.fromkeys(_WHITE_ONLY)
                    row["seconds"] = time.monotonic() - start
                san = board.san(move)
                rules.play(board, move.uci())
                data["moves"].append(dict(uci=move.uci(), at=time.time(), **row))
                _publish(folder, data, board, "over" if rules.outcome(board) else "moved")
                print(board.ply(), data["white"] if white else "Codex", san, flush=True)
        except (KeyboardInterrupt, Exception):
            data, board = _load(folder)
            if data["state"] != "over":
                _publish(folder, data, board, "paused", "stopped")
            raise


def verify(folder, *, replay_samples=None):
    """Verify live receipts, optionally collecting separate offline replay measurements."""
    data, board = _load(folder)
    saved, seed, black = rules.resume(folder / "game.pgn", white=data["white"])
    if (
        data["state"] != "over"
        or not rules.outcome(board)
        or seed != 21
        or black != store.AGENT
        or saved.move_stack != board.move_stack
    ):
        raise ValueError("mismatched or unfinished game")
    player = _player(folder, data)
    cursor = chess.Board()
    expected = set()
    for row, move in zip(data["moves"], board.move_stack, strict=True):
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("seconds", "at")):
            raise ValueError("invalid time")
        if cursor.turn:
            if replay_samples is None:
                witness = player.choose(cursor.copy())
            else:
                witness, replay = _decision(player, cursor)
                replay_samples.append(replay["meter"])
            start, stop = row["meter"]["start"], row["meter"]["stop"]
            for point in (start, stop):
                if (
                    not isinstance(point, dict)
                    or type(point.get("monotonic_ns")) is not int
                    or "energy_uj" not in point
                    or "max_energy_range_uj" not in point
                ):
                    raise ValueError("missing meter sample")
            if (
                not math.isfinite(row["cpu_s"])
                or row["cpu_s"] < 0
                or stop["monotonic_ns"] < start["monotonic_ns"]
                or row["joules"] != meter.interval(start, stop)
                or any(row[k] != v for k, v in _metadata(player).items())
            ):
                raise ValueError("invalid search or measurement")
        else:
            path = duel12._reply_file(folder, cursor.ply())
            expected.add(path)
            witness = rules._validate(cursor, path.read_text(encoding="utf-8"))
            if any(row[k] is not None for k in _WHITE_ONLY):
                raise ValueError("unexpected black measurements")
        if move != witness:
            raise ValueError(f"move mismatch at ply {cursor.ply() + 1}")
        cursor.push(move)
    if expected != set((folder / "replies").glob("*.uci")):
        raise ValueError("extra reply")
    return dict(
        white=board.ply() - len(expected), black=len(expected), result=board.result(claim_draw=True)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--version", choices=(12, 13), type=int)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--delay", type=float, default=1.35)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--play", action="store_true")
    mode.add_argument("--turn", action="store_true")
    mode.add_argument("--reply", nargs=2, metavar=("PLY", "UCI"))
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.dir, args.version, args.memory)
    elif args.verify:
        print(json.dumps(verify(args.dir)))
    elif args.play:
        play(args.dir, args.delay)
    else:
        after = -1
        if args.reply:
            after = int(args.reply[0])
            duel12.submit(args.dir, after, args.reply[1])
        duel12.read_turn(args.dir, after)


if __name__ == "__main__":
    main()
