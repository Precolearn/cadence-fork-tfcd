"""Read-only four-game comparison. Accept completed, independently judged records only."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import chess

from . import arena12, chess12, judge12, meter

ORDER = ("12", "13", "13", "12")
SIDES = ("white", "black")
PROTOCOL = ("engine", "engine_sha256", "chess", "nodes_per_search", "threads", "hash_mib")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(path):
    _check(not path.is_symlink() and path.is_file(), f"invalid file {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(v):
    return type(v) in (float, int) and math.isfinite(v) and v >= 0


def _measurement(step):
    for field in ("leaves", "hits", "depth"):
        _check(type(step[field]) is int and step[field] >= 0, f"invalid {field}")
    _check(step["hits"] <= step["leaves"], "hits exceed the evaluated positions")
    _check(_number(step["cpu_s"]), "invalid CPU seconds")
    search = step.get("search")
    if search is not None:
        _check(
            (step["leaves"], step["hits"], step["depth"])
            == (search["leaves"], search.get("hits", 0), search.get("depth", 2))
            and search["move"] == step["uci"],
            "inconsistent search counters",
        )
        if "changed" in search:
            _check(
                search["changed"] is (search["shallow"] != step["uci"]),
                "inconsistent search decision",
            )
    witness = step.get("meter") or {}
    energy = meter.interval(witness.get("start"), witness.get("stop"))
    _check(
        (step["joules"] is None or _number(step["joules"])) and step["joules"] == energy,
        "unwitnessed joules",
    )


def _validate_row(row, board, move):
    _check(
        row["ply"] == board.ply() + 1
        and row["side"] == ("white" if board.turn else "black")
        and row["fen"] == board.fen()
        and row["san"] == board.san(move)
        and row["uci"] == move.uci()
        and row["legal_count"] == board.legal_moves.count(),
        "judge position mismatch",
    )
    if row["legal_count"] == 1:
        _check(
            all(row[k] is None for k in ("loss_cp", "alternative", "actual_cp", "alternative_cp"))
            and all(row[k] is None for k in judge12.DEFINITIONS)
            and "branches" not in row,
            "forced move must be excluded",
        )
        return
    branches = row["branches"]
    actual, alt = branches["actual"], branches["alternative"]
    other = board.parse_uci(alt["uci"])
    _check(
        other != move
        and other in board.legal_moves
        and board.san(other) == row["alternative"]
        and branches["nomination"]["uci"] == alt["uci"]
        and actual["uci"] == move.uci()
        and all(type(b["cp"]) is int and abs(b["cp"]) <= judge12.MATE for b in (actual, alt))
        and (actual["cp"], alt["cp"]) == (row["actual_cp"], row["alternative_cp"])
        and row["loss_cp"] == max(0, alt["cp"] - actual["cp"]),
        "inconsistent counterfactual",
    )


def _load(folder, version, *, prior=False):
    """Verify three witnesses and retain their original file hashes for reproducibility."""
    files = ("game.pgn", "match.json", "judge.json")
    hashes = {name: _sha(folder / name) for name in files}
    data, board = arena12.load(folder / "match.json")
    white = "TCFD " + version
    _check(
        data["state"] == "over"
        and chess12.outcome(board)
        and data.get("white", "TCFD 12" if prior else None) == white
        and data.get("opponent") == "agent",
        "wrong matchup or unfinished game",
    )
    if version == "13":
        _check(data.get("memory_sha256"), "memory snapshot missing")
    if data.get("memory_sha256") is not None:
        hashes["memory.json"] = _sha(folder / "memory.json")
        _check(
            version == "13" and hashes["memory.json"] == data["memory_sha256"],
            "wrong memory snapshot",
        )
    saved, seed, black = chess12.resume(folder / "game.pgn", white=white)
    _check(
        board.move_stack == saved.move_stack and seed == 21 and black == arena12.AGENT,
        "ledger and PGN disagree",
    )
    report = json.loads((folder / "judge.json").read_text(encoding="utf-8"))
    _check(
        report["format"] == "tcfd12-chess-review-v1"
        and report["players"] == {"white": white, "black": black}
        and report["seed"] == seed
        and report["result"] == board.result(claim_draw=True)
        and report["pgn_sha256"] == hashes["game.pgn"]
        and report["definitions"] == judge12.DEFINITIONS
        and re.fullmatch("[0-9a-f]{64}", report["engine_sha256"]),
        "mismatched referee or PGN hash",
    )
    rows = report["rows"]
    cursor = chess.Board()
    last = 0
    for row, step, move in zip(rows, data["moves"], board.move_stack, strict=True):
        _validate_row(row, cursor, move)
        _check(
            _number(step["at"]) and step["at"] >= last and _number(step["seconds"]),
            "non-chronological move or invalid duration",
        )
        last = step["at"]
        if cursor.turn and not prior:
            _measurement(step)
        cursor.push(move)
    recomputed = [r.copy() for r in rows]
    _check(
        judge12.summarize(recomputed) == report["summary"] and recomputed == rows,
        "judge summary mismatch",
    )
    _check(all(_sha(folder / k) == v for k, v in hashes.items()), "changed during audit")
    return dict(
        id=folder.name,
        version=version,
        result=report["result"],
        plies=board.ply(),
        hashes=hashes,
        judge=report["summary"],
        rows=rows,
        steps=data["moves"],
        protocol={k: report[k] for k in PROTOCOL},
    )


def _captured(board, move):
    """Type of the victim before the capture, including an en passant pawn."""
    if board.is_en_passant(move):
        return "P"
    piece = board.piece_at(move.to_square)
    return piece.symbol().upper() if piece else None


def _drop_types(board, types):
    """An exposure is actionable only if at least one legal choice prevents it."""
    ever, always = set(), set(types)
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        exposed = {_captured(child, m) for m in child.generate_legal_captures()} & types
        if exposed and chess12.outcome(child):
            exposed.clear()
        ever |= exposed
        always &= exposed
    return sorted(ever - always)


def _evidence(game, side):
    """Each position is represented before the move. Only the next reply can drop material."""
    cursor = chess.Board()
    for i, row in enumerate(game["rows"]):
        move = cursor.parse_uci(row["uci"])
        if row["side"] == side and row["loss_cp"] is not None:
            drop = None
            if row["loss_cp"] >= judge12.BLUNDER and i + 1 < game["plies"]:
                child = cursor.copy(stack=False)
                child.push(move)
                reply = child.parse_uci(game["rows"][i + 1]["uci"])
                drop = _captured(child, reply)
            position = tuple(row["fen"].split()[:4])
            event = dict(game=game["id"], ply=row["ply"], uci=move.uci(), loss_cp=row["loss_cp"])
            yield position, drop, event, cursor
        cursor.push(move)


def _across(game, past, side):
    """Build the reference set once, before this game's first choice."""
    positions, major, types = {}, defaultdict(dict), {}
    for history in past:
        for key, drop, event, _ in _evidence(history, side):
            positions[key] = event
            if event["loss_cp"] >= judge12.BLUNDER:
                major[key][event["uci"]] = event
                if drop:
                    types[drop] = event
    exact, drops = [], []
    for key, drop, event, cursor in _evidence(game, side):
        if key in positions:
            previous = positions[key]
            same = previous["uci"] == event["uci"]
            memory = event["loss_cp"] <= judge12.GOOD and same == (
                previous["loss_cp"] <= judge12.GOOD
            )
            errors = major.get(key, {})
            exact.append(
                dict(
                    **event,
                    previous=previous,
                    memory=memory,
                    errors=list(errors.values()),
                    repeat_major=event["uci"] in errors if errors else None,
                )
            )
        if types:
            for piece in _drop_types(cursor, types.keys()):
                drops.append(
                    dict(**event, piece=piece, previous=types[piece], repeated=piece == drop)
                )
    repeated = [r for r in exact if r["repeat_major"] is not None]
    return dict(
        memory=[sum(r["memory"] for r in exact), len(exact)],
        repeat_major=[sum(r["repeat_major"] for r in repeated), len(repeated)],
        repeat_drop=[sum(r["repeated"] for r in drops), len(drops)],
        still_major=sum(r["repeat_major"] and r["loss_cp"] >= judge12.BLUNDER for r in repeated),
        exact=exact,
        drops=drops,
    )


def _cost(steps, successes):
    samples = (step.get("meter") or {} for step in steps)
    energy = meter.pool((pair.get("start"), pair.get("stop"), 0) for pair in samples)
    total = {k: sum(s[k] for s in steps) for k in ("cpu_s", "seconds", "leaves", "hits")}
    total["joules"] = energy["package_joules"]
    deep = [s["search"] for s in steps if s["depth"] > 2 and s.get("search")]
    return dict(
        decisions=len(steps),
        depth_counts=dict(Counter(str(s["depth"]) for s in steps)),
        decisions_with_hits=sum(s["hits"] > 0 for s in steps),
        changed=[sum(s["changed"] for s in deep), len(deep)],
        successes=successes,
        measured=sum(s["joules"] is not None for s in steps),
        total=total,
        per_success={
            k: v / successes if v is not None and successes else None for k, v in total.items()
        },
    )


def _sum_counts(pairs):
    return [sum(values) for values in zip(*pairs, strict=True)]


def _summary(games):
    judge, across = {}, {}
    for side in SIDES:
        judge[side] = {
            k: _sum_counts(g["judge"][side][k] for g in games) for k in judge12.DEFINITIONS
        }
        across[side] = {
            k: _sum_counts(g["across"][side][k] for g in games)
            for k in ("memory", "repeat_major", "repeat_drop")
        }
        across[side]["still_major"] = sum(g["across"][side]["still_major"] for g in games)
    white = [step for game in games for step in game["steps"][::2]]
    results = [game["result"] for game in games]
    return dict(
        win_rate=[results.count("1-0"), len(games)],
        draw=results.count("1/2-1/2"),
        losses=results.count("0-1"),
        judge=judge,
        across=across,
        cost=_cost(white, judge["white"]["counterfactual"][0]),
    )


def compare(folder):
    root = Path(folder)
    prior = _load(root / "prior", "12", prior=True)
    games, by_version = [], {"12": [], "13": []}
    last = prior
    for i, version in enumerate(ORDER, start=1):
        game = _load(root / f"game{i}", version)
        _check(game["steps"][0]["at"] > last["steps"][-1]["at"], "overlapping or reordered games")
        _check(game["protocol"] == prior["protocol"], "referee changed between games")
        past = [prior, *by_version[version]]
        game["references"] = [h["id"] for h in past]
        game["across"] = {s: _across(game, past, s) for s in SIDES}
        by_version[version].append(game)
        games.append(game)
        last = game
    versions = {k: _summary(v) for k, v in by_version.items()}
    for game in games:
        stats = _summary([game])
        game.update({key: stats[key] for key in ("win_rate", "draw", "losses", "cost")})
        for key in ("rows", "steps", "protocol"):
            del game[key]
    return dict(
        format="tcfd13-abba-v1",
        order=list(ORDER),
        prior_sha256=prior["hashes"],
        protocol=prior["protocol"],
        players={"white": ["TCFD 12", "TCFD 13"], "black": arena12.AGENT},
        games=games,
        versions=versions,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(args.dir)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["versions"], ensure_ascii=False))


if __name__ == "__main__":
    main()
