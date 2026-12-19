"""Review only completed dual-colour games. No chess player receives engine output."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.engine

from . import arena12, compare13, judge12, meter

NODES = 3000
COUNT = 20
FORMAT = "tcfd14-review-v1"
CACHE = "tcfd14-game-review-v1"
ROLES = ("tcfd", "agent")
PIECES = {"P", "N", "B", "R", "Q"}


def _read(folder):
    from . import arena14

    data, board = arena14.load(folder)
    if data["state"] != "over" or data["result"] not in {"1-0", "0-1", "1/2-1/2"}:
        raise ValueError("not a completed game")
    if (folder / "game.pgn").read_text(encoding="utf-8") != arena14.pgn(data, board):
        raise ValueError("inconsistent saved PGN")
    return data, board


def _finished(root, partial):
    games = {}
    for i in range(1, COUNT + 1):
        folder = root / f"game{i}"
        ledger = folder / "match.json"
        if not ledger.exists() or json.loads(ledger.read_bytes())["state"] != "over":
            if partial:
                continue
            raise ValueError(f"game{i} not complete")
        data, board = _read(folder)
        if data["id"] != i or data["tcfd_color"] != ("white" if i % 2 else "black"):
            raise ValueError("inconsistent game order")
        if i % 2 == 0 and i - 1 in games:
            left = games[i - 1][0]
            if (data["opening"], _prefix(data)) != (left["opening"], _prefix(left)):
                raise ValueError("mismatched opening pair")
        games[i] = (data, board)
    return games


def _prefix(data):
    return [step["uci"] for step in data["moves"][: data["opening_plies"]]]


def _engine(stack, executable):
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP") if k in os.environ}
    referee = stack.enter_context(
        chess.engine.SimpleEngine.popen_uci(executable, env=env, timeout=30)
    )
    referee.configure({"Threads": 1, "Hash": 16})
    return referee


def _exposure(board, repeated):
    """A type can be taken on some replies and can be protected by other choices."""
    ever, always = set(), PIECES.copy()
    # Claims on the *next* move require at least one earlier repeated position or
    # a clock of 98 now. Preserve full history only for such positions.
    check_draw = repeated or board.halfmove_clock >= 98
    for move in board.legal_moves:
        child = board.copy(stack=check_draw)
        child.push(move)
        exposed = {compare13._captured(child, m) for m in child.generate_legal_captures()}
        if exposed and (
            child.is_insufficient_material() or check_draw and child.outcome(claim_draw=True)
        ):
            exposed.clear()
        ever |= exposed
        always &= exposed
    return sorted(ever - always)


def _grade(data, board, referee, nodes):
    rows, seen = [], set()
    repeated = False
    cursor = chess.Board()
    for i, (step, move) in enumerate(zip(data["moves"], board.move_stack, strict=True)):
        key = tuple(cursor.fen().split()[:4])
        repeated = repeated or key in seen
        seen.add(key)
        if step["uci"] != move.uci() or (step["actor"] == "opening") != (i < data["opening_plies"]):
            raise ValueError("inconsistent opening or move")
        if step["actor"] == "opening":
            row = dict(
                ply=i + 1,
                side="white" if cursor.turn else "black",
                uci=move.uci(),
                san=cursor.san(move),
                loss_cp=None,
                alternative=None,
            )
        else:
            row = judge12._row(referee, cursor, move, nodes)
            row.update(exposed=[], dropped=None)
            if row["loss_cp"] is not None:
                row["exposed"] = _exposure(cursor, repeated)
                if row["loss_cp"] >= judge12.BLUNDER and i + 1 < len(board.move_stack):
                    child = cursor.copy(stack=False)
                    child.push(move)
                    row["dropped"] = compare13._captured(child, board.move_stack[i + 1])
                    row["reply_round"] = data["moves"][i + 1]["round"]
        row.update(actor=step["actor"], round=step["round"], game=data["id"])
        rows.append(row)
        cursor.push(move)
    return rows


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _cache(folder, game, protocol, open_engine):
    data, board = game
    path = folder / "judge.json"
    identity = dict(
        format=CACHE,
        pgn_sha256=compare13._sha(folder / "game.pgn"),
        ledger_sha256=compare13._sha(folder / "match.json"),
        **protocol,
    )
    if path.exists() or path.is_symlink():
        if path.is_symlink():
            raise ValueError("refusing linked review")
        old = json.loads(path.read_bytes())
        if old.get("format") != CACHE:
            raise ValueError("refusing to overwrite an unrelated review")
        if all(old.get(k) == v for k, v in identity.items()):
            checksum = old.pop("checksum", None)
            if checksum != _digest(old):
                raise ValueError("damaged game review")
            return old
    referee = open_engine()
    rows = _grade(data, board, referee, protocol["nodes_per_search"])
    report = dict(
        **identity,
        engine=referee.id["name"],
        players={c: data[c] for c in ("white", "black")},
        result=data["result"],
        opening_plies=data["opening_plies"],
        summary=judge12.summarize(rows),
        rows=rows,
    )
    if identity["ledger_sha256"] != compare13._sha(folder / "match.json") or identity[
        "pgn_sha256"
    ] != compare13._sha(folder / "game.pgn"):
        raise ValueError("game changed during analysis")
    arena12.write(
        path,
        json.dumps(dict(**report, checksum=_digest(report)), ensure_ascii=False, allow_nan=False)
        + "\n",
    )
    return report


def _reference(row):
    return [row["game"], row["ply"]]


def _across(rows):
    """All games run concurrently. Only earlier rounds in other games provide evidence."""
    positions, drops = defaultdict(list), defaultdict(list)
    decisions = [r for r in rows if r["loss_cp"] is not None]
    for row in sorted(decisions, key=lambda r: (r["round"], r["game"], r["ply"])):
        key = row["actor"], tuple(row["fen"].split()[:4])
        history = [
            r for r in positions[key] if r["game"] != row["game"] and r["round"] < row["round"]
        ]
        row.update(cross_memory=None, repeat_major=None, drop_opportunities={})
        if history:
            prev = history[-1]
            row["reference"] = _reference(prev)
            same = prev["uci"] == row["uci"]
            row["cross_memory"] = row["counterfactual"] and same == prev["counterfactual"]
            errors = [r for r in history if r["loss_cp"] >= judge12.BLUNDER]
            if errors:
                row["errors"] = [_reference(r) for r in errors]
                row["repeat_major"] = any(r["uci"] == row["uci"] for r in errors)
        for piece in row["exposed"]:
            prior = next(
                (
                    r
                    for r in reversed(drops[row["actor"], piece])
                    if r["game"] != row["game"] and r["reply_round"] < row["round"]
                ),
                None,
            )
            if prior:
                row["drop_opportunities"][piece] = _reference(prior)
        positions[key].append(row)
        if row["dropped"]:
            drops[row["actor"], row["dropped"]].append(row)


def _cost(steps, successes):
    def total(key):
        values = [s.get(key) for s in steps]
        return sum(values) if values and all(map(compare13._number, values)) else None

    totals = {key: total(key) for key in ("cpu_s", "leaves", "seconds", "hits")}
    searches = [s.get("search") or {} for s in steps]
    totals["nodes"] = (
        sum(search["nodes"] for search in searches)
        if searches and all("nodes" in search for search in searches)
        else None
    )
    runs = []
    for step in steps:
        record = step.get("meter") or {}
        start, stop = record.get("start"), record.get("stop")
        energy = meter.interval(start, stop)
        if energy != step.get("joules"):
            raise ValueError("unwitnessed joules")
        if energy is not None:
            runs.append((start, stop, 0))
    runs.sort(key=lambda r: r[0]["monotonic_ns"])
    totals["joules"] = meter.pool(runs)["package_joules"] if len(runs) == len(steps) else None
    deep = [s["iterations"] for s in searches if len(s.get("iterations", ())) >= 2]
    return dict(
        decisions=len(steps),
        successes=successes,
        measured=len(runs),
        total=totals,
        per_success={
            k: v / successes if v is not None and successes else None for k, v in totals.items()
        },
        depth_counts=dict(Counter(str(s["depth"]) for s in steps if s.get("depth") is not None)),
        decisions_with_hits=sum(bool(s["hits"]) for s in steps)
        if totals["hits"] is not None
        else None,
        changed=[sum(it[0][1] != it[-1][1] for it in deep), len(deep)],
    )


def _summary(games, role):
    points = [game["points"][role] for game in games]
    own = [row for game in games for row in game["rows"] if row["actor"] == role]
    steps = [step for game in games for step in game["steps"] if step["actor"] == role]
    choices = [r for r in own if r["loss_cp"] is not None]
    judge = {k: judge12._count(r[k] for r in choices) for k in judge12.DEFINITIONS}
    major = [r for r in choices if r["loss_cp"] >= judge12.BLUNDER]
    across = dict(
        memory=judge12._count(r["cross_memory"] for r in choices),
        repeat_major=judge12._count(r["repeat_major"] for r in choices),
        still_major=sum(bool(r["repeat_major"]) for r in major),
        repeat_drop=judge12._count(
            r["dropped"] == piece for r in choices for piece in r["drop_opportunities"]
        ),
    )
    return dict(
        wins=points.count(1),
        draws=points.count(0.5),
        losses=points.count(0),
        win_rate=[points.count(1), len(points)],
        points=sum(points),
        score=[sum(points), len(points)],
        judge=judge,
        across=across,
        major=[len(major), len(choices)],
        cost=_cost(steps, judge["counterfactual"][0]),
    )


def _pairs(games):
    indexed = {g["id"]: g for g in games}
    pairs = []
    for start in range(1, COUNT + 1, 2):
        played = [indexed[i] for i in (start, start + 1) if i in indexed]
        if not played:
            continue
        complete = len(played) == 2
        score = sum(g["points"]["tcfd"] for g in played) if complete else None
        winner = None if not complete else "tcfd" if score > 1 else "agent" if score < 1 else "draw"
        pairs.append(
            dict(
                pair=(start + 1) // 2,
                opening=played[0]["opening"],
                games=[g["id"] for g in played],
                complete=complete,
                tcfd_points=score,
                agent_points=2 - score if complete else None,
                winner=winner,
            )
        )
    done = [p for p in pairs if p["complete"]]
    paired = dict(complete=len(done))
    for role, other in (("tcfd", "agent"), ("agent", "tcfd")):
        totals = Counter(p["winner"] for p in done)
        paired[role] = dict(
            wins=totals[role],
            draws=totals["draw"],
            losses=totals[other],
            score=[sum(p[f"{role}_points"] for p in done), 2 * len(done)],
        )
    return pairs, paired


def _assemble(records, protocol):
    games = []
    for data, report in records:
        color = data["tcfd_color"]
        result = data["result"]
        score = 0.5 if result == "1/2-1/2" else int((result == "1-0") == (color == "white"))
        rows = []
        for r, step in zip(report["rows"], data["moves"], strict=True):
            if r["actor"] == "opening":
                continue
            row = {k: v for k, v in r.items() if k != "branches"}
            row.update({k: step.get(k) for k in ("cpu_s", "leaves", "depth", "hits", "joules")})
            rows.append(row)
        games.append(
            dict(
                id=data["id"],
                opening=data["opening"],
                opening_plies=data["opening_plies"],
                tcfd_color=color,
                result=result,
                termination=data["termination"],
                points=dict(tcfd=score, agent=1 - score),
                plies=len(data["moves"]),
                pgn_sha256=report["pgn_sha256"],
                ledger_sha256=report["ledger_sha256"],
                rows=rows,
                steps=data["moves"],
            )
        )
    _across([row for game in games for row in game["rows"]])
    summary = {r: _summary(games, r) for r in ROLES}
    by_color = {
        color: {
            r: _summary([g for g in games if (g["tcfd_color"] == color) == (r == "tcfd")], r)
            for r in ROLES
        }
        for color in ("white", "black")
    }
    pairs, paired = _pairs(games)
    for game in games:
        game["summary"] = {r: _summary([game], r) for r in ROLES}
        del game["steps"]
    return dict(
        format=FORMAT,
        protocol=protocol,
        planned=COUNT,
        completed=len(games),
        complete=len(games) == COUNT,
        summary=summary,
        by_color=by_color,
        pairs=pairs,
        paired=paired,
        games=games,
        definitions={
            **judge12.DEFINITIONS,
            "cost": "全部自主著成本除以非強制且損失不超過 50 cp 的著數。缺測為 null。",
            "seconds": "子代理的秒數為各局等待外部回覆的牆鐘時間，包含重疊時段。",
            "changed": "完成兩輪以上搜尋時，最後一輪改變第一輪首選的次數與機會。",
            "across": "只用同角色在其他已完成棋局較早回合的行為。統計不能證明有內部記憶。",
            "pair": "同一開局互換棋色，兩局全部結束後合計積分。勝 1 分，和 0.5 分，負 0 分。",
        },
    )


def review(folder, engine=None, *, nodes=NODES, partial=False):
    if type(nodes) is not int or not 1000 <= nodes <= 1_000_000:
        raise ValueError("expected 1,000 to 1,000,000 nodes")
    root = Path(folder)
    finished = _finished(root, partial)
    protocol = dict(nodes_per_search=nodes, threads=1, hash_mib=16, chess=chess.__version__)
    records = []
    if finished:
        executable = judge12.find_engine(engine)
        protocol["engine_sha256"] = compare13._sha(Path(executable))
        with ExitStack() as stack:
            referee = None

            def open_engine():
                nonlocal referee
                if referee is None:
                    referee = _engine(stack, executable)
                return referee

            for i, game in finished.items():
                scores = _cache(root / f"game{i}", game, protocol, open_engine)
                records.append((game[0], scores))
        protocol["engine"] = records[0][1]["engine"]
    return _assemble(records, protocol)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--engine", default=os.getenv("STOCKFISH_EXECUTABLE"))
    parser.add_argument("--nodes", type=int, default=NODES)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.out.is_symlink() or (
            args.out.exists() and json.loads(args.out.read_bytes()).get("format") != FORMAT
        ):
            raise ValueError("choose a new report path")
        report = review(args.dir, args.engine, nodes=args.nodes, partial=args.partial)
        arena12.write(
            args.out, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    except (OSError, ValueError, TypeError, KeyError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(completed=report["completed"], summary=report["summary"], paired=report["paired"])
        )
    )


if __name__ == "__main__":
    main()
