"""Review finished games without feeding either player any referee measurements."""

import argparse
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.engine

from . import arena12, arena16, compare13, judge12, review14, review15
from .review15 import _energy as _energy
from .review15 import _over

CACHE = review14.CACHE
NODES = review14.NODES
COUNT = arena16.COUNT
VERSIONS = arena16.VERSIONS
ROLES = review14.ROLES
TELEMETRY = ("uncertainty", "dynamic", "budget", "peak", "probes", "static_hits")
FORMAT = "tcfd16-review-v1"


def _finished(root, partial=False):
    """Validate only match ledgers and PGNs. This entry point never reads a judge file."""
    root = Path(root)
    done = _over(root)
    if not done and not partial:
        raise ValueError("tournament not complete")
    games = {}
    if done:
        # Reuse the tournament's own slot, rematch-chain and playoff validation.
        records = arena16._series(root)
        if any(arena16._next(records)):
            raise ValueError("undecided series")
        candidates = enumerate(records, 1)
    else:

        def ready():
            for i in arena16.ids(root):
                folder = root / f"game{i}"
                if json.loads((folder / "match.json").read_bytes())["state"] == "over":
                    yield i, arena16.load(folder)

        candidates = ready()
    for i, (data, board) in candidates:
        if (
            i in games
            or data["id"] != i
            or data["state"] != "over"
            or data["result"] not in {"0-1", "1-0", "1/2-1/2"}
        ):
            raise ValueError("invalid completed game")
        if (root / f"game{i}" / "game.pgn").read_text(encoding="utf-8") != arena16.pgn(data, board):
            raise ValueError("mismatched PGN")
        games[i] = (data, board)
    return games


def _summary(games, role):
    """Keep the previous denominators and report only observed search telemetry."""
    result = review15._summary(games, role)
    own = [row for game in games for row in game["rows"] if row["actor"] == role]
    uncertainty = [row["uncertainty"] for row in own if row["uncertainty"] is not None]
    dynamic = [row["dynamic"] for row in own if row["dynamic"] is not None]
    result["cost"].update(
        uncertainty_mean=math.fsum(uncertainty) / len(uncertainty) if uncertainty else None,
        uncertainty_count=len(uncertainty),
        dynamic_branches=sum(dynamic) if dynamic else None,
        dynamic_counts=dict(Counter(str(x) for x in dynamic)),
    )
    return result


def _game(data, report):
    game = review15._game(data, report)
    for row in game["rows"]:
        search = data["moves"][row["ply"] - 1].get("search") or {}
        row.update({key: search.get(key) for key in TELEMETRY})
        value = row["uncertainty"]
        if value is not None and (not compare13._number(value) or value > 1):
            raise ValueError("invalid uncertainty")
        if row["dynamic"] is not None and (type(row["dynamic"]) is not int or row["dynamic"] < 0):
            raise ValueError("invalid dynamic count")
    return game


def _both(games):
    return {role: _summary(games, role) for role in ROLES}


def _by_version(games):
    return {str(v): _both([g for g in games if g["tcfd_version"] == v]) for v in VERSIONS}


def _official(games):
    """Report tiebreak wins without giving the drawn attempts any official points."""
    groups = {}
    for version in VERSIONS:
        own = [g for g in games if g["tcfd_version"] == version]
        decisive = [g for g in own if g["result"] != "1/2-1/2"]
        regular = [g for g in decisive if g["slot"] <= COUNT]
        extra = [g for g in decisive if g["slot"] > COUNT]
        points = sum(g["points"]["tcfd"] for g in regular)
        tie = points * 2 == len(regular)
        settled = len(regular) == COUNT // len(VERSIONS) and (not tie or bool(extra))
        totals = sum(g["points"]["tcfd"] for g in decisive)
        winner = "tcfd" if totals * 2 > len(decisive) else "agent"
        groups[str(version)] = dict(
            selected=[g["id"] for g in decisive],
            draw_attempts=len(own) - len(decisive),
            regular_score=[points, len(regular)],
            playoff=extra[0]["id"] if extra else None,
            winner=winner if settled else None,
            **_both(decisive),
        )
    return groups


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
    totals = Counter(p["winner"] for p in done)
    for role, other in (("tcfd", "agent"), ("agent", "tcfd")):
        paired[role] = dict(
            wins=totals[role],
            draws=totals["draw"],
            losses=totals[other],
            score=[sum(p[f"{role}_points"] for p in done), 2 * len(done)],
        )
    return pairs, paired


def _assemble(records, protocol, complete):
    games = [_game(data, report) for data, report in records]
    for version in VERSIONS:
        # Never attribute one controller's previous error to its competitor.
        review14._across([r for g in games if g["tcfd_version"] == version for r in g["rows"]])
    regular = [g for g in games if g["phase"] == "regular"]
    extras = [g for g in games if g["phase"] != "regular"]
    pairs, paired = _pairs(regular)
    paired["versions"] = {
        str(v): _pairs([g for g in regular if g["tcfd_version"] == v])[1] for v in VERSIONS
    }
    versions = {g["id"]: g["tcfd_version"] for g in regular}
    for pair in pairs:
        pair["tcfd_version"] = versions[pair["games"][0]]
    by_color = {
        color: {
            role: _summary(
                [g for g in games if (g["tcfd_color"] == color) == (role == "tcfd")], role
            )
            for role in ROLES
        }
        for color in ("white", "black")
    }
    report = dict(
        format=FORMAT,
        protocol=protocol,
        planned=COUNT,
        completed=len(games),
        complete=complete,
        regular_completed=len(regular),
        summary=_both(games),
        versions=_by_version(regular),
        tiebreak=_by_version(extras),
        all_versions=_by_version(games),
        official=_official(games),
        by_color=by_color,
        pairs=pairs,
        paired=paired,
        games=games,
        definitions={
            **judge12.DEFINITIONS,
            "versions": "首輪 30 局，勝 1 分、和 0.5 分、負 0 分。每版各 10 局。",
            "official": "各席取最後分出勝負的一局。重賽前的和棋另計，平手則加賽。",
            "tiebreak": "首輪以外所有已完賽的重賽和加賽。all_versions 含全部已完賽棋局。",
            "across": "同一版本與角色，只看其他已完成對局嚴格較早輪次。無法推斷內在記憶。",
            "cost": "所有自主著的成本除以達標決策數。預置開局排除，強制著不計達標。",
            "joules": "沿用 CPU 封裝焦耳。記憶體和 GPU 分列，缺測為 null。",
            "seconds": "子代理為等待外部回覆秒數，會跨局重疊。",
            "reranked": "路徑評估改變首選的次數與實際讀取的決策次數。",
            "uncertainty_mean": "各自主著最後一次不確定性讀值平均，含 0，略過缺測。",
            "uncertainty_count": "有不確定性讀值的自主著次數。",
            "dynamic_branches": "啟動縮減搜尋試探的分支總數，含未完成迭代。全缺測為 null。",
            "dynamic_counts": "單著縮減搜尋分支數對應的自主著次數，缺測不計。",
            "repetition_draws": "因重複局面和棋的局數與已完成局數。",
        },
    )
    for game in games:
        game["summary"] = _both([game])
        del game["steps"]
    return report


def review(folder, engine=None, *, nodes=NODES, partial=False):
    if type(nodes) is not int or not 1000 <= nodes <= 1_000_000:
        raise ValueError("expected 1,000 to 1,000,000 nodes")
    root = Path(folder)
    complete = _over(root)
    games = _finished(root, partial)
    protocol = dict(nodes_per_search=nodes, threads=1, hash_mib=16, chess=chess.__version__)
    records = []
    if games:
        exe = judge12.find_engine(engine)
        protocol["engine_sha256"] = compare13._sha(Path(exe))
        with ExitStack() as stack:
            referee = None

            def open_engine():
                nonlocal referee
                if referee is None:
                    referee = review14._engine(stack, exe)
                return referee

            for i, game in games.items():
                report = review14._cache(root / f"game{i}", game, protocol, open_engine)
                records.append((game[0], report))
        protocol["engine"] = records[0][1]["engine"]
    return _assemble(records, protocol, complete)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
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
            dict(
                completed=report["completed"],
                regular=report["regular_completed"],
                scores={k: v["tcfd"]["score"] for k, v in report["versions"].items()},
                winner={k: v["winner"] for k, v in report["official"].items()},
            )
        )
    )


if __name__ == "__main__":
    main()
