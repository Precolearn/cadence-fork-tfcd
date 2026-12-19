"""Review finished games without feeding either player any referee measurements."""

import argparse
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.engine

from . import arena12, compare13, judge12, review14

CACHE = review14.CACHE
NODES = review14.NODES
COUNT = 20
VERSIONS = (14, 15)
ROLES = review14.ROLES
ENERGIES = ("cpu_joules", "dram_joules", "gpu_joules")
FORMAT = "tcfd15-review-v1"


def _over(root):
    status = root / "status.json"
    return status.is_file() and json.loads(status.read_bytes())["state"] == "over"


def _finished(root, partial=False):
    """Validate only match ledgers and PGNs. This entry point never reads a judge file."""
    from . import arena15

    root = Path(root)
    done = _over(root)
    if not done and not partial:
        raise ValueError("tournament not complete")
    games = {}
    if done:
        # Reuse the tournament's own slot, rematch-chain and playoff validation.
        records = arena15._series(root)
        if any(arena15._next(records)):
            raise ValueError("undecided series")
        candidates = enumerate(records, 1)
    else:

        def ready():
            for i in arena15.ids(root):
                folder = root / f"game{i}"
                if json.loads((folder / "match.json").read_bytes())["state"] == "over":
                    yield i, arena15.load(folder)

        candidates = ready()
    for i, (data, board) in candidates:
        if (
            i in games
            or data["id"] != i
            or data["state"] != "over"
            or data["result"] not in {"0-1", "1-0", "1/2-1/2"}
        ):
            raise ValueError("invalid completed game")
        if (root / f"game{i}" / "game.pgn").read_text(encoding="utf-8") != arena15.pgn(data, board):
            raise ValueError("mismatched PGN")
        games[i] = (data, board)
    return games


def _points(data):
    if data["result"] == "1/2-1/2":
        return 0.5
    return int((data["result"] == "1-0") == (data["tcfd_color"] == "white"))


def _energy(steps):
    """Pool each hardware domain separately. A missing interval invalidates its total."""
    from . import meter15

    runs = []
    for step in steps:
        if step.get("meter") is None:
            if step.get("joules") is not None or step.get("energy") is not None:
                raise ValueError("energy without meter readings")
            continue
        first, last = step["meter"]["start"], step["meter"]["stop"]
        result = meter15.interval(first, last)
        if step.get("energy") != result or step["joules"] != result["cpu_joules"]:
            raise ValueError("energy mismatch")
        runs.append((first["monotonic_ns"], last["monotonic_ns"], first, result))
    runs.sort(key=lambda r: r[0])
    sequential = all(a[1] <= b[0] for a, b in zip(runs, runs[1:], strict=False))
    amounts, counts = {}, {}
    for key in ENERGIES:
        available = [r for r in runs if compare13._number(r[3][key])]
        counts[key] = len(available)
        kind = key.removesuffix("_joules")
        sensors = {
            (
                tuple(sorted(r[2][kind + "_uj"])),
                tuple(sorted((r[2].get(kind + "_max_uj") or {}).items())),
            )
            for r in available
        }
        amounts[key] = (
            math.fsum(r[3][key] for r in available)
            if sequential and len(sensors) == 1 and len(available) == len(steps)
            else None
        )
    return amounts, counts


def _summary(games, role):
    # Preserve review14's denominators. Its legacy RAPL interval format is incompatible
    # with meter15, so validate the raw readings separately before adding joules.
    projected = [
        dict(g, steps=[dict(s, meter=None, joules=None) for s in g["steps"] if s["actor"] == role])
        for g in games
    ]
    result = review14._summary(projected, role)
    steps = [s for g in games for s in g["steps"] if s["actor"] == role]
    cost = result["cost"]
    amounts, coverage = _energy(steps)
    cost["measured"] = coverage["cpu_joules"]
    cost["coverage"] = coverage
    amounts["joules"] = amounts["cpu_joules"]
    for key, value in amounts.items():
        cost["total"][key] = value
        cost["per_success"][key] = (
            value / cost["successes"] if value is not None and cost["successes"] else None
        )
    reads = [s["search"] for s in steps if (s.get("search") or {}).get("reads", 0) > 0]
    cost["path_reads"] = sum(s["reads"] for s in reads) if role == "tcfd" and steps else None
    cost["reranked"] = [sum(bool(s["changed"]) for s in reads), len(reads)]
    result["repetition_draws"] = [
        sum(g["termination"] in ("threefold_repetition", "fivefold_repetition") for g in games),
        len(games),
    ]
    return result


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
        settled = len(regular) == COUNT // 2 and (not tie or bool(extra))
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


def _game(data, report):
    points = _points(data)
    rows = []
    for item, step in zip(report["rows"], data["moves"], strict=True):
        if item["actor"] == "opening":
            continue
        row = {k: v for k, v in item.items() if k != "branches"}
        row.update({k: step.get(k) for k in ("cpu_s", "leaves", "depth", "hits", "joules")})
        search = step.get("search") or {}
        row.update(
            nodes=search.get("nodes"),
            path_reads=search.get("reads"),
            reranked=search.get("changed"),
        )
        row.update({k: (step.get("energy") or {}).get(k) for k in ENERGIES})
        rows.append(row)
    fields = (
        "id",
        "opening",
        "opening_plies",
        "tcfd_color",
        "tcfd_version",
        "slot",
        "phase",
        "parent",
        "attempt",
        "result",
        "termination",
    )
    return dict(
        **{k: data[k] for k in fields},
        points=dict(tcfd=points, agent=1 - points),
        plies=len(data["moves"]),
        pgn_sha256=report["pgn_sha256"],
        ledger_sha256=report["ledger_sha256"],
        rows=rows,
        steps=data["moves"],
    )


def _assemble(records, protocol, complete):
    games = [_game(data, report) for data, report in records]
    for version in VERSIONS:
        # Never attribute one controller's previous error to its competitor.
        review14._across([r for g in games if g["tcfd_version"] == version for r in g["rows"]])
    regular = [g for g in games if g["phase"] == "regular"]
    extras = [g for g in games if g["phase"] != "regular"]
    pairs, paired = review14._pairs(regular)
    paired["versions"] = {
        str(v): review14._pairs([g for g in regular if g["tcfd_version"] == v])[1] for v in VERSIONS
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
            "versions": "首輪 20 局，勝 1 分、和 0.5 分、負 0 分。每版各 10 局。",
            "official": "各席取最後分出勝負的一局。重賽前的和棋另計，平手則加賽。",
            "tiebreak": "首輪以外所有已完賽的重賽和加賽。all_versions 含全部已完賽棋局。",
            "across": "同一版本與角色，只看其他已完成對局嚴格較早輪次。無法推斷內在記憶。",
            "cost": "所有自主著的成本除以達標決策數。預置開局排除，強制著不計達標。",
            "joules": "沿用 CPU 封裝焦耳。記憶體和 GPU 分列，缺測為 null。",
            "seconds": "子代理為等待外部回覆秒數，會跨局重疊。",
            "reranked": "路徑評估改變首選的次數與實際讀取的決策次數。",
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
