"""Compare 14, 15, 16 and the agent on identical regular-game positions before judging.

--predict only caches replays of committed agent decisions. It can run repeatedly
during play. --sample-only restricts the prepass to agent turns 6, 12, 18 and 24.
--follow waits for the completion of the regular games, excluding rematches.
A separate invocation after the tournament scores the frozen choices.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np

from . import (
    arena12,
    arena16,
    chess12,
    compare13,
    judge12,
    meter15,
    review14,
    review16,
    strategy14,
    strategy15,
    strategy16,
    transfer14,
)

GAMES = arena16.IDS
ROUNDS = (6, 12, 18, 24)
LIMITS = {"14": strategy14.BUDGET, "15": strategy15.BUDGET, "16": strategy16.BUDGET}
POLICIES = (*LIMITS, "agent")
FORMAT = "tcfd16-transfer-v1"
PREDICTION = "tcfd16-transfer-prediction-v1"
HERE = Path(__file__).parent
DRAWS, SEED, MARGIN = 20_000, 1521, 0.05


def _identity(model):
    files = (
        "strategy13.py",
        "strategy14.py",
        "strategy15.py",
        "strategy16.py",
        "budget16.py",
        "chess12.py",
        "retained14.json",
        "influence14.json",
        "arena15.py",
        "arena16.py",
        "duel13.py",
        "meter15.py",
        "transfer16.py",
    )
    return dict(
        format=PREDICTION,
        seed=21,
        limits=LIMITS,
        chess=chess.__version__,
        numpy=np.__version__,
        sources={file: compare13._sha(HERE / file) for file in files},
        model_sha256={name: compare13._sha(model / name) for name in ("path.npz", "risk.npz")},
    )


@lru_cache(maxsize=1)
def _players(model, identity):
    """Each worker keeps one frozen set of policies for this model snapshot."""
    return {
        "14": strategy14.Player(),
        "15": strategy15.Player(model=model),
        "16": strategy16.Player(model=model),
    }


def _decision(player, board, limit):
    move, item = arena16._decision(player, board)
    meta = item.pop("search")
    if move.uci() != meta["move"]:
        raise ValueError("inconsistent search decision")
    return dict(
        **item,
        uci=move.uci(),
        budget=limit,
        nodes=meta["nodes"],
        reads=meta.get("reads", 0),
        changed=meta.get("changed", 0),
        uncertainty=meta.get("uncertainty"),
        dynamic=meta.get("dynamic"),
        reserve=meta.get("reserve"),
    )


def _check(choices, board):
    if choices.keys() != LIMITS.keys():
        raise ValueError("incomplete prediction")
    for policy, move in choices.items():
        uci = chess12._validate(board, move["uci"])
        if uci.uci() != move["uci"]:
            raise ValueError("non-canonical decision")
        for key in ("leaves", "depth", "nodes", "hits", "reads", "changed"):
            if type(move[key]) is not int or move[key] < 0:
                raise ValueError(f"invalid {key}")
        if move["budget"] != LIMITS[policy] or move["leaves"] > LIMITS[policy]:
            raise ValueError("leaf cap exceeded")
        if move["leaves"] == 0:
            child = board.copy()
            child.push(uci)
            if not child.is_checkmate():
                raise ValueError("zero work requires immediate mate")
        if type(move["workers"]) is not int or move["workers"] < 1:
            raise ValueError("invalid worker count")
        if not all(compare13._number(move[k]) for k in ("cpu_s", "seconds")):
            raise ValueError("invalid duration")
        measured = meter15.interval(**move["meter"])
        if (
            measured != move["energy"]
            or measured["elapsed_s"] is None
            or measured["cpu_joules"] != move["joules"]
        ):
            raise ValueError("invalid meter witness")


def _replay(work):
    """Only the previous plies go to a worker. Never the agent response or later moves."""
    directory, model, fingerprint, number, turn, prefix, jobs = work
    path = directory / f"game{number}-r{turn}.json"
    key = review14._digest([fingerprint, number, turn, prefix])
    board = chess.Board()
    for uci in prefix:
        board.push_uci(uci)
    if path.is_symlink():
        raise ValueError("linked prediction")
    if path.exists():
        item = json.loads(path.read_bytes())
        if item.get("format") != PREDICTION:
            raise ValueError("unrelated file in prediction cache")
        if item.pop("checksum", None) != review14._digest(item):
            raise ValueError("damaged prediction")
        if item["key"] == key:
            _check(item["choices"], board)
            return item["choices"], True

    # Rotate the first policy independently of the actual answer.
    players = _players(model, fingerprint)
    offset = (number + turn) % len(LIMITS)
    order = list(LIMITS)
    choices = {
        policy: dict(workers=jobs, **_decision(players[policy], board, LIMITS[policy]))
        for policy in order[offset:] + order[:offset]
    }
    _check(choices, board)
    item = dict(format=PREDICTION, key=key, choices=choices)
    item["checksum"] = review14._digest(item)
    arena12.write(path, json.dumps(item, allow_nan=False) + "\n")
    return choices, False


def _cases(data, game, sample_only=False):
    """Forced decisions count toward the game-local agent clock."""
    board = chess.Board()
    turn = 0
    for step, move in zip(data["moves"], game.move_stack, strict=True):
        if step["uci"] != move.uci():
            raise ValueError("inconsistent ledger")
        if step["actor"] == "agent":
            turn += 1
            if not sample_only or turn in ROUNDS:
                yield turn, step, board
        board.push(move)


def _collect(games, directory, model, info, jobs, pool, sample_only):
    fingerprint = review14._digest(info)
    rows, work, forced, originals = [], [], [], []
    for number, (data, game) in games.items():
        if data["id"] != number or data["phase"] != "regular" or number not in GAMES:
            raise ValueError("expected a regular game")
        for turn, step, board in _cases(data, game, sample_only):
            if board.legal_moves.count() == 1:
                forced.append([number, turn])
                continue
            prefix = tuple(m.uci() for m in board.move_stack)
            work.append((directory, model, fingerprint, number, turn, prefix, jobs))
            originals.append(step)
            rows.append(
                dict(
                    game=number,
                    opening=data["opening"],
                    round=turn,
                    batch=step["round"],
                    ply=board.ply() + 1,
                    prefix=prefix,
                    side="white" if board.turn else "black",
                    fen=board.fen(),
                )
            )
    run = pool.map if pool is not None else map
    for row, step, (choices, hit) in zip(rows, originals, run(_replay, work), strict=True):
        choices["agent"] = dict(
            uci=step["uci"], leaves=None, cpu_s=step.get("cpu_s"), seconds=step.get("seconds")
        )
        row.update(choices=choices, reused=hit)
    if info != _identity(model):
        raise ValueError("prediction inputs changed during replay")
    return dict(identity=info, rows=rows, forced=forced)


def _destination(root, directory, jobs):
    if directory.is_symlink() or directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("prediction cache must be outside the arena")
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    if jobs == 1:
        return nullcontext()
    # The first submission occurs under the writer lock. Do not let forked children
    # inherit the descriptor and keep the parent from reacquiring it at the next poll.
    return ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"))


def predict(folder, directory, *, sample_only=False, jobs=1, follow=False):
    """Incremental ledger-only replay, including positions in still-active games."""
    root, directory = Path(folder), Path(directory)
    model = root / "model"
    info = _identity(model)
    snapshots = {}
    with _destination(root, directory, jobs) as pool:
        while True:
            # Skip unchanged ledgers while following. Hash instead of trusting mtime,
            # and read only committed positions using the arena's snapshot validator.
            games = {}
            for number in GAMES:
                folder = root / f"game{number}"
                path = folder / "match.json"
                if not path.is_file():
                    if number in snapshots:
                        raise ValueError("missing ledger during replay")
                    continue
                digest = compare13._sha(path)
                if number in snapshots and snapshots[number]["digest"] == digest:
                    continue
                games[number] = arena16.load(folder)
                snapshots[number] = dict(digest=digest, over=games[number][0]["state"] == "over")
            if games:
                if info != _identity(model):
                    raise ValueError("prediction inputs changed during replay")
                with arena12.exclusive(directory):
                    result = _collect(games, directory, model, info, jobs, pool, sample_only)
                for number in games:
                    rows = [r for r in result["rows"] if r["game"] == number]
                    snapshots[number].update(
                        eligible=len(rows),
                        forced=sum(g == number for g, _ in result["forced"]),
                        reused=sum(r["reused"] for r in rows),
                    )
            counts = {
                k: sum(s[k] for s in snapshots.values()) for k in ("eligible", "forced", "reused")
            }
            done = sum(s["over"] for s in snapshots.values())
            if not follow or done == len(GAMES):
                return counts
            if games:
                print(json.dumps(dict(**counts, finished=done)), flush=True)
            time.sleep(10)


def _summary(rows):
    result = {}
    for policy in POLICIES:
        choices = [r["choices"][policy] for r in rows]
        passed = sum(c["success"] for c in choices)
        total = {}
        for key in ("leaves", "nodes", "hits", "reads", "changed", "seconds", "cpu_s"):
            values = [item.get(key) for item in choices]
            total[key] = sum(values) if values and all(map(compare13._number, values)) else None
        measured, coverage = review16._energy(choices)
        # Package sensors are shared. Do not attribute concurrent power to one policy.
        parallel = any(item.get("workers", 1) > 1 for item in choices)
        total.update(dict.fromkeys(measured) if parallel else measured)
        normalized = {k: v / passed if passed and v is not None else None for k, v in total.items()}
        result[policy] = dict(
            success=[passed, len(rows)],
            major=[sum(c["major"] for c in choices), len(rows)],
            leaves=total["leaves"],
            leaves_per_success=normalized["leaves"],
            cpu_s=total["cpu_s"],
            cpu_s_per_success=normalized["cpu_s"],
            cost=dict(total=total, per_success=normalized, coverage=coverage, parallel=parallel),
        )
    return result


def _bootstrap(rows):
    """Resample whole games jointly, retaining the decision-weighted success estimand."""
    groups = {}
    for r in rows:
        counts = groups.setdefault(r["game"], [0] * (len(POLICIES) + 1))
        for i, policy in enumerate(POLICIES):
            counts[i] += int(r["choices"][policy]["success"])
        counts[-1] += 1
    result = dict(
        target="16 - 14",
        unit="game",
        clusters=len(groups),
        decisions=len(rows),
        seed=SEED,
        draws=DRAWS,
        margin=MARGIN,
        delta=None,
        ci95=None,
        lower95=None,
        noninferior=None,
        rates={},
    )
    if not rows:
        return result
    data = np.asarray([groups[n] for n in sorted(groups)], dtype=np.int64)
    a, b = POLICIES.index("16"), POLICIES.index("14")
    totals = data.sum(axis=0)
    result["delta"] = int(totals[a] - totals[b]) / len(rows)
    for i, policy in enumerate(POLICIES):
        result["rates"][policy] = dict(value=int(totals[i]) / len(rows), ci95=None)
    if len(groups) < 2:
        return result
    draws = np.random.default_rng(SEED).integers(len(data), size=(DRAWS, len(data)))
    counts = data[draws].sum(axis=1)
    for i, policy in enumerate(POLICIES):
        rates = counts[:, i] / counts[:, -1]
        result["rates"][policy]["ci95"] = np.quantile(rates, [0.025, 0.975]).tolist()
    # Subtract integer counts first so a difference exactly at the margin stays a tie.
    delta = (counts[:, a] - counts[:, b]) / counts[:, -1]
    lo, lower, hi = np.quantile(delta, [0.025, 0.05, 0.975]).tolist()
    result.update(ci95=[lo, hi], lower95=lower, noninferior=lower > -MARGIN, degenerate=lo == hi)
    return result


def _paired(rows):
    result = _bootstrap(rows)
    result["leave_one_opening_out"] = {
        label: _bootstrap([r for r in rows if r["opening"] != label])
        for label, _ in arena16.OPENINGS
    }
    return result


def _report(rows, forced, ratings, sample_only):
    indices = {c["evaluation"] for r in rows for c in r["choices"].values()}
    new = [ratings[i]["row"] for i in indices if ratings[i]["source"] == "transfer"]
    turns = ROUNDS if sample_only else sorted({r["round"] for r in rows} | {n for _, n in forced})
    return dict(
        summary=_summary(rows),
        paired=_paired(rows),
        by_round={str(n): _summary([r for r in rows if r["round"] == n]) for n in turns},
        by_color={
            side: _summary([r for r in rows if r["side"] == side]) for side in ("white", "black")
        },
        work=dict(
            eligible=len(rows),
            forced=len(forced),
            reused=sum(r["reused"] for r in rows),
            unavailable=len(ROUNDS) * len(GAMES) - len(rows) - len(forced) if sample_only else 0,
            unique_candidates=len(indices),
            new_ratings=len(new),
            engine_nodes=sum(b["nodes"] for r in new for b in r["branches"].values()),
        ),
    )


def evaluate(folder, directory, engine=None, *, jobs=1):
    """Freeze all three replays before opening any archived score or engine."""
    root, directory = Path(folder), Path(directory)
    if json.loads((root / "status.json").read_bytes())["state"] != "over":
        raise ValueError("the tournament is not finished")
    finished = review16._finished(root, partial=False)
    if not set(GAMES).issubset(finished):
        raise ValueError("incomplete regular series")
    games = {n: finished[n] for n in GAMES}
    hashes = {str(n): compare13._sha(root / f"game{n}" / "match.json") for n in games}
    model = root / "model"
    with _destination(root, directory, jobs) as pool, arena12.exclusive(directory):
        predictions = _collect(games, directory, model, _identity(model), jobs, pool, False)
    rows, forced = predictions["rows"], predictions["forced"]
    ratings, protocol = transfer14._score(root, rows, engine)
    if any(hashes[str(n)] != compare13._sha(root / f"game{n}" / "match.json") for n in games):
        raise ValueError("ledger changed during replay")
    sample = [r for r in rows if r["round"] in ROUNDS]
    sample_forced = [item for item in forced if item[1] in ROUNDS]
    return dict(
        format=FORMAT,
        **predictions,
        rounds=ROUNDS,
        hashes=hashes,
        protocol=dict(**protocol, success_max_cp=judge12.GOOD, major_min_cp=judge12.BLUNDER),
        evaluations=ratings,
        **_report(rows, forced, ratings, False),
        sample=_report(sample, sample_forced, ratings, True),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", default=os.getenv("STOCKFISH_EXECUTABLE"))
    parser.add_argument("--predict", action="store_true", help="only cache committed decisions")
    parser.add_argument("--sample-only", action="store_true", help="only pre-cache selected turns")
    parser.add_argument("--follow", action="store_true", help="poll regular games every 10 s")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes for position replay")
    args = parser.parse_args(argv)
    if not args.predict and (args.follow or args.sample_only):
        parser.error("--follow and --sample-only require --predict")
    try:
        target = args.out.resolve()
        directory = target.with_suffix(".predictions")
        if (
            args.out.is_symlink()
            or target.is_relative_to(args.dir.resolve())
            or directory == target
        ):
            raise ValueError("choose a separate report path outside the arena")
        if args.predict:
            result = predict(
                args.dir,
                directory,
                sample_only=args.sample_only,
                follow=args.follow,
                jobs=args.jobs,
            )
            print(json.dumps(result))
            return
        if target.exists():
            raise ValueError("choose a new report file")
        report = evaluate(args.dir, directory, args.engine, jobs=args.jobs)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (OSError, ValueError, KeyError, TypeError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(
                summary=report["summary"],
                paired=report["paired"],
                sample=report["sample"]["paired"],
            )
        )
    )


if __name__ == "__main__":
    main()
