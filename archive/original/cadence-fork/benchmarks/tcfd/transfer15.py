"""Compare four choices on the same regular-game positions, before judging any move.

--predict only caches replays of committed agent decisions. It can run repeatedly
during play. A separate invocation after the tournament scores the frozen choices.
"""

import argparse
import json
import os
from functools import cache
from pathlib import Path

import chess
import chess.engine
import numpy as np

from . import (
    arena12,
    arena15,
    chess12,
    compare13,
    judge12,
    meter15,
    review14,
    review15,
    strategy14,
    strategy15,
    transfer14,
)

GAMES = arena15.IDS
ROUNDS = (6, 12, 18, 24)
LIMITS = {"14": strategy14.BUDGET, "14_half": strategy14.BUDGET // 2, "15": strategy15.BUDGET}
POLICIES = (*LIMITS, "agent")
FORMAT = "tcfd15-transfer-v1"
PREDICTION = "tcfd15-transfer-prediction-v1"
HERE = Path(__file__).parent
DRAWS, SEED, MARGIN = 20_000, 1521, 0.05


def _identity(model):
    files = (
        "strategy13.py",
        "strategy14.py",
        "strategy15.py",
        "chess12.py",
        "retained14.json",
        "influence14.json",
        "arena15.py",
        "duel13.py",
        "meter15.py",
        "transfer15.py",
    )
    return dict(
        format=PREDICTION,
        seed=21,
        limits=LIMITS,
        chess=chess.__version__,
        numpy=np.__version__,
        sources={file: compare13._sha(HERE / file) for file in files},
        model_sha256=compare13._sha(model / "path.npz"),
    )


def _players(model):
    return {
        "14": strategy14.Player(),
        "14_half": strategy14.Player(budget=LIMITS["14_half"]),
        "15": strategy15.Player(model=model),
    }


def _decision(player, board, limit):
    move, item = arena15._decision(player, board)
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
        if not all(compare13._number(move[k]) for k in ("cpu_s", "seconds")):
            raise ValueError("invalid duration")
        measured = meter15.interval(**move["meter"])
        if (
            measured != move["energy"]
            or measured["elapsed_s"] is None
            or measured["cpu_joules"] != move["joules"]
        ):
            raise ValueError("invalid meter witness")


def _load_or_predict(directory, info, number, turn, board, players):
    path = directory / f"game{number}-r{turn}.json"
    prefix = tuple(m.uci() for m in board.move_stack)
    key = review14._digest([info, number, turn, prefix])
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
            return item["choices"], prefix, True
    # Rotate measurement order, independent of the game result or submitted move.
    offset = (number + ROUNDS.index(turn)) % len(LIMITS)
    order = list(LIMITS)
    choices = {
        name: _decision(players()[name], board, LIMITS[name])
        for name in order[offset:] + order[:offset]
    }
    _check(choices, board)
    item = dict(format=PREDICTION, key=key, choices=choices)
    item["checksum"] = review14._digest(item)
    arena12.write(path, json.dumps(item, allow_nan=False) + "\n")
    return choices, prefix, False


def _cases(data, game):
    """Count game-local agent decisions (including forced moves), not batches."""
    board = chess.Board()
    turn = 0
    for step, move in zip(data["moves"], game.move_stack, strict=True):
        if step["uci"] != move.uci():
            raise ValueError("inconsistent ledger")
        if step["actor"] == "agent":
            turn += 1
            if turn in ROUNDS:
                yield turn, step, board
        board.push(move)


def _collect(games, directory, model):
    info = _identity(model)
    players = cache(lambda: _players(model))
    rows, forced, reused = [], [], 0
    for number, (data, game) in games.items():
        if data["id"] != number or data["phase"] != "regular" or number not in GAMES:
            raise ValueError("expected a regular game")
        for turn, step, board in _cases(data, game):
            if board.legal_moves.count() == 1:
                forced.append([number, turn])
                continue
            choices, prefix, hit = _load_or_predict(directory, info, number, turn, board, players)
            reused += hit
            # The replay policies have seen no subsequent moves or original answer.
            choices["agent"] = dict(
                uci=step["uci"], leaves=None, cpu_s=step.get("cpu_s"), seconds=step.get("seconds")
            )
            rows.append(
                dict(
                    game=number,
                    round=turn,
                    batch=step["round"],
                    ply=board.ply() + 1,
                    prefix=prefix,
                    side="white" if board.turn else "black",
                    fen=board.fen(),
                    choices=choices,
                )
            )
    if info != _identity(model):
        raise ValueError("prediction inputs changed during replay")
    return dict(identity=info, rows=rows, forced=forced), reused


def _freeze(root, directory, games):
    directory = Path(directory)
    if directory.is_symlink() or directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("prediction cache must be outside the arena")
    with arena12.exclusive(directory):
        return _collect(games, directory, root / "model")


def predict(folder, directory):
    """Blind and incremental, including committed positions in still-active games."""
    root = Path(folder)
    games = {}
    for n in GAMES:
        path = root / f"game{n}"
        if (path / "match.json").is_file():
            games[n] = arena15.load(path)
    frozen, hits = _freeze(root, directory, games)
    return dict(eligible=len(frozen["rows"]), forced=len(frozen["forced"]), reused=hits)


def _summary(rows):
    result = {}
    for policy in POLICIES:
        choices = [r["choices"][policy] for r in rows]
        passed = sum(c["success"] for c in choices)
        total = {}
        for key in ("leaves", "nodes", "hits", "reads", "changed", "seconds", "cpu_s"):
            values = [item.get(key) for item in choices]
            total[key] = sum(values) if values and all(map(compare13._number, values)) else None
        measured, coverage = review15._energy(choices)
        total.update(measured)
        normalized = {k: v / passed if passed and v is not None else None for k, v in total.items()}
        result[policy] = dict(
            success=[passed, len(rows)],
            major=[sum(c["major"] for c in choices), len(rows)],
            leaves=total["leaves"],
            leaves_per_success=normalized["leaves"],
            cpu_s=total["cpu_s"],
            cpu_s_per_success=normalized["cpu_s"],
            cost=dict(total=total, per_success=normalized, coverage=coverage),
        )
    return result


def _paired(rows):
    """Resample whole games jointly, retaining the decision-weighted success estimand."""
    groups = {}
    for r in rows:
        counts = groups.setdefault(r["game"], [0] * (len(POLICIES) + 1))
        for i, policy in enumerate(POLICIES):
            counts[i] += int(r["choices"][policy]["success"])
        counts[-1] += 1
    result = dict(
        target="15 - 14",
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
    a, b = POLICIES.index("15"), POLICIES.index("14")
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


def evaluate(folder, directory, engine=None):
    """Freeze all three replays before opening any archived score or engine."""
    root = Path(folder)
    if json.loads((root / "status.json").read_bytes())["state"] != "over":
        raise ValueError("the tournament is not finished")
    finished = review15._finished(root, partial=False)
    if not set(GAMES).issubset(finished):
        raise ValueError("incomplete regular series")
    games = {n: finished[n] for n in GAMES}
    hashes = {str(n): compare13._sha(root / f"game{n}" / "match.json") for n in games}
    predictions, hits = _freeze(root, directory, games)
    rows = predictions["rows"]
    ratings, protocol = transfer14._score(root, rows, engine)
    if any(hashes[str(n)] != compare13._sha(root / f"game{n}" / "match.json") for n in games):
        raise ValueError("ledger changed during replay")
    new = [e["row"] for e in ratings if e["source"] == "transfer"]
    return dict(
        format=FORMAT,
        **predictions,
        rounds=ROUNDS,
        hashes=hashes,
        protocol=dict(**protocol, success_max_cp=judge12.GOOD, major_min_cp=judge12.BLUNDER),
        summary=_summary(rows),
        paired=_paired(rows),
        evaluations=ratings,
        by_round={str(n): _summary([r for r in rows if r["round"] == n]) for n in ROUNDS},
        by_color={
            side: _summary([r for r in rows if r["side"] == side]) for side in ("white", "black")
        },
        work=dict(
            eligible=len(rows),
            forced=len(predictions["forced"]),
            reused=hits,
            unavailable=len(ROUNDS) * len(games) - len(rows) - len(predictions["forced"]),
            unique_candidates=len(ratings),
            new_ratings=len(new),
            engine_nodes=sum(b["nodes"] for r in new for b in r["branches"].values()),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", default=os.getenv("STOCKFISH_EXECUTABLE"))
    parser.add_argument("--predict", action="store_true", help="only cache committed decisions")
    args = parser.parse_args(argv)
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
            print(json.dumps(predict(args.dir, directory)))
            return
        if target.exists():
            raise ValueError("choose a new report file")
        report = evaluate(args.dir, directory, args.engine)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (OSError, ValueError, KeyError, TypeError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(summary=report["summary"], paired=report["paired"])))


if __name__ == "__main__":
    main()
