"""Paired post-game test at preselected agent turns. --predict never consults scores."""

import argparse
import json
import os
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import chess
import chess.engine

from . import arena12, arena14, chess12, compare13, judge12, review14, strategy13, strategy14

ROUNDS = (6, 12, 18, 24)
POLICIES = ("13", "14", "14_capped", "agent")
FORMAT = "tcfd14-transfer-v1"
PREDICTION = "tcfd14-transfer-prediction-v1"
HERE = Path(__file__).parent


def _identity():
    files = ("strategy13.py", "strategy14.py", "chess12.py", "retained14.json", "influence14.json")
    return dict(
        format=PREDICTION,
        seed=21,
        limit=strategy14.BUDGET,
        chess=chess.__version__,
        sources={file: compare13._sha(HERE / file) for file in files},
    )


def _players():
    retained = json.loads((HERE / "retained14.json").read_bytes())
    return strategy13.Player(21, retained), strategy14.Player(21, retained)


def _decision(player, board, **options):
    move = player.choose(board.copy(), **options)
    meta = player.last
    if move not in board.legal_moves or move.uci() != meta["move"]:
        raise ValueError("invalid prediction")
    return dict(
        uci=move.uci(),
        leaves=meta["leaves"],
        depth=meta["depth"],
        hits=meta["hits"],
        budget=options.get("budget"),
    )


def _predict(board, old, new):
    baseline = _decision(old, board)
    full = _decision(new, board, budget=strategy14.BUDGET)
    limit = max(1, min(strategy14.BUDGET, baseline["leaves"]))
    matched = full.copy() if limit == strategy14.BUDGET else _decision(new, board, budget=limit)
    return {"13": baseline, "14": full, "14_capped": matched}


def _check(choices, board):
    if set(choices) != set(POLICIES[:-1]):
        raise ValueError("incomplete prediction")
    for policy, decision in choices.items():
        move = chess12._validate(board, decision["uci"])
        leaves = decision["leaves"]
        if type(leaves) is not int or leaves < 0:
            raise ValueError("invalid leaf count")
        if policy != "13":
            cap = strategy14.BUDGET
            if policy == "14_capped":
                cap = max(1, min(cap, choices["13"]["leaves"]))
            if decision["budget"] != cap or leaves > cap:
                raise ValueError("leaf cap exceeded")
        if choices["13"]["leaves"] == 0 and policy != "14":
            child = board.copy()
            child.push(move)
            if not chess12.outcome(child):
                raise ValueError("the budget floor is reserved for terminal moves")


def _load_or_predict(directory, info, number, turn, board, players):
    path = directory / f"game{number}-r{turn}.json"
    prefix = tuple(m.uci() for m in board.move_stack)
    key = review14._digest([info, number, turn, prefix])
    if path.is_symlink():
        raise ValueError("linked prediction")
    if path.exists():
        previous = json.loads(path.read_bytes())
        if previous.get("format") != PREDICTION:
            raise ValueError("unrelated file in the prediction cache")
        if previous.get("key") == key:
            if previous.pop("checksum", None) != review14._digest(previous):
                raise ValueError("damaged prediction")
            choices = previous["choices"]
            _check(choices, board)
            return choices, prefix, True
    choices = _predict(board, *players())
    _check(choices, board)
    item = dict(format=PREDICTION, key=key, choices=choices)
    arena12.write(
        path, json.dumps(dict(**item, checksum=review14._digest(item)), allow_nan=False) + "\n"
    )
    return choices, prefix, False


def _collect(games, directory):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = _identity()
    players = cache(_players)
    rows = []
    forced = []
    reused = 0
    for number, (data, game) in games.items():
        if data["id"] != number:
            raise ValueError("incorrect game number")
        board = chess.Board()
        for step, move in zip(data["moves"], game.move_stack, strict=True):
            turn = step["round"]
            if step["actor"] == "agent" and turn in ROUNDS:
                if board.legal_moves.count() == 1:
                    forced.append([number, turn])
                else:
                    choices, prefix, hit = _load_or_predict(
                        directory, info, number, turn, board, players
                    )
                    reused += hit
                    # Only attach the real answer AFTER the board-only player calls.
                    choices["agent"] = dict(uci=move.uci(), leaves=None)
                    rows.append(
                        dict(
                            game=number,
                            round=turn,
                            ply=board.ply() + 1,
                            prefix=prefix,
                            side="white" if board.turn else "black",
                            fen=board.fen(),
                            choices=choices,
                        )
                    )
            board.push(move)
    return dict(identity=info, rows=rows, forced=forced), reused


def predict(folder, directory):
    """Only read committed ledger moves. No PGN, judge reports, or engine access."""
    games = {}
    for number in arena14.IDS:
        path = Path(folder) / f"game{number}"
        if (path / "match.json").is_file():
            games[number] = arena14.load(path)
    predictions, hits = _collect(games, Path(directory))
    return dict(eligible=len(predictions["rows"]), forced=len(predictions["forced"]), reused=hits)


def _board(case):
    board = chess.Board()
    for uci in case["prefix"]:
        board.push_uci(uci)
    return board


def _archived(folder, protocol):
    """Read only a matching, completed final review. Never update the live scorecard."""
    path = folder / "judge.json"
    if not path.exists():
        return None
    report = json.loads(path.read_bytes())
    if (
        report.get("format") != review14.CACHE
        or report.pop("checksum", None) != review14._digest(report)
        or report["ledger_sha256"] != compare13._sha(folder / "match.json")
        or report["pgn_sha256"] != compare13._sha(folder / "game.pgn")
    ):
        raise ValueError("unmatched game review")
    if any(report.get(k) != v for k, v in protocol.items()):
        return None
    return report


def _score(root, rows, engine):
    executable = judge12.find_engine(engine)
    protocol = dict(
        engine_sha256=compare13._sha(Path(executable)),
        chess=chess.__version__,
        nodes_per_search=review14.NODES,
        threads=1,
        hash_mib=16,
    )
    known, ratings, index = {}, [], {}
    names = set()

    @cache
    def archive(number):
        return _archived(root / f"game{number}", protocol)

    for case in rows:
        report = archive(case["game"])
        if report is None:
            continue
        board = _board(case)
        uci = case["choices"]["agent"]["uci"]
        row = report["rows"][case["ply"] - 1]
        compare13._validate_row(row, board, board.parse_uci(uci))
        names.add(report["engine"])
        known[case["prefix"], uci] = dict(source=f"game{case['game']}", row=row)
    with ExitStack() as stack:
        referee = None
        for case in rows:
            board = _board(case)
            for item in case["choices"].values():
                key = case["prefix"], item["uci"]
                if key not in index:
                    evaluation = known.get(key)
                    if evaluation is None:
                        if referee is None:
                            referee = review14._engine(stack, executable)
                            names.add(referee.id["name"])
                        move = board.parse_uci(item["uci"])
                        row = judge12._row(referee, board, move, review14.NODES)
                        compare13._validate_row(row, board, move)
                        evaluation = dict(source="transfer", row=row)
                    index[key] = len(ratings)
                    ratings.append(evaluation)
                row = ratings[index[key]]["row"]
                item.update(
                    evaluation=index[key],
                    san=row["san"],
                    loss_cp=row["loss_cp"],
                    success=row["loss_cp"] <= judge12.GOOD,
                    major=row["loss_cp"] >= judge12.BLUNDER,
                )
    if len(names) > 1:
        raise ValueError("inconsistent engine names")
    protocol["engine"] = next(iter(names), None)
    return ratings, protocol


def _summary(rows):
    result = {}
    for policy in POLICIES:
        choices = [r["choices"][policy] for r in rows]
        passed = sum(c["success"] for c in choices)
        leaves = sum(c["leaves"] for c in choices) if choices and policy != "agent" else None
        result[policy] = dict(
            success=[passed, len(rows)],
            major=[sum(c["major"] for c in choices), len(rows)],
            leaves=leaves,
            leaves_per_success=leaves / passed if passed and leaves is not None else None,
        )
    return result


def evaluate(folder, directory, engine=None):
    root = Path(folder)
    status = root / "status.json"
    if status.exists() and json.loads(status.read_bytes())["state"] != "over":
        raise ValueError("the tournament is not finished")
    games = review14._finished(root, partial=False)
    if set(games) != set(arena14.IDS):
        raise ValueError("the tournament is incomplete")
    predictions, _ = _collect(games, Path(directory))
    rows = predictions["rows"]
    # Freeze every decision before inspecting even the first archived referee score.
    ratings, protocol = _score(root, rows, engine)
    new = [e["row"] for e in ratings if e["source"] == "transfer"]
    return dict(
        format=FORMAT,
        **predictions,
        protocol=protocol,
        rounds=ROUNDS,
        summary=_summary(rows),
        by_round={str(n): _summary([c for c in rows if c["round"] == n]) for n in ROUNDS},
        by_color={
            side: _summary([c for c in rows if c["side"] == side]) for side in ("white", "black")
        },
        hashes={str(n): compare13._sha(root / f"game{n}" / "match.json") for n in games},
        evaluations=ratings,
        work=dict(
            eligible=len(rows),
            forced=len(predictions["forced"]),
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
    parser.add_argument("--predict", action="store_true", help="only cache board decisions")
    args = parser.parse_args(argv)
    try:
        target = args.out.resolve()
        directory = target.with_suffix(".predictions")
        if (
            args.out.is_symlink()
            or directory.is_symlink()
            or target.is_relative_to(args.dir.resolve())
        ):
            raise ValueError("use a separate output location outside the arena")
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
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
