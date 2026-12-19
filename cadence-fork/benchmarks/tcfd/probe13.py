"""After all games, test frozen policies on exactly the same major White mistakes."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.engine

from . import chess12, compare13, judge12, strategy13

SOURCES = ("prior", "game1")
POLICIES = ("12", "13_empty", "13_memory1", "13_memory2", "13_memory1_shallow")


class _FirstLayer(strategy13.Player):
    """Copy the first layer's counters before the ordinary search extends any branches."""

    def choose(self, board):
        self.shallow = None
        move = super().choose(board)
        if self.shallow is None or self.shallow["uci"] != self.last["shallow"]:
            raise ValueError("missing initial choice")
        return move

    def _layer(self, game, origin):
        ranked = super()._layer(game, origin)
        if self.shallow is None:
            self.shallow = dict(
                uci=ranked[0][1].uci(), leaves=self.last["leaves"], hits=self.last["hits"], depth=2
            )
        return ranked


def _inputs(root):
    # Check that *all* games have ended before creating a player or starting Stockfish.
    prior = compare13._load(root / "prior", "12", prior=True)
    games = {"prior": prior}
    previous = prior
    for i, version in enumerate(compare13.ORDER, start=1):
        name = f"game{i}"
        game = compare13._load(root / name, version)
        if (
            game["steps"][0]["at"] <= previous["steps"][-1]["at"]
            or game["protocol"] != prior["protocol"]
        ):
            raise ValueError("mismatched chronology or referee")
        games[name] = previous = game

    memories = {}
    for key, name in (("memory1", "game2"), ("memory2", "game3")):
        path = root / name / "memory.json"
        state = json.loads(path.read_bytes())
        if compare13._sha(path) != games[name]["hashes"]["memory.json"]:
            raise ValueError("memory changed during audit")
        backup = root / f"{key}.json"
        if backup.exists() and json.loads(backup.read_bytes()) != state:
            raise ValueError("memory does not match frozen game snapshot")
        memories[key] = state
    return games, memories


def _predict(board, original, leaves, players):
    choices = {}
    for key, player in players.items():
        move = player.choose(board.copy())
        recorded = player.last
        if move not in board.legal_moves or recorded["move"] != move.uci():
            raise ValueError("invalid decision")
        if key == "12" and (move.uci() != original or recorded["leaves"] != leaves):
            raise ValueError("could not reproduce the original policy")
        choices[key] = dict(
            uci=move.uci(),
            leaves=recorded["leaves"],
            hits=recorded.get("hits", 0),
            depth=recorded.get("depth", 2),
        )
    choices["13_memory1_shallow"] = players["13_memory1"].shallow.copy()
    return choices


def _positions(games, players):
    """Finish all predictions before evaluating new candidates. Preserve draw history."""
    seen = {
        name: {tuple(r["fen"].split()[:4]) for r in games[name]["rows"] if r["side"] == "white"}
        for name in ("prior", "game2")
    }
    rows = {name: [] for name in SOURCES}
    archived = {}
    for name in SOURCES:
        board = chess.Board()
        for row, step in zip(games[name]["rows"], games[name]["steps"], strict=True):
            if (
                board.turn == chess.WHITE
                and row["loss_cp"] is not None
                and row["loss_cp"] >= judge12.BLUNDER
            ):
                choices = _predict(board, row["uci"], step["leaves"], players)
                position = tuple(row["fen"].split()[:4])
                prefix = tuple(m.uci() for m in board.move_stack)
                key = prefix, row["uci"]
                if key in archived and archived[key]["row"]["loss_cp"] != row["loss_cp"]:
                    raise ValueError("inconsistent ratings on the same history")
                archived[key] = dict(source=name, row=row)
                rows[name].append(
                    dict(
                        ply=row["ply"],
                        fen=row["fen"],
                        prefix=prefix,
                        original=row["uci"],
                        loss_cp=row["loss_cp"],
                        seen_in=[k for k, v in seen.items() if position in v],
                        choices=choices,
                    )
                )
            board.push_uci(row["uci"])
    return rows, archived


def _engine(stack, protocol, path):
    nodes = protocol["nodes_per_search"]
    if type(nodes) is not int or not 1_000 <= nodes <= 1_000_000:
        raise ValueError("invalid referee budget")
    if (protocol["threads"], protocol["hash_mib"]) != (1, 16):
        raise ValueError("incompatible referee settings")
    executable = judge12.find_engine(path)
    if compare13._sha(Path(executable)) != protocol["engine_sha256"]:
        raise ValueError("use the original Stockfish executable")
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP") if k in os.environ}
    referee = stack.enter_context(
        chess.engine.SimpleEngine.popen_uci(executable, env=env, timeout=30)
    )
    if referee.id["name"] != protocol["engine"] or chess.__version__ != protocol["chess"]:
        raise ValueError("referee version mismatch")
    referee.configure({"Threads": protocol["threads"], "Hash": protocol["hash_mib"]})
    return referee


def _rate(rows, archived, protocol, engine):
    evaluations, offsets = [], {}
    referee = None
    with ExitStack() as stack:
        for cases in rows.values():
            for case in cases:
                board = chess.Board()
                for uci in case["prefix"]:
                    board.push_uci(uci)
                for choice in case["choices"].values():
                    key = case["prefix"], choice["uci"]
                    if key not in offsets:
                        if key in archived:
                            evaluation = archived[key]
                        else:
                            if referee is None:
                                referee = _engine(stack, protocol, engine)
                            move = board.parse_uci(choice["uci"])
                            row = judge12._row(referee, board, move, protocol["nodes_per_search"])
                            compare13._validate_row(row, board, move)
                            evaluation = dict(source="probe", row=row)
                        offsets[key] = len(evaluations)
                        evaluations.append(evaluation)
                    index = offsets[key]
                    grade = evaluations[index]["row"]
                    choice.update(
                        evaluation=index,
                        san=grade["san"],
                        loss_cp=grade["loss_cp"],
                        repeat=choice["uci"] == case["original"],
                        repaired=grade["loss_cp"] <= judge12.GOOD,
                    )
    return evaluations


def _summary(cases):
    summary = {}
    for key in POLICIES:
        decisions = [row["choices"][key] for row in cases]
        summary[key] = dict(
            repeat=[sum(d["repeat"] for d in decisions), len(decisions)],
            repaired=[sum(d["repaired"] for d in decisions), len(decisions)],
            major=[sum(d["loss_cp"] >= judge12.BLUNDER for d in decisions), len(decisions)],
            leaves=sum(d["leaves"] for d in decisions),
        )
    return summary


def probe(folder, engine=None):
    games, memories = _inputs(Path(folder))
    protocol = games["prior"]["protocol"]
    players = {
        "12": chess12.Player(21),
        "13_empty": strategy13.Player(21, strategy13.empty()),
        "13_memory1": _FirstLayer(21, memories["memory1"]),
        "13_memory2": strategy13.Player(21, memories["memory2"]),
    }
    rows, archived = _positions(games, players)
    evaluations = _rate(rows, archived, protocol, engine)
    novel = [r for r in rows["game1"] if not r["seen_in"]]
    summary = {name: _summary(cases) for name, cases in rows.items()}
    summary["game1_unseen"] = _summary(novel)
    new = [e["row"] for e in evaluations if e["source"] == "probe"]
    return dict(
        format="tcfd13-paired-v1",
        seed=21,
        protocol=protocol,
        memories=memories,
        hashes={k: g["hashes"] for k, g in games.items()},
        summary=summary,
        rows=rows,
        evaluations=evaluations,
        work=dict(
            predictions=sum(len(cases) for cases in rows.values()) * len(POLICIES),
            unique_candidates=len(evaluations),
            new_ratings=len(new),
            engine_nodes=sum(b["nodes"] for row in new for b in row["branches"].values()),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("../TCFD-13"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engine", help="Stockfish executable used for the original games")
    args = parser.parse_args(argv)
    path = args.out or args.dir / "probe.json"
    try:
        if path.exists() or path.is_symlink():
            raise ValueError("choose a new output file")
        report = probe(args.dir, args.engine)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (ValueError, OSError, KeyError, TypeError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
