"""A sparse loss adapter and selective search over the frozen TCFD 12 player."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import chess
import numpy as np

from benchmarks.tcfd import chess12 as base
from benchmarks.tcfd import meter

N = len(chess.PIECE_TYPES)
INITIAL = np.array(base._observations(chess.Board(), chess.WHITE)[:N])
FORMAT = "tcfd13-loss-v1"


def empty():
    return {"format": FORMAT, "counts": [0] * N}


def _weights(memory):
    if (
        not isinstance(memory, dict)
        or set(memory) != {"format", "counts"}
        or memory["format"] != FORMAT
        or not isinstance(memory["counts"], list)
        or len(memory["counts"]) != N
        or not all(type(n) is int and 0 <= n <= 10**6 for n in memory["counts"])
    ):
        raise ValueError("invalid strategy memory")
    counts = np.array(memory["counts"], dtype=float)
    # Each channel starts at zero, then saturates with repeated evidence.
    return 0.32 * (counts / (1 + counts)) / np.sqrt(INITIAL)


def _balance(observation):
    x = np.asarray(observation)
    return x[..., :N] - x[..., N + 1 : 2 * N + 1]


class Player(base.Player):
    def __init__(self, seed=base.SEED, memory=None):
        self.weights = _weights(empty() if memory is None else memory)
        super().__init__(seed)

    def _layer(self, game, origin):
        """All two-ply branches, scored relative to the *same* decision root."""
        rows, actions = [], []
        root = game.turn
        for move in game.legal_moves:
            game.push(move)
            end = base.outcome(game)
            if end is not None:
                actions.append((move, [(1.0 if end.winner == root else 0.0, None, None)]))
            else:
                replies = []
                for reply in game.legal_moves:
                    game.push(reply)
                    result = game.outcome()
                    if result is None and not game.is_repetition(3):
                        replies.append((None, reply, len(rows)))
                        rows.append(base._observations(game, root))
                    else:
                        replies.append(
                            (-1.0 if result and result.winner is not None else 0.0, reply, None)
                        )
                    game.pop()
                actions.append((move, replies))
            game.pop()
        if rows:
            change = _balance(rows) - origin
            local = change @ self.weights
            values = np.clip(base._score(self.brain, rows) + local, -0.99, 0.99)
            self.last["hits"] += int(np.count_nonzero(np.abs(local) > 1e-10))
            self.last["leaves"] += len(rows)
        ranked = []
        for move, branches in actions:
            replies = [
                (value if i is None else float(values[i]), reply, i is not None)
                for value, reply, i in branches
            ]
            replies.sort(key=lambda item: item[0])
            ranked.append((replies[0][0], move, replies))
        return sorted(ranked, key=lambda item: -item[0])

    def choose(self, board):
        if base.outcome(board):
            raise ValueError("expected a live game")
        game = board.copy()
        origin = _balance(base._observations(game, game.turn))
        self.last = dict(depth=2, leaves=0, hits=0, probes=[])
        ranked = self._layer(game, origin)
        top, first, _ = ranked[0]
        gap = top - ranked[1][0] if len(ranked) > 1 else None
        # Uncertainty or a large projected swing warrants a second round.
        deepen = gap is not None and top < 1 and (gap < 0.003 or abs(top) >= 0.05)
        scores = []
        for value, move, replies in ranked[:2] if deepen else ranked[:1]:
            lines = []
            if deepen:
                for floor, reply, live in replies[:2]:
                    if not live:
                        lines.append(floor)
                        continue
                    game.push(move)
                    game.push(reply)
                    if base.outcome(game):
                        lines.append(0.0)
                    else:
                        future, response, _ = self._layer(game, origin)[0]
                        self.last["depth"] = 4
                        self.last["probes"].append(
                            dict(
                                line=[move.uci(), reply.uci(), response.uci()],
                                shallow=floor,
                                future=future,
                            )
                        )
                        lines.append(future)
                    game.pop()
                    game.pop()
            scores.append((0.5 * (value + min(lines)) if lines else value, move))
        best = max(scores, key=lambda item: item[0])[1]
        self.last.update(move=best.uci(), shallow=first.uci(), gap=gap, changed=best != first)
        return best


def _cases(board):
    """Observe white's losses over each completed decision and actual reply."""
    game = board.root()
    for own, reply in zip(board.move_stack[::2], board.move_stack[1::2], strict=True):
        prior = game.copy()
        game.push(own)
        before = base._observations(game, chess.WHITE)
        game.push(reply)
        after = base._observations(game, chess.WHITE)
        lost = np.maximum(0, np.subtract(before[:N], after[:N]))
        if np.any(lost):
            yield prior, lost


def _holdout(seed, exclude):
    """Uniform legal prefixes, independent of both players and of the search scores."""
    rng = random.Random(seed + 13000)
    for length in range(6, 30, 4):
        while True:
            g = chess.Board()
            for _ in range(length):
                if base.outcome(g):
                    break
                g.push(rng.choice(list(g.legal_moves)))
            if not base.outcome(g) and g.turn and g.fen() not in exclude:
                exclude.add(g.fen())
                yield g
                break


def _risk(board, move):
    """Largest adverse change in relative inventory under any single legal reply."""
    game = board.copy()
    root = game.turn
    old = _balance(base._observations(game, root))
    game.push(move)
    if base.outcome(game):
        return 0.0
    worst = 0.0
    for reply in game.legal_moves:
        game.push(reply)
        if game.is_checkmate():
            return 10.0
        diff = old - _balance(base._observations(game, root))
        worst = max(worst, float(np.sum(diff / np.sqrt(INITIAL))))
        game.pop()
    return worst


def _evaluate(player, cases):
    records = []
    for board in cases:
        choice = player.choose(board)
        records.append(
            dict(
                ply=board.ply(),
                fen=board.fen(),
                move=choice.uci(),
                risk=_risk(board, choice),
                leaves=player.last["leaves"],
            )
        )
    return records


def _gate(old, new):
    def risk(rows):
        return math.fsum(row["risk"] for row in rows)

    return (
        bool(old["targets"])
        and bool(old["guard"])
        and risk(new["targets"]) < risk(old["targets"]) - 1e-9
        and all(
            a["risk"] <= b["risk"] + 1e-9 for a, b in zip(new["guard"], old["guard"], strict=True)
        )
        and all(
            a["risk"] < 10 or b["risk"] >= 10
            for a, b in zip(new["targets"], old["targets"], strict=True)
        )
    )


def learn(board, seed=base.SEED, memory=None):
    memory = empty() if memory is None else memory
    _weights(memory)
    result = base.outcome(board)
    if not result:
        raise ValueError("training requires a finished game")
    report = dict(before=memory, accepted=False, leaves=0, result=result.result())
    cases = list(_cases(board)) if result.winner == chess.BLACK else []
    if not cases:
        return memory, dict(report, reason="no loss evidence")
    evidence = np.sum([lost for _, lost in cases], axis=0)
    trial = dict(format=FORMAT, counts=(memory["counts"] + evidence).tolist())
    targets = [position for position, _ in cases]
    exclude = {position.fen() for position in targets}
    guard = list(_holdout(seed, exclude))
    report.update(trial=trial, evidence=evidence.tolist())
    for name, state in [("old", memory), ("new", trial)]:
        player = Player(seed, state)
        report[name] = {
            k: _evaluate(player, v) for k, v in (("targets", targets), ("guard", guard))
        }
        report["leaves"] += sum(r["leaves"] for rows in report[name].values() for r in rows)
    accepted = _gate(report["old"], report["new"])
    report.update(accepted=accepted, reason="accepted" if accepted else "rollback")
    return trial if accepted else memory, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pgn", type=Path)
    p.add_argument("--memory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.receipt.exists() or args.out.resolve() == args.receipt.resolve():
        p.error("use separate new output paths")
    board, seed, _, _ = base.read_match(args.pgn)
    memory = json.loads(args.memory.read_bytes()) if args.memory else empty()
    base._acquire(seed)
    begin = meter.sample()
    cpu = time.process_time()
    state, receipt = learn(board, seed, memory)
    elapsed = time.process_time() - cpu
    end = meter.sample()
    receipt.update(
        seed=seed,
        source_sha256=hashlib.sha256(args.pgn.read_bytes()).hexdigest(),
        cpu_s=elapsed,
        meter=dict(start=begin, stop=end),
        joules=meter.interval(begin, end),
        after=state,
    )
    for path, data in ((args.receipt, receipt), (args.out, state)):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(receipt["reason"], state, "leaves", receipt["leaves"], "CPU", elapsed)


if __name__ == "__main__":
    main()
