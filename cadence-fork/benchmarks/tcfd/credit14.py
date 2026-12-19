"""Offline multi-turn loss attribution and guarded prospective repair after the series.

Only the arena ledger is read. No reviewer scores or depth-test answers.
"""

import argparse
import time
from pathlib import Path

import chess

from . import arena14, chess12, depth14, meter, strategy13, strategy14

WINDOW = 3


def _inventory(board, side):
    return tuple(
        board.pieces_mask(t, side).bit_count() - board.pieces_mask(t, not side).bit_count()
        for t in chess.PIECE_TYPES
    )


def _score(board, side, values):
    return sum(a * b for a, b in zip(_inventory(board, side), values, strict=True))


def trace(ledger, game, values):
    """Trace unrecovered losses back through three choices, allowing one recapture."""
    turns = []
    balances = []
    side = ledger["tcfd_color"] == "white"
    board = game.root()
    for pos, (move, row) in enumerate(zip(game.move_stack, ledger["moves"], strict=True)):
        if row["actor"] == "tcfd":
            turns.append(pos)
        balances.append(_inventory(board, side))
        board.push(move)
    balances.append(_inventory(board, side))
    events = []
    for i, pos in enumerate(turns):
        if pos + 2 >= len(balances):
            continue
        before, after = balances[pos + 1], balances[pos + 2]
        lost = [j for j, (x, y) in enumerate(zip(before, after, strict=True)) if x > y]
        if not lost:
            continue
        end = min(pos + 3, len(balances) - 1)
        drift = sum(
            (x - y) * v for x, y, v in zip(balances[pos], balances[end], values, strict=True)
        )
        if drift <= 0:
            continue
        credit = [
            dict(ply=k + 1, weight=1 / (2**j))
            for j, k in enumerate(reversed(turns[max(0, i + 1 - WINDOW) : i + 1]))
        ]
        events.append(
            dict(game=ledger["id"], captured_ply=pos + 2, channels=lost, loss=drift, window=credit)
        )
    return events


def _risk(board, move, values):
    """Worst reply with the best immediate recapture or evasion available."""
    side = board.turn
    base = _score(board, side, values)
    g = board.copy()
    g.push(move)
    end = chess12.outcome(g)
    if end:
        return -strategy14.MATE if end.winner == side else 0
    worst = -strategy14.INF
    for reply in g.legal_moves:
        g.push(reply)
        if g.is_checkmate():
            return strategy14.MATE
        if g.is_stalemate() or g.is_insufficient_material():
            value = 0
        else:
            value = strategy14.INF
            for follow in g.legal_moves:
                g.push(follow)
                penalty = -strategy14.MATE if g.is_checkmate() else base - _score(g, side, values)
                value = min(value, penalty)
                g.pop()
        worst = max(worst, value)
        g.pop()
    return worst


def _probe(position, old, new):
    row = dict(fen=position.fen(), ply=position.ply() + 1)
    for name, player in (("before", old), ("after", new)):
        choice = player.choose(position)
        row[name] = dict(
            uci=choice.uci(),
            risk=_risk(position, choice, old.values[1:]),
            leaves=player.last["leaves"],
        )
    return row


def _accept(targets, reserve):
    def delta(row):
        return row["after"]["risk"] - row["before"]["risk"]

    return (
        bool(targets)
        and bool(reserve)
        and sum(map(delta, targets)) < 0
        and all(delta(x) <= 0 for x in reserve)
        and all(x["after"]["risk"] < strategy14.MATE or delta(x) <= 0 for x in targets)
    )


def learn(folder, *, reverse=False):
    games = [arena14.load(folder / f"game{i}") for i in arena14.IDS]
    if any(data["state"] != "over" for data, _ in games):
        raise ValueError("wait for the whole series")
    before = depth14.read(strategy14.HERE / "retained14.json")
    old = strategy14.Player(memory=before)
    start = meter.sample()
    cpu = time.process_time()
    events, targets, reserve = [], [], []
    counts = before["counts"].copy()
    for data, board in games:
        group = (data["id"] - 1) // 2 + 1
        if group % 2 == int(reverse):
            # Sixth decision, chosen independently of the result and any scores.
            steps = [i for i, m in enumerate(data["moves"]) if m["actor"] == "tcfd"]
            if len(steps) >= 6:
                b = board.copy()
                while b.ply() > steps[5]:
                    b.pop()
                reserve.append((data["id"], b))
            continue
        if data["result"] != ("0-1" if data["tcfd_color"] == "white" else "1-0"):
            continue
        local = trace(data, board, old.values[1:])
        if not local:
            continue
        events.extend(local)
        # At most one update per channel per lost game, after deduplication.
        for channel in {j for event in local for j in event["channels"]}:
            counts[channel] += 1
        eligibility = {}
        for event in local:
            for x in event["window"]:
                eligibility[x["ply"]] = eligibility.get(x["ply"], 0) + event["loss"] * x["weight"]
        # Include the highest accumulated loss and an earlier precursor.
        peak = max(eligibility, key=eligibility.get)
        for ply in (peak - 2, peak):
            if ply not in eligibility:
                continue
            b = board.copy()
            while b.ply() >= ply:
                b.pop()
            targets.append((data["id"], b))
    trial = dict(format=strategy13.FORMAT, counts=counts)
    candidate = strategy14.Player(memory=trial)

    def run(cases):
        return [dict(game=i, **_probe(p, old, candidate)) for i, p in cases] if targets else []

    scored = run(targets)
    guard = run(reserve)
    accepted = _accept(scored, guard)
    elapsed = time.process_time() - cpu
    stop = meter.sample()
    return dict(
        format="tcfd14-credit-v1",
        before=before,
        trial=trial,
        accepted=accepted,
        next_memory=trial if accepted else before,
        events=events,
        targets=scored,
        reserve=guard,
        cpu_s=elapsed,
        leaves=sum(x[k]["leaves"] for x in scored + guard for k in ("before", "after")),
        meter=dict(start=start, stop=stop),
        joules=meter.interval(start, stop),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reverse", action="store_true", help="separate post-hoc diagnostic on even opening pairs"
    )
    args = p.parse_args()
    result = learn(args.dir, reverse=args.reverse)
    if args.reverse:
        result["training_openings"] = "even_posthoc"
    depth14.write(args.out, result)
    print(result["accepted"], len(result["events"]), len(result["targets"]), len(result["reserve"]))
