"""Half-budget search with a frozen Cadence reader of successful path transitions."""

from pathlib import Path

import chess
import numpy as np

from cadence import Brain

from . import chess12, strategy13, strategy14
from .strategy14 import INF, MATE, NEAR, RADIUS, Exhausted

BUDGET = strategy14.BUDGET // 2


def transition(b, m):
    """After a move, observe side-relative geometry. No move IDs or coordinates."""
    us = not b.turn
    dst = m.to_square
    target = b.king(b.turn)
    king = b.king(us)
    d = chess.square_distance
    zone = NEAR[target]
    span = b.attacks_mask(dst)
    control = 0
    for s in chess.scan_forward(b.occupied_co[us]):
        control |= b.attacks_mask(s)
    free = zone & ~(b.occupied_co[b.turn] | control)
    ring = 0
    for s in chess.scan_forward(free):
        ring |= NEAR[s]
    defended = b.is_attacked_by(us, dst)
    threatened = b.is_attacked_by(b.turn, dst)
    return [
        *(float(b.piece_type_at(dst) == t) for t in chess.PIECE_TYPES),
        b.is_check(),
        defended,
        threatened,
        threatened and not defended,
        RADIUS[dst] / 12,
        RADIUS[target] / 12,
        RADIUS[king] / 12,
        d(king, target) / 7,
        d(dst, target) / 7,
        d(dst, king) / 7,
        (d(m.from_square, target) - d(dst, target)) / 7,
        chess.square_manhattan_distance(king, target) / 14,
        (zone & control).bit_count() / 8,
        free.bit_count() / 8,
        (ring & ~control).bit_count() / 24,
        (ring & control).bit_count() / 24,
        (span & zone).bit_count() / 8,
        (span & b.occupied_co[b.turn]).bit_count() / 8,
        (span & b.occupied_co[us]).bit_count() / 8,
        span.bit_count() / 28,
        b.occupied.bit_count() / 32,
        control.bit_count() / 64,
        (NEAR[king] & zone).bit_count() / 8,
    ]


def read(brain, rows):
    (phase,) = brain.imagine([np.asarray(rows, dtype=float)])
    if not phase.qualified.all():
        raise RuntimeError("unqualified path observations")
    motor = phase.state.activation[:, brain.motor_index]
    return motor[:, 1] - motor[:, 0]


# All rotations/reflections preserve legal moves when there are no
# directional pieces or castling rights. Cache only *failed* last-step probes.
D4 = tuple(
    tuple((chess.square(s >> 3, s & 7) if transpose else s) ^ flips for s in chess.SQUARES)
    for transpose in (False, True)
    for flips in (0, 7, 56, 63)
)
MAPS = tuple(tuple(t for t in D4 if t[s] == min(r[s] for r in D4)) for s in chess.SQUARES)


def symmetric_key(board):
    positions = [
        (s, board.piece_type_at(s) + 8 * int(board.color_at(s) == board.turn))
        for s in chess.scan_forward(board.occupied)
    ]
    return min(
        tuple(sorted(64 * p + t[s] for s, p in positions)) for t in MAPS[board.king(board.turn)]
    )


class Player(strategy14.Player):
    def __init__(self, model, seed=21, budget=BUDGET, *, learn=True):
        if budget > BUDGET:
            raise ValueError("TCFD 15 cannot exceed half the TCFD 14 budget")
        super().__init__(seed=seed, budget=budget)
        self.reader = Brain.load(Path(model) / "path.npz") if learn else None

    def _force(self, b, depth, root=None):
        if depth != 1 or b.pawns or b.castling_rights or b.ep_square is not None:
            return super()._force(b, depth, root)
        ck = b._transposition_key(), depth
        if ck in self.proofs:
            return super()._force(b, depth, root)
        key = symmetric_key(b)
        if key in self.failed:
            self.reuse += 1
            self.proofs[ck] = None
            return None
        move = super()._force(b, depth, root)
        if not move and ck in self.proofs:
            self.failed.add(key)
        return move

    def choose(self, board, *, budget=None):
        self.failed = set()
        if chess12.outcome(board):
            raise ValueError("expected a live game")
        self.limit = self.budget if budget is None else min(self.budget, budget)
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("positive limit required")
        self.nodes = self.leaves = self.reuse = self.max_ply = 0
        self.hints, self.cache, self.history, self.cut, self.path = {}, {}, {}, {}, {}
        b = board.copy()
        while b.move_stack and b.halfmove_clock:
            b.pop()
            key = b._transposition_key()
            self.path[key] = self.path.get(key, 0) + 1
        b = board.copy()
        self.path[b._transposition_key()] = self.path.get(b._transposition_key(), 0) + 1
        moves = list(b.legal_moves)
        rows, transitions = [], []
        side = b.turn
        for m in moves:
            b.push(m)
            if b.is_checkmate():
                self.last = dict(
                    move=m.uci(),
                    depth=1,
                    leaves=0,
                    hits=0,
                    nodes=len(rows) + 1,
                    peak=1,
                    reason="terminal",
                    score=MATE - 1,
                    iterations=[],
                )
                return m
            if self.reader is not None:
                transitions.append(transition(b, m))
            rows.append(chess12._observations(b, side))
            b.pop()
        # Cadence reads all immediate candidates before spending on continuation.
        n = min(self.limit, len(rows))
        prior = chess12._score(self.brain, rows[:n])
        self.leaves = n
        self.nodes = n
        base = strategy13._balance(chess12._observations(b, side))
        corrections = (strategy13._balance(rows[:n]) - base) @ self.loss
        hits = int((abs(corrections) > 1e-10).sum())
        priors = {
            m: round(240 * float(v)) for m, v in zip(moves[:n], prior + corrections, strict=True)
        }
        moves.sort(key=lambda m: priors.get(m, -INF), reverse=True)
        # Reading a second brain costs another full set of candidate scores.
        learned = changed = 0
        if self.reader is not None and n == len(rows) and 2 * n <= self.limit:
            ranks = read(self.reader, transitions)
            self.leaves += n
            self.nodes += n
            learned = n
            ranking = dict(zip(b.legal_moves, ranks, strict=True))
            old = moves[0]
            moves.sort(key=ranking.get, reverse=True)
            changed = int(old != moves[0])
            # A bounded tie-break for non-terminal choices only.
            for i, m in enumerate(moves):
                priors[m] += round(6 * (0.5 - i / max(1, n - 1)))
        choice = moves[0]
        score = priors[choice]
        iterations = []
        if n == len(rows) and self.limit > 100 and b.halfmove_clock < 92:
            # Use the worst reply fan-out, not a test for a particular material set.
            widths = []
            for m in moves:
                b.push(m)
                widths.append(sum(1 for _ in b.generate_legal_moves()))
                b.pop()
                if widths[-1] > 8:
                    break
            if max(widths) <= 8:
                self.proof_limit = int(self.limit * 0.99)
                self.proofs = {}
                saved = self.path.copy()
                self.path[b._transposition_key()] -= 1
                try:
                    for bound in (3, 5, 7):
                        mate = self._force(b, bound, moves)
                        if mate:
                            self.last = dict(
                                move=mate.uci(),
                                depth=bound,
                                leaves=self.leaves,
                                hits=hits,
                                learned=learned,
                                changed=changed,
                                reads=learned,
                                nodes=self.nodes,
                                peak=bound,
                                tt_hits=self.reuse,
                                reason="all_defenses",
                                score=MATE - bound,
                                iterations=iterations,
                            )
                            return mate

                except Exhausted:
                    pass
                self.path = saved
                b = board.copy()

        finished = 0
        try:
            for horizon in range(1, 11) if self.leaves < self.limit else ():
                alpha = -INF
                root = []
                for m in moves:
                    b.push(m)
                    # Cadence breaks close decisions, never overrules a terminal.
                    delta = priors[m] if abs(alpha) < MATE // 2 else 0
                    val = -self._search(b, horizon - 1, -INF, -alpha + delta, 1)
                    if abs(val) < MATE // 2:
                        val += priors[m]
                    b.pop()
                    root.append((m, val))
                    alpha = max(alpha, val)
                    if val >= MATE - horizon:
                        break
                root.sort(key=lambda item: -item[1])
                choice, score = root[0]
                finished = horizon
                iterations.append([horizon, choice.uci(), score, self.leaves])
                if abs(score) >= MATE - 64 or len(moves) == 1:
                    break
                moves = [item[0] for item in root]
        except Exhausted:
            pass
        self.last = dict(
            move=choice.uci(),
            depth=finished or 1,
            leaves=self.leaves,
            hits=hits,
            learned=learned,
            changed=changed,
            reads=learned,
            nodes=self.nodes,
            peak=self.max_ply,
            tt_hits=self.reuse,
            score=score,
            reason="completed" if finished else "prior",
            iterations=iterations,
        )
        return choice
