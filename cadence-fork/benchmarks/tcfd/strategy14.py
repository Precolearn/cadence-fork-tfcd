"""TCFD 14. Reuse the Cadence policy and prior failure memory as search priors."""

import json
from pathlib import Path

import chess

from . import chess12, strategy13

BUDGET = 3239
MATE = 100000
INF = 2 * MATE
HERE = Path(__file__).parent
# Position-independent geometry. No opening, move, puzzle or tablebase lookups.
RADIUS = tuple(14 - abs(7 - 2 * (sq // 8)) - abs(7 - 2 * (sq % 8)) for sq in chess.SQUARES)
NEAR = chess.BB_KING_ATTACKS
BITS = int.bit_count


def _rays():
    b = chess.BaseBoard.empty()
    masks = {}
    for color in chess.COLORS:
        for t in chess.PIECE_TYPES:
            group = []
            for sq in chess.SQUARES:
                b.set_piece_at(sq, chess.Piece(t, color))
                group.append(b.attacks_mask(sq))
                b.remove_piece_at(sq)
            masks[color, t] = group
    return masks


RAYS = _rays()


def _possible_finish(b):
    """Necessary condition for mate: cover the royal square and every flight.

    Use *unobstructed* attacks to overestimate coverage; still verify each
    surviving move using the full rules. Multi-unit moves bypass the filter.
    """
    side = b.turn
    king = b.king(not side)
    enemy = b.occupied_co[not side]
    need = chess.BB_SQUARES[king] | (NEAR[king] & ~enemy)
    if b.has_castling_rights(side) or b.pawns & b.occupied_co[side]:
        yield from b.generate_legal_moves()
        return
    own = [(s, b.piece_type_at(s)) for s in chess.scan_forward(b.occupied_co[side])]
    for square, kind in own:
        left = need
        for src, t in own:
            if src != square:
                left &= ~RAYS[side, t][src]
        allowed = chess.BB_ALL
        for dst in chess.scan_forward(left):
            allowed &= RAYS[not side, kind][dst]
            if not allowed:
                break
        if allowed:
            yield from b.generate_legal_moves(chess.BB_SQUARES[square], allowed)


class Exhausted(Exception):
    pass


class Player(chess12.Player):
    def __init__(self, seed=21, memory=None, budget=BUDGET):
        if type(budget) is not int or budget < 1:
            raise ValueError("positive budget required")
        super().__init__(seed)
        self.budget = budget
        if memory is None:
            memory = json.loads((HERE / "retained14.json").read_bytes())
        self.loss = strategy13._weights(memory)
        influence = json.loads((HERE / "influence14.json").read_bytes())["values"]
        self.values = [0] + [round(v * (1 + w)) for v, w in zip(influence, self.loss, strict=True)]

    def _static(self, board):
        if self.leaves >= self.limit:
            raise Exhausted
        self.leaves += 1
        # Symmetric control of space, active units and exposure of the royal unit.
        count = BITS(board.occupied)
        sparse = max(0, 16 - count)

        def value(side):
            friendly = board.occupied_co[side]
            enemy = board.occupied_co[not side]
            king = board.king(side)
            target = board.king(not side)
            power = space = pressure = 0
            occupied = friendly
            while occupied:
                bit = occupied & -occupied
                occupied ^= bit
                square = bit.bit_length() - 1
                t = board.piece_type_at(square)
                reach = board.attacks_mask(square)
                space |= reach
                power += self.values[t]
                pressure += BITS(reach & NEAR[target])
                if square != king:
                    power += 2 * BITS(reach & ~friendly) + RADIUS[square]
                    if bit & board.pawns:
                        progress = abs((square >> 3) - (0 if side else 7))
                        power += progress * progress * (1 + sparse // 4)
                else:
                    power += RADIUS[square] * (sparse - 6) // 2
            safe = BITS(NEAR[target] & ~(space | enemy))
            # Compression becomes consequential when the adversary has few choices.
            return (
                power
                + BITS(space)
                + 2 * BITS(space & friendly)
                + 5 * pressure
                + 3 * BITS(space & enemy)
                - (3 + sparse) * safe
            )

        return value(board.turn) - value(not board.turn)

    def _order(self, board, move, best, ply):
        if move == best:
            return 10**8
        if move.promotion:
            return 200000 + self.values[move.promotion]
        origin = move.from_square
        dest = move.to_square
        if board.is_capture(move):
            victim = board.piece_type_at(dest) or chess.PAWN
            return 100000 + 16 * self.values[victim] - self.values[board.piece_type_at(origin)]
        if self.cut.get(ply) == move:
            return 50000
        return self.history.get((board.turn, move), 0) + RADIUS[dest] - RADIUS[origin]

    def _search(self, b, depth, alpha, beta, ply):
        self.nodes += 1
        self.max_ply = max(ply, self.max_ply)
        if self.nodes > self.limit * 12 + 128:
            raise Exhausted
        key = b._transposition_key()
        if b.is_insufficient_material():
            return 0
        if self.path.get(key, 0) >= 2 or b.halfmove_clock >= 100:
            return -MATE + ply if b.is_checkmate() else 0
        checked = b.is_check()
        # Scores for forced terminals include distance. Bound reuse is only
        # permitted at the same ply, remaining depth and repetition count.
        ck = (key, depth, ply, self.path.get(key, 0))
        entry = self.cache.get(ck)
        if entry:
            value, flag = entry
            if flag == 0 or (flag > 0 and value >= beta) or (flag < 0 and value <= alpha):
                self.reuse += 1
                return value
        low = alpha
        horizon = depth <= 0
        best = -INF
        if horizon and (not checked or depth <= -5):
            if not any(b.generate_legal_moves()):
                return -MATE + ply if checked else 0
            best = self._static(b)
            if best >= beta or depth <= -5:
                return best
            alpha = max(alpha, best)
            moves = list(b.generate_legal_captures())
        else:
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply if checked else 0
        hint = self.hints.get(key)
        moves.sort(key=lambda m: self._order(b, m, hint, ply), reverse=True)
        choice = None
        self.path[key] = self.path.get(key, 0) + 1
        for m in moves:
            b.push(m)
            val = -self._search(b, depth - 1, -beta, -alpha, ply + 1)
            b.pop()
            if val > best:
                best = val
                choice = m
            alpha = max(alpha, val)
            if alpha >= beta:
                if not horizon and not b.is_capture(m):
                    self.cut[ply] = m
                    idx = b.turn, m
                    self.history[idx] = self.history.get(idx, 0) + depth * depth
                break
        self.path[key] -= 1
        if choice:
            self.hints[key] = choice
        self.cache[ck] = (best, 1 if best >= beta else -1 if best <= low else 0)
        return best

    def _force(self, b, depth, root=None):
        # A winning move exists only when *every* legal defense fails. A cutoff
        # returns no verdict. This search reads neither game records nor labels.
        key = b._transposition_key()
        if self.path.get(key, 0) >= 2 or b.halfmove_clock >= 99 or b.is_insufficient_material():
            return None
        ck = (key, depth)
        if ck in self.proofs:
            self.reuse += 1
            return self.proofs[ck]
        if depth == 1:
            if self.leaves >= self.proof_limit:
                raise Exhausted
            self.leaves += 1
        self.path[key] = self.path.get(key, 0) + 1
        proof = None
        choices = (
            root
            if root is not None
            else (_possible_finish(b) if depth == 1 else b.generate_legal_moves())
        )
        for move in choices:
            self.nodes += 1
            if self.nodes > self.limit * 10:
                raise Exhausted
            b.push(move)
            if depth == 1:
                win = b.is_checkmate()
            else:
                replies = list(b.legal_moves)
                win = bool(replies) or b.is_check()
                if replies and (
                    self.path.get(b._transposition_key(), 0) >= 2
                    or b.halfmove_clock >= 99
                    or b.is_insufficient_material()
                ):
                    win = False
                if win and replies:
                    replies.sort(key=lambda m: (b.is_capture(m), RADIUS[m.to_square]), reverse=True)
                    defender = b._transposition_key()
                    self.path[defender] = self.path.get(defender, 0) + 1
                    for reply in replies:
                        self.nodes += 1
                        b.push(reply)
                        good = self._force(b, depth - 2)
                        b.pop()
                        if not good:
                            win = False
                            break
                    self.path[defender] -= 1
            b.pop()
            if win:
                proof = move
                break
        self.path[key] -= 1
        self.proofs[ck] = proof
        return proof

    def choose(self, board, *, budget=None):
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
        rows = []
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
                self.proof_limit = int(self.limit * 0.85)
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
            nodes=self.nodes,
            peak=self.max_ply,
            tt_hits=self.reuse,
            score=score,
            reason="completed" if finished else "prior",
            iterations=iterations,
        )
        return choice
