"""Uncertainty-guided allocation of a strict half budget. No new position rules."""

from . import chess12, strategy13, strategy15
from .budget16 import Allocator
from .strategy14 import INF, MATE, Exhausted
from .strategy15 import BUDGET, read, transition


class Player(strategy15.Player):
    def __init__(self, model, seed=21, budget=BUDGET, *, adaptive=True):
        super().__init__(model, seed, budget)
        self.allocator = Allocator(model if adaptive else None)

    def _static(self, board):
        # The static evaluation is position-only, unlike the game-theoretic
        # score. Reuse it even across completed iterations or different plies.
        key = board._transposition_key()
        if key not in self.static_values:
            self.static_values[key] = super()._static(board)
        else:
            self.static_hits += 1
        return self.static_values[key]

    def choose(self, board, *, budget=None):
        self.static_values = {}
        self.static_hits = self.dynamic = self.probes = 0
        self.uncertainty = None
        self.allocations = []
        move = self._choose(board, budget=budget)
        self.last.update(
            budget=self.limit,
            uncertainty=self.uncertainty,
            dynamic=self.dynamic,
            allocations=self.allocations,
            probes=self.probes,
            static_hits=self.static_hits,
        )
        if self.last["leaves"] > self.limit:
            raise RuntimeError("decision overrun")
        return move

    def _breadth(self, iterations, width):
        if len(iterations) < 2 or self.leaves >= self.limit:
            return width
        # Match the training observations. Only completed iterations are visible.
        trace = [[d, m, v / 100, n] for d, m, v, n in iterations]
        risk = self.allocator.risk(trace, width, self.limit)
        self.uncertainty = round(risk, 8)
        if self.allocator.reader is not None:
            self.probes += 1
            self.leaves += 1
            self.nodes += 1
        previous = trace[-1][-1] - trace[-2][-1]
        left = self.limit - self.leaves
        k = self.allocator.breadth(width, left, previous, risk)
        self.allocations.append([len(trace) + 1, self.uncertainty, left, k, width])
        return k

    def _choose(self, board, *, budget=None):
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

        # Use the archived ordinary prior, with no extra score for the path rank.
        moves = sorted(b.legal_moves, key=lambda m: priors.get(m, -INF), reverse=True)
        finished = 0
        try:
            for horizon in range(1, 11):
                if self.leaves >= self.limit:
                    break
                alpha = -INF
                root = []
                k = self._breadth(iterations, len(moves))
                for i, m in enumerate(moves):
                    # Late alternatives keep the previous horizon unless a
                    # reduced probe challenges the current best. Re-search any
                    # such challenge to full depth before accepting it.
                    shallow = i >= k and horizon >= 3
                    b.push(m)
                    delta = priors[m] if abs(alpha) < MATE // 2 else 0
                    if shallow:
                        self.dynamic += 1
                        val = -self._search(b, horizon - 2, -alpha + delta - 1, -alpha + delta, 1)
                    if not shallow or val + delta > alpha:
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
        tight = self.uncertainty if self.uncertainty is not None else 0.5
        count = max(3, round(len(moves) * (0.06 + 0.19 * tight)))
        for i, m in enumerate(moves):
            reduce = (
                i >= count
                and depth >= 2
                and not checked
                and not b.is_capture(m)
                and not m.promotion
            )
            b.push(m)
            if reduce and not b.is_check():
                self.dynamic += 1
                val = -self._search(b, depth - 2, -alpha - 1, -alpha, ply + 1)
                if val > alpha:
                    val = -self._search(b, depth - 1, -beta, -alpha, ply + 1)
            else:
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
