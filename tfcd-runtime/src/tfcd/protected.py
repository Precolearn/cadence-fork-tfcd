"""Optional guarded residual learning with immutable sensor paths.

Training, review and final testing are distinct. The background learner can update only
the direct readout. It cannot change the contraction budget or issue an action.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .certificates import Array
from .dormant import Circuit, Ints, _labels, _potential, groups, permitted
from .journal import Journal
from .lineage import PRACTICE, REVIEW, Batch, Lineage, Revision, _examples, _read, _support, _tags
from .regions import _ridge, _standard


@dataclass(frozen=True, eq=False)
class Response:
    """Hold the unchanged nonlinear response across candidate scoring passes."""

    inputs: Array
    nonlinear: Array
    current: Array

    @classmethod
    def observe(cls, model: Circuit, values: Array) -> Response:
        z = model.normalize(values)
        initial = z @ model.linear
        fixed = _potential(model.solvers, z) if model.slots else np.zeros_like(initial)
        return cls(z, fixed, initial + fixed)

    def predict(self, weights: Array) -> Ints:
        return np.asarray((self.inputs @ weights + self.nonlinear).argmax(axis=1), dtype=np.int64)


def protect(summary: Response, labels: Ints, delta: Array) -> Array:
    """Cyclic half-space projections, then a common line search satisfying all inequalities."""
    correct = summary.current.argmax(axis=1) == labels
    if not correct.any():
        return delta.copy()
    z = summary.inputs[correct]
    y = labels[correct]
    scores = summary.current[correct]
    rows = np.arange(len(y))
    norms = np.einsum("ij,ij->i", z, z)
    gap = scores[rows, y, None] - scores
    slack = gap - np.minimum(0.02, 0.5 * gap)
    np.put_along_axis(slack, y[:, None], np.inf, axis=1)
    step = delta.copy()
    # The least Euclidean change to two columns adds and subtracts the same vector.
    for _ in range(12):
        changed = False
        for j, x in enumerate(z):
            impact = x @ step
            violation = impact - impact[y[j]] - slack[j]
            rival = int(violation.argmax())
            if violation[rival] > 0:
                correction = (violation[rival] + 1e-10) / (2 * norms[j]) * x
                step[:, y[j]] += correction
                step[:, rival] -= correction
                changed = True
        if not changed:
            break
    shift = z @ step
    decrease = shift - shift[rows, y, None]
    overlap = decrease > slack
    if overlap.any():
        fraction = float(np.min(slack[overlap] / decrease[overlap]))
        step *= max(0.0, fraction - 1e-10)
    return step


def confusion(labels: Ints, predictions: Ints, k: int) -> Ints:
    return np.bincount(k * labels.astype(np.int64) + predictions, minlength=k * k).reshape(k, k)


def compatible(first: Ints, second: Ints) -> bool:
    """Both cross-batch classifiers must beat chance; reject mutual label inversions."""
    k = len(first)
    for matrix in (first, second):
        if int(matrix.trace()) * k <= int(matrix.sum()):
            return False

    def conflicts(matrix: Ints) -> set[tuple[int, int]]:
        result = set()
        counts = matrix.sum(axis=1)
        for a in range(k):
            for b in range(a):
                na, nb = int(counts[a]), int(counts[b])
                gain = int(matrix[a, b] - matrix[a, a]) * nb + int(matrix[b, a] - matrix[b, b]) * na
                if gain * 5 > 2 * na * nb:
                    result.add((a, b))
        return result

    return not conflicts(first).intersection(conflicts(second))


@dataclass(frozen=True, eq=False)
class Option:
    quarter: int
    weights: Array
    fresh: tuple[int, ...]
    retained: tuple[int, ...]
    lost_training: int
    lost_review: int
    allowed: bool

    def summary(self) -> list[object]:
        return [
            self.quarter,
            list(self.fresh),
            list(self.retained),
            self.lost_training,
            self.lost_review,
            self.allowed,
        ]


@dataclass(frozen=True, eq=False)
class Decision:
    initial: tuple[int, ...]
    support: tuple[int, ...]
    past: tuple[int, ...]
    old_support: tuple[int, ...]
    forward: Ints
    backward: Ints
    raw: tuple[Option, ...]
    guarded: tuple[Option, ...]

    @property
    def aligned(self) -> bool:
        return compatible(self.forward, self.backward)

    def best(self, mode: str = "guarded") -> Option | None:
        if mode not in ("raw", "projected", "guarded"):
            raise ValueError("unknown policy")
        if mode == "guarded" and not self.aligned:
            return None
        options = self.raw if mode == "raw" else self.guarded
        return max(
            (v for v in options if v.allowed), key=lambda v: (sum(v.fresh), -v.quarter), default=None
        )

    def summary(self) -> dict[str, object]:
        return dict(
            strategy="protected",
            aligned=self.aligned,
            accepted=self.best() is not None,
            before=list(self.initial),
            population=list(self.support),
            prior=list(self.past),
            review=list(self.old_support),
            forward=self.forward.tolist(),
            backward=self.backward.tolist(),
            raw=[v.summary() for v in self.raw],
            projected=[v.summary() for v in self.guarded],
            choices={
                name: v.quarter if (v := self.best(name)) else 0
                for name in ("raw", "projected", "guarded")
            },
        )


class Evaluation:
    """One immutable set of observed features. Alternative teacher labels are for controls."""

    def __init__(self, previous: Lineage, practice: Batch, review: Batch):
        old = previous.current
        profile = old.model.profile
        for batch in (practice, review):
            batch.check(profile)
        self.profile = profile
        self.k = groups(profile)
        self.sources = _tags(previous.sources, practice, review)
        self.previous = previous
        self.training = practice
        self.review = review
        self.practice_x, self.practice_y = _read(old.practice)
        self.review_x, self.review_y = _read(old.review)
        self.new = Response.observe(old.model, practice.x)
        self.check = Response.observe(old.model, review.x)
        self.learned = Response.observe(old.model, self.practice_x)
        self.past = Response.observe(old.model, self.review_x)
        self.old_practice = self.learned.current.argmax(1) == self.practice_y
        self.old_review = self.past.current.argmax(1) == self.review_y
        self.old_hit = _support(self.review_y[self.old_review], self.k)
        self.old_support = _support(self.review_y, self.k)
        mean, scale = _standard(practice.x)
        self.check_fit = np.clip((practice.x - mean) / scale, -8.0, 8.0)
        self.check_old = np.clip((self.review_x - mean) / scale, -8.0, 8.0)

    def decide(self, labels: Ints, review_labels: Ints) -> Decision:
        k = self.k
        _labels(labels, len(self.training.x), k)
        _labels(review_labels, len(self.review.x), k)
        target = np.eye(k, dtype=np.float64)
        independent = _ridge(self.check_fit, target[labels])
        backward = confusion(self.review_y, (self.check_old @ independent).argmax(1), k)
        forward = confusion(review_labels, self.check.current.argmax(1), k)
        initial = tuple(map(int, forward.diagonal()))
        support = _support(review_labels, k)

        z = np.vstack((self.new.inputs, self.learned.inputs))
        error = np.vstack(
            (target[labels] - self.new.current, target[self.practice_y] - self.learned.current)
        )
        raw = _ridge(z, error)
        projected = protect(self.learned, self.practice_y, raw)

        def evaluate(step: Array, guard: bool, q: int) -> Option:
            weights = self.previous.current.model.linear + (q / 4) * step
            fresh = _support(review_labels[self.check.predict(weights) == review_labels], k)
            retained = self.past.predict(weights) == self.review_y
            hits = _support(self.review_y[retained], k)
            lost_review = int(np.sum(self.old_review & ~retained))
            lost_training = int(
                np.sum(self.old_practice & (self.learned.predict(weights) != self.practice_y))
            )
            allowed = (
                permitted(fresh, initial, support)
                and sum(hits) >= sum(self.old_hit)
                and all(
                    (u - v) * 20 <= n
                    for u, v, n in zip(self.old_hit, hits, self.old_support, strict=True)
                )
                and (not guard or not (lost_training or lost_review))
            )
            return Option(q, weights, fresh, hits, lost_training, lost_review, allowed)

        return Decision(
            initial,
            support,
            self.old_hit,
            self.old_support,
            forward,
            backward,
            tuple(evaluate(raw, False, q) for q in range(1, 5)),
            tuple(evaluate(projected, True, q) for q in range(1, 5)),
        )

    def transition(self) -> tuple[Lineage, Decision]:
        decision = self.decide(self.training.labels, self.review.labels)
        winner = decision.best()
        old = self.previous.current
        if winner is None:
            stage = Lineage(old, self.previous.previous, self.sources, self.previous.clock + 1)
        else:
            candidate = replace(old.model, linear=winner.weights)
            # Re-evaluate the actual circuit before spending a journal generation.
            for data, summary in (
                (self.review.x, self.check),
                (self.practice_x, self.learned),
                (self.review_x, self.past),
            ):
                if not np.array_equal(candidate.scores(data).argmax(1), summary.predict(winner.weights)):
                    raise ArithmeticError("candidate and frozen response disagree")
            changed = Revision(
                candidate,
                _examples(self.training.x, self.training.labels, old.practice, self.k, PRACTICE),
                _examples(self.review.x, self.review.labels, old.review, self.k, REVIEW),
            )
            stage = Lineage(changed, old, self.sources, self.previous.clock + 1)
        stage.pack()
        return stage, decision


def publish_protected(owner: Journal, profile: str, practice: Batch, review: Batch) -> Decision:
    previous = Lineage.load(owner.current, profile)
    if previous is None:
        raise ValueError("train an initial model with teach before protected revision")
    state, report = Evaluation(previous, practice, review).transition()
    owner.publish(state.clock, state.pack())
    return report
