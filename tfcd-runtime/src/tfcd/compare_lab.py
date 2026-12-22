"""Give the learner measurements only. No source names or teacher programs enter a comparison."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from .activity import LABELS, excerpts
from .challenges import Challenge, Doubt, exercises, transformation
from .comparisons import ANSWERS, MAX_TOPICS, Card, Comparisons, Deck, Pair, card, name
from .grounding import clips
from .invention import Search, pivots, questions
from .invention import update as incorporate
from .probes import CHALLENGE, MENU, PASSIVE
from .rig import Pair as Machines

if TYPE_CHECKING:
    from .lab import Lab


@dataclass(frozen=True)
class Series:
    title: str
    unit: str
    names: tuple[str, ...]
    values: tuple[Card, ...]
    interval: str

    def show(self, i: int, j: int) -> dict[str, Any]:
        if not all(type(k) is int and 0 <= k < len(self.names) for k in (i, j)) or i == j:
            raise ValueError("select two different readings")
        return dict(
            title=self.title,
            unit=self.unit,
            interval=self.interval,
            channels=[dict(index=k, label=self.names[k], values=self.values[k]) for k in (i, j)],
        )


def accelerations(x: np.ndarray[Any, Any], size: int) -> tuple[Card, ...]:
    values = np.linalg.norm(x.astype(np.float64), axis=-1)
    return tuple(
        card(r)
        for r in np.rint(values.reshape(len(x), -1, size).mean(axis=-1) * 1000).astype(np.int64).tolist()
    )


@lru_cache(maxsize=32)
def sources(seed: int) -> dict[str, Series]:
    x, labels = clips()
    entries = {}
    for j, (code, title) in enumerate(
        zip(("chest", "arm", "leg"), ("軀幹", "右臂", "右腿"), strict=True)
    ):
        entries[code] = Series(
            "穿戴訊號 · " + title, "m/s²", tuple(labels), accelerations(x[:, j], 5), "0.2 秒"
        )
    entries["phone"] = Series("手機 · 腰部", "g", tuple(LABELS), accelerations(excerpts(), 8), "0.16 秒")
    rig = Machines(seed)
    jobs = (PASSIVE, *MENU, CHALLENGE)
    for key, title, unit, plant in (
        ("cart", "模擬滑車", "m/s", rig.cart),
        ("voltage", "模擬電路", "V", rig.circuit),
    ):
        readings = tuple(
            card([round(v * 1000) for v in plant.observe(pattern, seed, j, noisy=False).x])
            for j, pattern in enumerate(jobs)
        )
        entries[key] = Series(title, unit, tuple(op.name for op in jobs), readings, "0.1 秒")
    return entries


@lru_cache(maxsize=12)
def deck(seed: int, key: str) -> Deck:
    return Deck(sources(seed)[key].values)


def update(app: Lab, book: Comparisons) -> None:
    if app.revoked or app.owner.current.tick != app.mind.clock:
        raise RuntimeError("reopen after write failure")
    fresh = replace(app.mind, clock=app.mind.clock + 1, comparisons=book)
    payload = fresh.pack()
    app.revoked = True
    app.token = None
    app.dialogue.previous = None
    app.owner.publish(fresh.clock, payload)
    app.mind = fresh
    app.revoked = False


def counterexample(review: Challenge) -> dict[str, Any] | None:
    index = review.question
    if index is None:
        return None
    pair = exercises(review.contrast)[index]
    fragment = Series("查證用合成曲線", "相對值", ("合成甲", "合成乙"), (pair.left, pair.right), "1 格")
    return dict(
        **fragment.show(0, 1),
        identity=pair.identity,
        review=True,
        transformation=transformation(index),
        split=[(review.state.twice & mask).bit_count() for mask in pair.votes],
        after=[review.state.vote(mask).n for mask in pair.votes],
    )


def composition(search: Search) -> dict[str, Any] | None:
    j = search.question
    if j is None:
        return None
    p = search.pair(j)
    repeated = j >= len(questions()) + len(pivots())
    labels = ("舊例甲", "舊例乙") if repeated else ("合成甲", "合成乙")
    fragment = Series("新規則測試", "相對值", labels, (p.left, p.right), "1 格")
    return dict(
        **fragment.show(0, 1),
        identity=p.identity,
        extension=True,
        repeated=repeated,
        parity=not repeated and j >= len(questions()),
        split=[(search.masks[-1] & mask).bit_count() for mask in search.votes(j)],
        after=[incorporate(search.masks, mask)[-1].bit_count() for mask in search.votes(j)],
    )


def exchange(app: Lab, request: dict[str, Any]) -> dict[str, Any]:
    fields = {"action", "op"}
    op = request["op"]
    info: dict[str, Any] = {}
    choices = sources(app.seed)
    book = app.mind.comparisons
    if op == "open" and set(request) == fields:
        info["sources"] = {k: dict(title=v.title, unit=v.unit, names=v.names) for k, v in choices.items()}
        info["limit"] = MAX_TOPICS
    else:
        if request.get("sha256") != app.owner.current.digest:
            raise ValueError("data changed")
        fields.update(["sha256", "word", "source"])
        key = request["source"]
        active = choices[key]
        word = name(request["word"])
        topic = book.topic(word)
        if op == "judge" and set(request) == fields | {"i", "j", "after"}:
            i, j = request["i"], request["j"]
            info["pair"] = active.show(i, j)
            test = Pair(active.values[i], active.values[j])
            after = request["after"]
            words = [word] if after == "" else [word, name(after)]
            info["answer"] = book.compare(words, test)
        elif op == "undo" and set(request) == fields:
            book = book.undo(word)
            update(app, book)
        elif op in ("grow", "extend") or (op == "help" and word in book.extensions):
            if word not in book.extensions and word not in book.checks and Doubt.read(topic).twice:
                raise ValueError("finish reviewing the original rules first")
            search = book.propose(word)
            asked = composition(search)
            if op == "extend":
                if (
                    set(request) != fields | {"identity", "label"}
                    or not asked
                    or asked["identity"] != request["identity"]
                ):
                    raise ValueError("stale composition question")
                book = book.extend(word, ANSWERS.index(request["label"]))
                update(app, book)
                search = book.searches[word]
                asked = composition(search)
            elif set(request) != fields:
                raise ValueError("unexpected composition fields")
            if asked:
                info["question"] = asked
            if word not in book.extensions:
                info["preview"] = search.status()
        elif op in ("probe", "check") or (op == "help" and word in book.checks):
            if word in book.extensions:
                raise ValueError("finish or undo the composition questions")
            review = book.verified.get(word)
            if review is None:
                review = Challenge.from_topic(topic, (), book.contrast)
            asked = counterexample(review)
            if op == "check":
                if (
                    set(request) != fields | {"identity", "label"}
                    or not asked
                    or asked["identity"] != request["identity"]
                ):
                    raise ValueError("stale counterexample")
                book = book.check(word, ANSWERS.index(request["label"]))
                update(app, book)
                review = book.verified[word]
                asked = counterexample(review)
            elif set(request) != fields:
                raise ValueError("unexpected challenge fields")
            if asked:
                info["question"] = asked
            if word not in book.checks:
                info["preview"] = review.status()
        elif op in ("help", "teach"):
            query = deck(app.seed, key).question(topic)
            if op == "teach":
                if (
                    set(request) != fields | {"identity", "label"}
                    or not query
                    or query.pair.identity != request["identity"]
                ):
                    raise ValueError("stale question")
                book = book.learn(word, query.pair, ANSWERS.index(request["label"]))
                update(app, book)
                topic = book.topic(word)
                query = deck(app.seed, key).question(topic)
            elif set(request) != fields:
                raise ValueError("only ask for a comparison")
            if query:
                info["question"] = dict(**query.show(topic.model), **active.show(query.i, query.j))
        else:
            raise ValueError("unknown comparison")
        info["topic"] = book.status(word)
        history = book.topic(word).history
        if word in book.extensions:
            s = book.searches[word]
            info["last"] = dict(
                label=ANSWERS[s.answers[-1]],
                size=len(s.pair(s.chosen[-1]).left),
                identity=s.pair(s.chosen[-1]).identity,
                extension=True,
            )
        elif word in book.checks:
            c = book.verified[word]
            info["can_extend"] = c.complete
            info["last"] = dict(
                label=ANSWERS[c.answers[-1]],
                size=25,
                identity=exercises(c.contrast)[c.chosen[-1]].identity,
                review=True,
            )
        elif history:
            info["can_review"] = bool(Doubt.read(book.topic(word)).twice)
            info["can_extend"] = not info["can_review"]
            last = history[-1]
            info["last"] = dict(
                label=ANSWERS[last.answer], size=len(last.pair.left), identity=last.pair.identity
            )
    return dict(
        physical_authority=False,
        sha256=app.owner.current.digest,
        words={k: book.status(k) for k in book.items},
        **info,
    )


def answer(lab: Lab, q: str) -> dict[str, Any]:
    lab.token = None
    lab.dialogue.previous = None
    if len(q) > 96:
        raise ValueError("question too long")
    fields = q.strip().rstrip("？?").split()
    book = lab.mind.comparisons
    if fields == ["比較詞"]:
        text = (
            "教過的比較詞有" + "、".join(sorted(book.items)) + "。" if book.items else "尚未示範比較詞。"
        )
    elif len(fields) == 2 and fields[0] == "比較詞":
        text = book.status(fields[1])["text"]
    elif len(fields) in (5, 6) and fields[0] == "比較訊號":
        _, term, site, i, j, *rest = fields
        key = {
            "軀幹": "chest",
            "右臂": "arm",
            "右腿": "leg",
            "手機": "phone",
            "滑車": "cart",
            "電路": "voltage",
        }.get(site, "")
        if key not in sources(lab.seed):
            raise ValueError("unknown measurement")
        out = exchange(
            lab,
            dict(
                action="compare",
                op="judge",
                word=term,
                source=key,
                i=int(i) - 1,
                j=int(j) - 1,
                after=rest[0] if rest else "",
                sha256=lab.owner.current.digest,
            ),
        )
        text = f"{site}第 {i} 段（左）和第 {j} 段（右）。" + out["answer"]["text"]
    else:
        text = "可以問「比較詞 起伏」或「比較訊號 起伏 電路 1 2」。"
    return dict(
        kind="comparison",
        text=text,
        source="比較示範",
        keys=[],
        path=[],
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )
