"""Learn from public movement, plan on current evidence and test on a simulator."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .curiosity import select_world
from .induction import State
from .pattern_book import WORDS, Concept, Goal, PatternBook, Trial
from .pattern_samples import example, pool, recent
from .pattern_search import search, suitable
from .patterns import MAX
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab

# These targets are used exclusively by the optional teacher and the lesson selector.
COURSES = {"歸巢": "home", "折返": "back", "初訪": "fresh", "繞行": "detour", "單圈": "loop"}


def invalidate(lab: Lab) -> None:
    lab.dialogue.previous = None
    lab.token = None
    lab.diary_focus = None
    lab.sense_focus = None
    lab.sampling = None


def publish(lab: Lab, revision: PatternBook) -> None:
    state = replace(lab.mind, clock=lab.mind.clock + 1, patterns=revision)
    payload = state.pack()
    lab.revoked = True
    lab.owner.publish(state.clock, payload)
    lab.mind = state
    invalidate(lab)
    lab.revoked = False


def matchable(v: Concept, teacher: str) -> bool:
    return all(item.teacher == teacher for item in v.labels)


def learn(lab: Lab, word: str, key: str, yes: bool | None) -> dict[str, Any]:
    book = lab.mind.patterns
    v = book.get(word)
    changed = any(r.key == key for r in v.labels)
    after = book.teach(word, key, yes, "manual", lab.mind.clock + 1)
    publish(lab, after)
    return dict(
        kind="revise" if changed else "label",
        word=word,
        key=key,
        answer=yes,
        before=v.theory().count,
        after=after.get(word).theory().count,
        reviewed=after.get(word).review().near.count,
        removed=len(book.trials) - len(after.trials),
    )


def teach(lab: Lab, word: str, teacher: str) -> dict[str, Any]:
    book = lab.mind.patterns
    v = book.get(word)
    q = v.ask()
    if not q or not matchable(v, teacher):
        raise ValueError("no question or different instructor")
    item = pool()[q.key]
    yes = example(teacher, item)
    chosen = book.teach(word, q.key, yes, teacher, lab.mind.clock + 1)
    publish(lab, chosen)
    return dict(
        kind="example",
        word=word,
        key=q.key,
        answer=yes,
        before=v.theory().count,
        after=chosen.get(word).theory().count,
        reviewed=chosen.get(word).review().near.count,
        checking=v.review().checking(q),
    )


def try_goal(
    lab: Lab, goal: Goal, world: str, *, copy: int = 0, avoid: State | None = None, fit: bool = False
) -> dict[str, Any]:
    mind = lab.mind
    book = mind.patterns
    intent = book.intent(goal)
    if not intent.ready:
        raise ValueError("teach positive and negative examples first")
    target = None
    if type(copy) is not int or copy not in (0, 3, 4, 5, 6, 7):
        raise ValueError("invalid sequence length")
    if copy:
        if not mind.senses:
            raise ValueError("no active observations")
        candidate = next((s for s in recent(mind.senses.trail) if len(s.masks) == copy), None)
        if candidate is None or intent.judge(candidate.key) is not True:
            raise ValueError("unrecognised current observation")
        target = candidate.key
    if world == "auto":
        world = select_world(mind)
    if world not in NAMES:
        raise ValueError("unknown world")
    info: dict[str, Any] = dict(world=world, goal=goal, word=goal.word, copy=copy, avoid=avoid, steps=0)
    if not suitable(intent, target):
        return dict(kind="incompatible", **info)
    usage = book.totals().get((world, goal))
    done = usage.completed() if usage else frozenset()
    result = None
    if fit and mind.ready(world) and 0 < mind.trial_budget < MAX - 1:
        result = search(
            mind.models[world],
            mind.position[world],
            intent,
            limit=mind.trial_budget,
            done=done,
            required=target,
            avoid=avoid,
        )
        if result.result is None:
            result = None
    if not mind.ready(world) or (mind.trial_budget < MAX - 1 and result is None):
        before = mind.clock
        lab.train(world, adaptive=True)
        info["steps"] = mind.clock - before
    if not mind.ready(world):
        return dict(kind="uncertain", **info)
    result = result or search(
        mind.models[world],
        mind.position[world],
        intent,
        limit=mind.trial_budget,
        done=done,
        required=target,
        avoid=avoid,
    )
    info.update(
        visits=result.visits,
        probes=result.probes,
        discarded=result.discarded,
        alternatives=result.alternatives,
    )
    plan = result.result
    if plan is None:
        return dict(kind="unreachable", **info)
    now = mind.clock
    source = lab.owner.current.digest
    lab.revoked = True
    invalidate(lab)
    lab.active = world
    accepted = mind.demonstrate(lab.worlds[world], list(plan.keys), list(plan.path), "", source)
    # The learned graph proposed the path. Only events actually observed can certify it.
    recorded = [row for row in mind.history if row[0] > now]
    seen: tuple[State, ...] = (plan.path[0], *(tuple(row[4]) for row in recorded))
    record = Trial(mind.clock, world, goal, plan.keys, plan.path, seen, source)
    if accepted != record.success:
        raise RuntimeError("trial and observed path disagree")
    mind.patterns = book.tried(record)
    lab.owner.publish(mind.clock, mind.pack())
    lab.revoked = False
    return dict(
        kind="travel" if accepted else "mismatch",
        **info,
        key=plan.key,
        unseen=plan.key not in intent.taught,
        repeated=plan.key in done,
        tick=record.tick,
    )


def choose_task(book: PatternBook, world: str | None = None) -> tuple[Goal, str | None]:
    """Test each completed term, then compose less practised compatible goals."""
    automatic = []
    available = []
    for i, (word, teacher) in enumerate(COURSES.items()):
        v = book.get(word)
        if not matchable(v, teacher) or (not v.labels and len(book.words) >= WORDS):
            continue
        if v.ask() is not None:
            automatic.append((i, word, teacher))
        elif v.mixed() and v.theory().count and suitable(book.intent(Goal(word))):
            available.append(word)
    # Complete one term before opening another. Test it at least once before continuing.
    totals = book.totals()
    for word in available:
        if not any(v.goal == Goal(word) for v in totals.values()):
            return Goal(word), None
    if automatic:
        _, w, t = min(automatic)
        return Goal(w), t
    if not available:
        raise ValueError("no available demonstration slots")
    ranked: list[tuple[int, int, int, Goal]] = []
    for i, w in enumerate(available):
        for j, second in enumerate(available):
            if i == j:
                continue
            for negate in (False, True):
                task = Goal(w, second, negate)
                intent = book.intent(task)
                # In a five-by-five grid at least a three-state sequence is required.
                if not suitable(intent):
                    continue
                last = [
                    q for q in totals.values() if q.goal == task and (world is None or q.world == world)
                ]
                ranked.append(
                    (
                        sum(v.attempts for v in last),
                        max((v.last for v in last), default=0),
                        len(ranked),
                        task,
                    )
                )
    return (min(ranked)[-1] if ranked else Goal(available[0])), None


def advance(lab: Lab, *, reuse: bool = True) -> dict[str, Any]:
    world = select_world(lab.mind)
    if reuse and lab.mind.ready(lab.active) and lab.mind.trial_budget >= MAX - 1:
        world = lab.active
    task, teacher = choose_task(lab.mind.patterns, world)
    if teacher:
        return teach(lab, task.word, teacher)
    return try_goal(lab, task, world if task.second else "auto")
