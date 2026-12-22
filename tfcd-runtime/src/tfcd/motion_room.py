"""Local hands-on motion lessons with separate prediction, teaching and simulated checks."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import groupby
from typing import TYPE_CHECKING, Any

from .confirm import confirm
from .field import word_ok
from .grove import CHUNK
from .landmarks import COSINE, RATIO
from .motion_book import Link, MotionBook
from .motion_data import DURATIONS, foundation, prompt
from .movement import BAND, SITES
from .recipes import integer
from .relations import Parallels
from .scout import Choice, Reader, Receipt, choose
from .stations import active, respond
from .support import REASONS, Witnesses
from .workrooms import ROOMS
from .workshop import Workshop

if TYPE_CHECKING:
    from .lab import Lab

SECOND_NS = 10**9


@lru_cache(maxsize=3)
def exercises(person: int) -> tuple[int, ...]:
    """Practice only. The comparison experiment never uses selected clips."""
    position = 0
    starts = []
    for name, run in groupby(prompt(person, i)[1] for i in range(DURATIONS[person - 1])):
        n = sum(1 for _ in run)
        if name and n >= CHUNK:
            starts.append(position + (n - CHUNK) // 2)
        position += n
    return tuple(starts)


def watch(reader: Reader, person: int, start: int) -> tuple[tuple[Choice, ...], Receipt]:
    prompt(person, start)
    integer(start, DURATIONS[person - 1] - CHUNK)
    observations = tuple(
        reader.observe(prompt(person, i)[0], i * SECOND_NS) for i in range(start, start + CHUNK)
    )
    return observations, choose(observations, reader.lessons)


def reason(reader: Reader, choice: Choice) -> dict[str, Any]:
    """A real path, not a post hoc surrogate or a confidence probability."""
    tree_set = reader.forest
    anchors = reader.teacher.landmarks
    if not anchors:
        raise ValueError("missing demonstration references")
    y = choice.outcome
    votes: list[dict[str, Any]] = [
        dict(word=w, count=n) for w, n in zip(tree_set.words, y.votes, strict=True) if n
    ]
    votes.sort(key=lambda pair: -int(pair["count"]))
    paths = []
    for i, tree in enumerate(tree_set.trees, 1):
        word, chain = tree.walk(choice.code)
        rules = []
        for step in chain:
            k = step.feature
            value = choice.code[k]
            unit = RATIO if k % BAND < 7 else COSINE
            rules.append(
                dict(
                    description=anchors.term(k),
                    value=value,
                    limit=step.boundary,
                    unit=unit,
                    lower=value <= step.boundary,
                )
            )
        paths.append(dict(index=i, word=tree_set.words[word], rules=rules))
    missing = [
        dict(site=label, word=tree_set.without(choice.code, 1 << site))
        for site, label in enumerate(SITES)
    ]
    return dict(votes=votes, paths=paths, missing=missing)


def target(work: Workshop, link: Link, dest: str) -> tuple[int, ...]:
    source = work.pages[link.place]
    other = work.pages[dest]
    if link.goal not in source.skills or not source.skills[link.goal].valid(source.book):
        return ()
    if dest == link.place:
        return (link.goal,)
    if not source.book.chart or not other.book.chart:
        return ()
    return Parallels.find(source.book, other.book).meanings(link.goal)


def related(work: Workshop, link: Link) -> dict[str, Any]:
    origin = work.pages[link.place]
    rows = []
    for name, page in work.pages.items():
        names = [page.names[i] for i in target(work, link, name)]
        text = respond(work, "如何取得" + names[0]) if len(names) == 1 else ""
        rows.append(dict(place=name, room=ROOMS[name], names=names, text=text))
    return dict(
        word=link.word,
        tick=link.tick,
        room=ROOMS[link.place],
        product=origin.names[link.goal],
        live=bool(target(work, link, link.place)),
        rows=rows,
    )


def explain(lab: Lab, q: str) -> dict[str, Any]:
    """Read-only questions from the main conversation."""
    if not isinstance(q, str) or len(q) > 64:
        raise ValueError("short motion question required")
    word = q.strip().rstrip("？?。").removeprefix("動作詞").strip()
    book = lab.mind.motion or MotionBook()
    entries = [e for e in book.examples if not word or e.word == word]
    link = next((item for item in book.links if item.word == word), None)
    if not word:
        words = list(dict.fromkeys(e.word for e in entries))
        text = "我在動作詞典學過「" + "、".join(words) + "」。" if words else "還沒有本地示範。"
    elif not entries:
        text = "在動作詞典中沒有教過這個名稱。"
    else:
        last = entries[-1]
        source = "資料集標記" if last.teacher else "你給的名稱"
        text = f"「{word}」有 {len(entries)} 個本地示範。最近一次是第 {last.person} 人的第 {last.second + 1} 秒，採用{source}。"
        if link:
            info = related(active(lab), link)
            text += f"你把它連到{info['room']}的「{info['product']}」。"
            if not info["live"]:
                text += "舊做法已撤回，先暫停聯想。"
            else:
                for row in info["rows"]:
                    if row["names"]:
                        if len(row["names"]) == 1:
                            text += f"{row['room']}的「{row['names'][0]}」。" + row["text"]
                        else:
                            text += row["room"] + "仍有多個可能。"
    return dict(
        kind="motion",
        source="動作詞典",
        text=text,
        keys=[],
        path=[],
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )


def publish(lab: Lab, book: MotionBook, *, forgot: str | None = None) -> None:
    diary = lab.mind.diary
    if diary is not None and book.examples != (lab.mind.motion or MotionBook()).examples:
        diary = diary.changed(lab.mind.clock + 1, forgot)
    updated = replace(
        lab.mind, motion=book if book.examples else None, clock=lab.mind.clock + 1, diary=diary
    )
    payload = updated.pack()
    lab.revoked = True
    lab.token = None
    lab.dialogue.previous = None
    lab.owner.publish(updated.clock, payload)
    lab.mind = updated
    lab.revoked = False


def check_support(book: MotionBook, group: tuple[Choice, ...]) -> list[dict[str, Any]]:
    lookup = Witnesses(book.reader)
    rows = []
    for item in group:
        support = lookup.inspect(item)
        local = book.examples[support.lesson] if support.lesson is not None else None
        rows.append(
            dict(
                answer=item.outcome.label if support.accepts else None,
                reason=support.reason,
                note=REASONS[support.reason],
                nearest=support.nearest,
                rival=support.rival,
                lesson=dict(person=local.person, second=local.second, tick=local.tick) if local else None,
            )
        )
    return rows


def display(lab: Lab, person: int, start: int, record: dict[str, Any] | None) -> dict[str, Any]:
    book = lab.mind.motion or MotionBook()
    work = active(lab)
    reader = book.reader
    batch, query = watch(reader, person, start)
    prior = next((r for r in book.examples if (r.person, r.second) == (person, start + query.slot)), None)
    totals = Counter(e.word for e in book.examples)
    products = [
        dict(place=name, room=ROOMS[name], goal=k, word=page.names[k], trips=page.trips[k])
        for name, page in work.pages.items()
        for k in sorted(page.skills)
        if page.skills[k].valid(page.book)
    ]
    return dict(
        person=person,
        start=start,
        length=DURATIONS[person - 1],
        practice=exercises(person),
        query=query._asdict(),
        taught=prior.word if prior else None,
        series=[
            dict(
                word=c.outcome.label,
                first=c.outcome.certain,
                second=c.outcome.rival,
                levels=[c.code[i * BAND] / RATIO for i in range(3)],
            )
            for c in batch
        ],
        reason=reason(reader, batch[query.slot]),
        support=check_support(book, batch),
        count=len(book.examples),
        words=[dict(word=w, n=n) for w, n in totals.items()],
        history=[
            dict(word=e.word, person=e.person, second=e.second, tick=e.tick, public=e.teacher)
            for e in book.examples[-6:][::-1]
        ],
        nodes=sum(len(t.nodes) for t in reader.forest.trees),
        prior=len(foundation().donors),
        products=products,
        links=[related(work, link) for link in book.links],
        can_verify=not work.plan,
        latest=record,
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    base = {"action", "op", "person", "start"}
    person, start = r["person"], r["start"]
    op = r["op"]
    if op == "look" and set(r) == base:
        return display(lab, person, start, None)
    if r.get("sha256") != lab.owner.current.digest:
        raise ValueError("older teaching round")
    base.add("sha256")
    current = lab.mind.motion or MotionBook()
    batch, query = watch(current.reader, person, start)
    work = active(lab)
    tick = lab.mind.clock + 1
    record: dict[str, Any] = dict(op=op)
    if op in ("reveal", "teach") and set(r) == base | ({"slot", "word"} if op == "teach" else {"slot"}):
        if integer(r["slot"], CHUNK - 1) != query.slot:
            raise ValueError("only the requested instant may be named")
        second = start + query.slot
        chosen = batch[query.slot]
        reference = prompt(person, second)[1]
        record.update(person=person, second=second, reference=reference, before=chosen.outcome.label)
        if op == "teach" and r["word"] is None and reference is None:
            record["op"] = "reveal"
        elif op == "teach":
            updated = current.taught(tick, person, second, r["word"])
            after = updated.reader.forest.vote(chosen.code)
            record.update(word=updated.examples[-1].word, after=after.label, public=r["word"] is None)
            publish(lab, updated)
    elif op in ("forget", "unlink", "bind", "verify") and word_ok(r.get("word", "")):
        word = r["word"]
        record["word"] = word
        base.add("word")
        if op in ("forget", "unlink") and set(r) == base:
            publish(
                lab,
                current.forget(word) if op == "forget" else current.unlink(word),
                forgot=word if op == "forget" else None,
            )
        elif op == "bind" and set(r) == base | {"place", "goal"}:
            publish(lab, current.associate(tick, word, r["place"], r["goal"], work))
        elif op == "verify" and set(r) == base | {"place"}:
            assoc = next((item for item in current.links if item.word == word), None)
            if not assoc or r["place"] not in work.pages:
                raise ValueError("no teaching link")
            dest = r["place"]
            possibilities = target(work, assoc, dest)
            if len(possibilities) != 1:
                raise ValueError("no unique association")
            item = work.pages[dest].names[possibilities[0]]
            record.update(
                product=item, room=ROOMS[dest], proof=confirm(lab, "如何取得" + item, r["sha256"])
            )
        else:
            raise ValueError("unknown memory operation")
    else:
        raise ValueError("unknown lesson")
    return display(lab, person, start, record)
