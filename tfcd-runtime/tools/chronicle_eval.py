"""Independently enumerate every short equality relation and check both chronologies."""

from __future__ import annotations

import argparse
import json
import lzma
from collections import deque
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import chronicle_stream as capture
import listen_clock as trial
import listen_source as data
from chronicle_stream import MODES, sha
from observer_recovery import encoded

from tfcd.artifacts import digest, write
from tfcd.chronicle import CAPACITY, Chronicle
from tfcd.chronicle_room import search
from tfcd.journal import Record
from tfcd.life import Mind
from tfcd.life_room import receipt
from tfcd.living import Life
from tfcd.recall import Index, observed
from tfcd.trace import ensure

SCHEMA = "tfcd.chronicle.v1"


def all_words(s="A"):
    if len(s) >= 3:
        yield s
    if len(s) < 7:
        for x in "ABCDEFG":
            if x != s[-1]:
                yield from all_words(s + x)
            if x not in s:
                break


WORDS = tuple(all_words())
SHORT = tuple(q for q in WORDS if len(q) <= 4)
QUESTIONS = tuple((w,) for w in WORDS) + tuple(product(SHORT, repeat=2))


def letters(seq):
    distinct = list(dict.fromkeys(seq))
    return "".join(chr(65 + distinct.index(x)) for x in seq)


def blank():
    return dict(total=0, separate=0, first=None, last=None, following=[0] * 8, gap=0, edge=0)


def reference(rows):
    """Count contiguous windows directly. Never use distance encoding or the pattern compiler."""
    counts = {k: blank() for k in QUESTIONS}
    available = {}

    def note(word, start, end):
        info = counts[word]
        info["total"] += 1
        if start >= available.get(word, 0):
            info["separate"] += 1
            available[word] = end
        instance = dict(
            start=rows[start][0], end=rows[end - 1][0], values=tuple(e[1] for e in rows[start:end])
        )
        if not info["first"]:
            info["first"] = instance
        info["last"] = instance
        if end == len(rows):
            info["edge"] += 1
        elif rows[end][2]:
            info["gap"] += 1
        else:
            info["following"][rows[end][1]] += 1

    for i in range(len(rows)):
        values = []
        for j in range(i, min(len(rows), i + 7)):
            if j > i and rows[j][2]:
                break
            values.append(rows[j][1])
            if len(values) >= 3:
                note((letters(values),), i, j + 1)
            for split in (2, 3):
                if 3 <= len(values) - split <= 4:
                    note((letters(values[: split + 1]), letters(values[split:])), i, j + 1)
    return counts


def tally(counts, correct):
    keys = [k for k in QUESTIONS if correct[k]["total"]]
    return dict(
        present=sum(bool(counts[k]["total"]) for k in keys),
        equal=sum(counts[k] == correct[k] for k in keys),
        examples=sum(v["total"] for v in counts.values()),
        separate=sum(v["separate"] for v in counts.values()),
        following=sum(sum(v["following"]) for v in counts.values()),
        breaks=sum(v["gap"] for v in counts.values()),
        edge=sum(v["edge"] for v in counts.values()),
        digest=sha(encoded([counts[k] for k in QUESTIONS])),
    )


def examine(all_rows, recent, log, lo, hi):
    def clip(rows):
        return [e for e in rows if lo <= e[0] <= hi]

    truth = reference(clip(all_rows))
    summary = dict(since=lo, until=hi, full=tally(truth, truth))
    for key, read in (("recent", recent), ("extended", log)):
        rows = clip(read)
        expect = truth if len(rows) == sum(lo <= e[0] <= hi for e in all_rows) else reference(rows)
        index = Index.build(rows)
        actual = {}
        for k in QUESTIONS:
            r = search(index, k)
            ensure(r.pop("rules") == k and r.pop("events") == len(rows), "wrong interval")
            ensure(r == expect[k], "incorrect instances, boundaries or successor counts")
            ensure(r["total"] <= truth[k]["total"], "phantom episode")
            actual[k] = r
        summary[key] = dict(
            retained=len(rows),
            partial=bool(len(read) < len(all_rows) and lo < read[0][0]),
            **tally(actual, truth),
        )
    return summary


def expected_space(rows):
    n = len(rows)
    if not n:
        return 0, 0
    space = 1
    for i in range(n - 1, 0, -1):
        gap = rows[i][0] - rows[i - 1][0] - 2
        ensure(gap >= 0, "missing debounce")
        length = max(1, (gap.bit_length() + 4 + 6) // 7)
        if space + length > 4096:
            return i, space
        space += length
    return 0, space


def check_prefix(key, mind, rows):
    life = mind.living
    log = mind.chronicle
    at = life.study.cursor
    start, space = expected_space(rows)
    long = list(log.events())
    recent = list(observed(life.study))
    ensure(
        tuple(rows[start:]) == tuple(long)
        and len(log.data) == space
        and log.dropped == start
        and tuple(rows[-16:]) == tuple(recent)
        and life.changes == len(rows),
        "confirmed state or time differs",
    )
    size = len(mind.pack())
    ordinary = len(Mind(clock=mind.clock, living=life).pack())
    quarter = at // 4
    return dict(
        key=key,
        seconds=at,
        changes=len(rows),
        starts=sum(e[2] for e in rows),
        dropped=start,
        space=space,
        bytes=size,
        base=ordinary,
        added=size - ordinary,
        checked=3 * len(QUESTIONS),
        **{
            name: examine(rows, recent, long, lo, hi)
            for name, lo, hi in (("whole", 1, at), ("old", 1, quarter), ("new", at - quarter + 1, at))
        },
    )


def inspect_output(raw, r, origin, mask, mode):
    pending = deque()
    stream = iter(raw.splitlines())
    through = Mind.recover(SimpleNamespace(current=r)).living.through
    durable = []
    seen = 0
    peak = 0
    if mode == "queued":
        head = json.loads(next(stream))
        ensure(
            head
            == dict(
                kind="start",
                through=through,
                revision=r.generation,
                sha256=r.digest,
                limit=4,
                physical_authority=False,
            ),
            "bad opening",
        )
    slots = [i for i, x in enumerate(mask) if x != data.UNSEEN]
    for line in stream:
        obj = json.loads(line)
        ensure(obj["physical_authority"] is False, "device authority")
        if mode == "sync":
            durable.append(obj)
        elif obj["kind"] == "volatile":
            second, point = divmod(seen, 25)
            seen += 1
            t = (origin + slots[second]) * trial.NS + point * trial.P
            if point == 24:
                pending.append((seen, t))
            peak = max(peak, len(pending))
            ensure(
                peak <= 4
                and obj
                == dict(
                    kind="volatile",
                    line=seen,
                    at_ns=t,
                    pending=(point + 1) % 25,
                    queued=len(pending),
                    complete=point == 24,
                    through=through,
                    physical_authority=False,
                ),
                "wrong volatile receipt",
            )
        elif obj["kind"] == "durable":
            index, through = pending.popleft()
            ensure(obj.pop("line") == index and obj["at_ns"] == through, "reordered commits")
            obj.pop("kind")
            durable.append(obj)
        else:
            ensure(
                seen == len(slots) * 25
                and not pending
                and not next(stream, None)
                and obj
                == dict(
                    kind="end",
                    lines=seen,
                    through=through,
                    commits=len(slots),
                    peak=peak,
                    pending=0,
                    discarded=0,
                    segment=False,
                    physical_authority=False,
                ),
                "unfinished output",
            )
            break
    else:
        ensure(mode == "sync", "no final receipt")
    ensure(len(durable) == len(slots), "lost commit")
    return durable, peak


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def replay(r, key, masks, origin, outputs, rows):
    mind = Mind.recover(SimpleNamespace(current=r))
    agent = mind.living
    log = mind.chronicle
    stable = previous = None
    last = -2
    n = 0
    for i, code in enumerate(masks.tolist()):
        if code == data.UNSEEN:
            continue
        gap = i != last + 1
        last = i
        if gap:
            stable = previous = None
        if code == previous and stable != code:
            rows.append((agent.study.cursor + 1, code, stable is None))
            stable = code
        previous = code
        stamp = (origin + i) * trial.NS + 24 * trial.P
        old = agent.changes
        trip = agent.listen(code + 16 * gap, stamp)
        # Rebuild the serial journal from the source, not from receipt contents.
        next_mind = Mind(clock=agent.clock + 1, living=agent, chronicle=log)
        log = next_mind.chronicle
        r = Record(r.generation + 1, 0, next_mind.clock, bytes.fromhex(r.digest), next_mind.pack())
        x = agent.study
        predicted = x.prediction()
        expected = dict(
            at_ns=stamp,
            second=x.cursor,
            mask=code,
            segment=gap,
            discarded=0,
            stable=stable,
            changes=len(rows),
            predict=predicted.likely if predicted else None,
            order=x.ideas.predict() if predicted else None,
            trial=receipt(agent, trip) if trip else None,
            tick=r.tick,
            revision=r.generation,
            sha256=r.digest,
            physical_authority=False,
        )
        ensure(canonical(expected) == canonical(outputs["queued"][n]), "wrong durable result")
        expected["confirmed"] = x.history[-1]._asdict() if len(rows) != old else None
        ensure(canonical(expected) == canonical(outputs["sync"][n]), "wrong synchronous result")
        n += 1
    mind = Mind.recover(SimpleNamespace(current=r))
    ensure(n == len(outputs["sync"]) and mind.pack() == r.data, "bad end state")
    return r, check_prefix(key, mind, rows)


def read(path):
    return json.loads(path.read_bytes())


def analyse(cache, root):
    catalog = data.source(cache)
    sources = capture.sources()
    origin = Record(0, 0, 0, bytes(32), b"")
    life = Life.create(live=True)
    r = Record(
        1, 0, 1, bytes.fromhex(origin.digest), Mind(clock=1, living=life, chronicle=Chronicle()).pack()
    )
    meta = {}
    for mode in MODES:
        folder = root / mode
        m = read(folder / "record.json")
        ensure(
            (folder / "initial.bin").read_bytes() == r.encode()
            and m
            == dict(
                schema=capture.VERSION,
                mode=mode,
                files=sources,
                input=digest(cache / "input.json"),
                initial=r.digest,
                parts=m["parts"],
            )
            and len(m["parts"]) == len(data.ORDER),
            "unexpected starting point",
        )
        meta[mode] = m
    results = []
    rows = []
    base = 0
    for i, key in enumerate(data.ORDER):
        mask, x = data.read(cache, key, catalog["people"][key], verify=True)
        source = sha(b"".join(trial.packets(x, base, mask)))
        outputs = {}
        peaks = {}
        for mode in MODES:
            folder = root / mode / key
            path = folder / "output.xz"
            obj = meta[mode]["parts"][i]
            raw = lzma.decompress(path.read_bytes())
            ensure(
                obj
                == dict(
                    key=key,
                    base=base,
                    valid=len(x),
                    before=r.digest,
                    after=obj["after"],
                    input=source,
                    output=sha(raw),
                    archive=digest(path),
                ),
                "different stream",
            )
            outputs[mode], peaks[mode] = inspect_output(raw, r, base, mask, mode)
        r, part = replay(r, key, mask, base, outputs, rows)
        for mode in MODES:
            ensure(
                meta[mode]["parts"][i]["after"] == r.digest
                and (root / mode / key / "state.bin").read_bytes() == r.encode(),
                "different restart",
            )
        results.append(dict(peak=peaks["queued"], **part))
        base += len(mask) + 1
    for mode in MODES:
        ensure((root / mode / "private" / "state").read_bytes() == r.encode(), "different final state")
    return dict(
        schema=SCHEMA,
        modes=meta,
        parts=results,
        queries=sum(m["checked"] for m in results),
        single=len(WORDS),
        paired=len(QUESTIONS) - len(WORDS),
        final=r.digest,
    )


def audit(report, cache=None, root=None):
    ensure(
        report["schema"] == SCHEMA
        and CAPACITY == 4096
        and report["single"] == len(WORDS) == 277
        and report["paired"] == len(QUESTIONS) - len(WORDS) == 49
        and report["queries"] == 18582
        and [v["key"] for v in report["parts"]] == list(data.ORDER)
        and tuple(report["parts"][i]["seconds"] for i in (2, 9, 18)) == (8278, 24311, 45464)
        and report["parts"][2]["changes"] == 520,
        "invalid study",
    )
    for mode in MODES:
        d = report["modes"][mode]
        ensure(
            d["mode"] == mode
            and d["files"] == capture.sources()
            and d["schema"] == capture.VERSION
            and len(d["parts"]) == 19
            and d["parts"][-1]["after"] == report["final"],
            "invalid run",
        )
        state = d["initial"]
        for item, part in zip(d["parts"], report["parts"], strict=True):
            ensure(item["key"] == part["key"] and item["before"] == state, "broken state chain")
            state = item["after"]
    for first, second in zip(
        report["modes"]["sync"]["parts"], report["modes"]["queued"]["parts"], strict=True
    ):
        ensure(
            all(first[k] == second[k] for k in ("key", "base", "valid", "before", "after", "input")),
            "different work",
        )
    for part in report["parts"]:
        ensure(
            1 <= part["peak"] <= 4
            and part["checked"] == 978
            and 0 < part["space"] <= 4096
            and part["added"] == part["bytes"] - part["base"] > part["space"]
            and 0 < part["starts"] <= part["changes"] <= part["seconds"] // 2,
            "invalid checkpoint",
        )
        for interval in ("whole", "old", "new"):
            t = part[interval]
            ensure(
                t["full"]["present"] == t["full"]["equal"] <= 326
                and 1 <= t["since"] <= t["until"] <= part["seconds"],
                "invalid query",
            )
            for k in ("recent", "extended", "full"):
                a = t[k]
                ensure(
                    0
                    <= a["equal"]
                    <= a["present"]
                    <= a["separate"]
                    <= a["examples"]
                    == a["following"] + a["breaks"] + a["edge"]
                    and len(bytes.fromhex(a["digest"])) == 32,
                    "inconsistent counts",
                )
            for k in ("present", "examples"):
                ensure(t["recent"][k] <= t["extended"][k] <= t["full"][k], "contradictory search")
            for k in ("recent", "extended"):
                if not t[k]["partial"]:
                    ensure(t[k]["digest"] == t["full"]["digest"], "incomplete claimed evidence")
        ensure(
            part["whole"]["extended"]["retained"] + part["dropped"] == part["changes"]
            and part["whole"]["recent"]["retained"] == min(16, part["changes"]),
            "wrong coverage",
        )
    if root:
        ensure(analyse(cache, root) == report, "changed chronology study")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = analyse(args.cache, args.root)
    audit(result)
    write(args.output, result)
    part = result["parts"][-1]
    print(result["queries"], part["space"], part["added"], part["whole"])
