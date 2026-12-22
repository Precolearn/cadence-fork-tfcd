"""Point twice at a sensory concept, then navigate to a previously unseen event."""

import argparse
import hashlib
import itertools
from collections import Counter
from pathlib import Path

import agent_replay
import grounded_eval as bench
import scene_inquiry as trial

from tfcd.artifacts import digest, write
from tfcd.experience import METER_SHA, tape
from tfcd.intervals import changes
from tfcd.journal import Record
from tfcd.lesson_store import restore
from tfcd.life import Mind
from tfcd.memory_scene import LAYOUT, ORIENTATION, START, Pointing, Words, board, extend, transitions
from tfcd.scene_rules import LessonBook
from tfcd.tiles import LEFT, RIGHT, STEP, WAIT
from tfcd.trace import ensure

SCHEMA = "tfcd.memory.scene.v1"
CODES = ((51, 53, 50), (61, 67, 65, 63))
BASE = "compositional_splits"
MODES = ("reuse", "one", "blank", "fixed", "changed", "retaught")
LIMIT = 8192


def files():
    return {
        **trial.files(),
        **{
            p: digest(bench.ROOT / p)
            for p in (
                "research/MEMORY_SCENE_PROTOCOL.md",
                "src/tfcd/memory_scene.py",
                "tests/test_memory_scene.py",
                "tools/memory_scene_eval.py",
                "src/tfcd/scene_rules.py",
                "src/tfcd/intervals.py",
                "src/tfcd/experience.py",
                "src/tfcd/data/electric.bin",
            )
        },
    }


def earlier(cache):
    folder = cache / BASE
    index = bench.read(folder / "index.json")
    ensure(index["development"], "training and development data only")
    bench.validate_cache(folder, index, False)
    catalog = trial.Catalog(folder)
    ids, views = catalog.pool(301)
    example = trial.schedule(views, ids, trial.Teacher(folder), "contrast")
    data = example["snapshots"]["128"][0]
    book = restore(data)
    tokens = index["tokens"]
    words = Words(
        tuple(tokens.index(k) for k in ("walk", "to", "a")), tokens.index("small"), tokens.index("big")
    )
    return book.compile(), words, hashlib.sha256(data).hexdigest()


def groups(trace):
    record = bench.read(trace / "report.json")
    last = Record.decode((trace / "p9" / "state.bin").read_bytes())
    ensure(last.digest == record["end"] and record["method"] == "compact", "different memory")
    log = Mind.recover(agent_replay.Shadow(last)).chronicle
    ensure(log and log.total == log.size == 4205, "incomplete event memory")
    points = tuple(log.events())
    info = []
    data = []
    stop = 0
    for k, item in enumerate(record["parts"]):
        begin = stop
        key = ("m" + str(k + 1)) if k < 10 else "p" + str(k - 9)
        stop = item["kept"]
        segment = points[begin:stop]
        ensure(
            item["key"] == key and not item["dropped"] and (not segment or segment[0].first),
            "incorrect subject",
        )
        sample = tuple(transitions(segment))
        count = len(sample)
        info.append(dict(subject=key, events=len(segment), usable=count, remainder=count % 8))
        data.append(sample)
    ensure(len(data) == 19 and stop == 4205, "missing subjects")
    electrical = tuple(itertools.islice(transitions(changes(tape("electric"))), LIMIT * 2))
    ensure(len(electrical) == LIMIT * 2, "missing meter records")
    return dict(record=last.digest, groups=info, meter=METER_SHA), data, electrical


def demonstrate(training, shift=0, one=False):
    labels = {}
    used = {}
    for step, example in enumerate(training):
        marker = example.tile(0, shift)
        for axis, feature in enumerate(example.axes):
            word = CODES[axis][feature]
            old = labels.get(word, Pointing())
            if not old.count or (
                not one and old.status == "ambiguous" and (old.form, old.hue) != (marker.form, marker.hue)
            ):
                labels[word] = old.show(marker)
                used.setdefault(str(word), []).append(step)
    return labels, used


def questions():
    for x in [None, 0, 1, 2]:
        for y in [None, 0, 1, 2, 3]:
            if (x, y) == (None, None):
                continue
            fields = tuple(CODES[i][v] for i, v in enumerate((x, y)) if v is not None)
            for bigger in (False, True):
                yield x, y, fields, bigger


def truth(rows, x, y, big):
    # Score from the original masks and ordinal differences. Never inspect
    # learned meanings, display codes or the model's motion decoder here.
    values = []
    for i, row in enumerate(rows):
        a, b = row.before.state, row.after.state
        difference = sum((a & w) != (b & w) for w in (1, 2, 4)) - 1
        both = int(bool(b & 2)) + 2 * int(bool(b & 4))
        if (x is None or x == difference) and (y is None or y == both):
            dt = row.after.at - row.before.at
            band = 1 if dt <= 2 else 2 if dt <= 4 else 3 if dt <= 8 else 4
            values.append((band, LAYOUT[i], dt))
    if not values:
        return 0, (), False
    best = (max if big else min)(v[0] for v in values)
    winners = tuple(c for r, c, d in values if r == best)
    many = len({d for r, c, d in values if r == best}) > 1
    return len(values), winners, many


def walk(actions):
    if actions is None:
        return None
    y, x = divmod(START, 6)
    facing = ORIENTATION
    for step in actions:
        if step == STEP:
            x += int(facing == 0) - int(facing == 2)
            y += int(facing == 1) - int(facing == 3)
            ensure(0 <= y < 6 and 0 <= x < 6, "escaped the board")
        elif step == LEFT:
            facing = (facing - 1) % 4
        elif step == RIGHT:
            facing = (facing + 1) % 4
        else:
            ensure(step == WAIT, "non-navigation command")
    return 6 * y + x


def trial_group(study, words, teach, subjects):
    empty = LessonBook().compile()
    labels, pointers = demonstrate(teach)
    one, _ = demonstrate(teach, one=True)
    shifted, pairs = demonstrate(teach, 1)
    ensure(pairs == pointers, "different examples after display code change")
    grounded = extend(study, labels)
    guides = dict(
        reuse=grounded,
        one=extend(study, one),
        blank=extend(empty, labels),
        fixed=grounded,
        changed=grounded,
        retaught=extend(study, shifted),
    )
    zeros = ("none", "one", "unique", "ties", "separate_times", "boards")
    counts = Counter(dict.fromkeys(zeros, 0))
    keys = (
        "right",
        "wrong",
        "declined",
        "unknown",
        "tie_choice",
        "tie_unknown",
        "tie_ambiguous",
        "tie_other",
        "single_right",
        "empty_choice",
    )
    per = {k: Counter(dict.fromkeys(keys, 0)) for k in MODES}
    totals = hashlib.sha256()
    for session in subjects:
        for offset in range(0, len(session) - 7, 8):
            rows = session[offset : offset + 8]
            standard = board(rows)
            moved = board(rows, 1)
            counts["boards"] += 1
            for x, y, terms, bigger in questions():
                n, answer, separate = truth(rows, x, y, bigger)
                kind = "none" if not n else "one" if n == 1 else "unique" if len(answer) == 1 else "ties"
                counts[kind] += 1
                counts["separate_times"] += int(separate)
                cue = words.query(standard, terms, bigger)
                switched = words.query(moved, terms, bigger)
                guesses = {}
                for mode, method in guides.items():
                    q = switched if mode in ("changed", "retaught") else cue
                    guess = method.predict(q, fixed=mode == "fixed")
                    guesses[mode] = guess
                    totals.update(bench.response(guess))
                    position = walk(guess.actions)
                    correct = len(answer) == 1 and position == guess.cell == answer[0]
                    c = per[mode]
                    if kind == "unique":
                        if position is None:
                            c["declined"] += 1
                            c["unknown"] += int(guess.status == "unknown")
                        else:
                            c["right" if correct else "wrong"] += 1
                    elif kind == "ties":
                        if guess.cell is not None:
                            c["tie_choice"] += 1
                        elif guess.status == "unknown":
                            c["tie_unknown"] += 1
                        elif guess.status == "ambiguous":
                            c["tie_ambiguous"] += 1
                        else:
                            c["tie_other"] += 1
                    elif kind == "one":
                        c["single_right"] += int(correct)
                    elif guess.cell is not None:
                        c["empty_choice"] += 1
                ensure(guesses["reuse"] == guesses["retaught"], "failed to recover response")
    return dict(
        counts=counts,
        methods=per,
        pointers=pointers,
        known=sorted(k for k, v in labels.items() if v.meaning()),
        outputs=totals.hexdigest(),
    )


def run(cache, trace):
    guide, words, model = earlier(cache)
    info, wear, electric = groups(trace)
    teach = tuple(itertools.chain.from_iterable(wear[:3]))
    return dict(
        schema=SCHEMA,
        files=files(),
        sources=info,
        model=model,
        results=dict(
            motion=trial_group(guide, words, teach, wear[3:10]),
            pamap=trial_group(guide, words, teach, wear[10:]),
            electric=trial_group(guide, words, electric[:LIMIT], [electric[LIMIT:]]),
        ),
    )


def audit(doc, training=None, cache=None, trace=None):
    ensure(doc["schema"] == SCHEMA and doc["files"] == files(), "different memory study")
    if training:
        seed = training["series"][BASE]["seeded"][0]
        ensure(
            seed["seed"] == 301
            and doc["model"] == seed["methods"]["contrast"]["checkpoints"]["128"]["model"],
            "learner changed",
        )
    who = doc["sources"]["groups"]
    ensure(len(who) == 19 and sum(x["events"] for x in who) == 4205, "incorrect chronology")
    boards = dict(
        motion=sum(x["usable"] // 8 for x in who[3:10]),
        pamap=sum(x["usable"] // 8 for x in who[10:]),
        electric=LIMIT // 8,
    )
    ensure(doc["results"].keys() == boards.keys(), "missing domains")
    for name, group in doc["results"].items():
        c = group["counts"]
        ensure(
            c["boards"] == boards[name]
            and sum(c[k] for k in ("ties", "unique", "none", "one")) == 38 * c["boards"]
            and 0 <= c["separate_times"] <= c["ties"]
            and set(group["methods"]) == set(MODES)
            and sum(map(len, group["pointers"].values())) <= 14,
            "query count changed",
        )
        for values in group["methods"].values():
            ensure(
                values["right"] + values["wrong"] + values["declined"] == c["unique"]
                and values["unknown"] <= values["declined"]
                and sum(n for k, n in values.items() if k.startswith("tie_")) == c["ties"]
                and values["single_right"] <= c["one"]
                and values["empty_choice"] <= c["none"],
                "incorrect transfer counts",
            )
        ensure(group["methods"]["reuse"] == group["methods"]["retaught"], "display shift not recovered")
    if cache and trace:
        ensure(run(cache, trace) == doc, "memory transfer replay did not agree")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("lesson", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    ensure(not args.out.exists(), "use new destination")
    doc = run(args.cache, args.trace)
    audit(doc, bench.read(args.lesson))
    write(args.out, doc)
    for name, group in doc["results"].items():
        print(name, group["counts"], group["methods"]["reuse"], group["known"])
