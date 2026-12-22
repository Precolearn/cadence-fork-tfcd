"""Replay actual, revision-checked actions. The grader cannot publish a teaching example."""

import argparse
import json
import lzma
import tempfile
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import numpy as np
import syntax_revision

from tfcd.artifacts import digest, write
from tfcd.journal import MAX_PAYLOAD, Record, initialize, journal
from tfcd.lab import Lab
from tfcd.trace import ensure
from tfcd.utter_cli import send
from tfcd.utter_tutor import prompts
from tfcd.utter_view import translated

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(600, 624)
NAMES = ("飛魚", "流星", "小舟", "落雨")
SIGNS = "右上左下"
WORLDS = ("track", "gear", "tanks")
TRIALS = ("飛魚接流星兩次", "小舟兩次之前先落雨三次", "落雨之前先飛魚之前先流星", "流星接小舟接飛魚")
MOVES = {"右": (1, 0), "上": (0, 1), "左": (-1, 0), "下": (0, -1)}
CATEGORIES = {"course": 84, "both": 96, "triple": 48, "mixed": 48, "novel": 4, "long": 4, "overflow": 4}


def sources():
    return syntax_revision.sources() | {
        p: digest(ROOT / p)
        for p in (
            "tools/utter_eval.py",
            "research/UTTER_PROTOCOL.md",
            *(
                "src/tfcd/" + name + ".py"
                for name in (
                    "utterance",
                    "utter_cli",
                    "utter_room",
                    "utter_tutor",
                    "utter_view",
                    "journal",
                    "worlds",
                    "induction",
                )
            ),
        )
    }


def language(signs):
    """Separate answer key. Deliberately return two possible readings for mixed joins."""
    suffix = {1: "", 2: "兩次", 3: "三次"}
    for i, w in enumerate(NAMES):
        for r in suffix:
            yield "course", w + suffix[r], signs[i] * r
        yield "novel", w + "接虹光", ""
        yield "long", w + "三次三次兩次", signs[i] * 18
        yield "overflow", w + "三次三次三次三次", ""
    for x, y in permutations(range(4), 2):
        for reverse, m, r in product((0, 1), (1, 2, 3), (1, 2, 3)):
            if m != 1 and r == 1:
                continue
            q = NAMES[x] + suffix[m] + ("之前先" if reverse else "接") + NAMES[y] + suffix[r]
            a, b = signs[x] * m, signs[y] * r
            yield "course" if m == 1 else "both", q, b + a if reverse else a + b
    for x, y, z in permutations(range(4), 3):
        words = NAMES[x], NAMES[y], NAMES[z]
        seq = signs[x] + signs[y] + signs[z]
        yield "triple", "接".join(words), seq
        yield "triple", "之前先".join(words), seq[::-1]
        yield "mixed", words[0] + "接" + words[1] + "之前先" + words[2], ""
        yield "mixed", words[0] + "之前先" + words[1] + "接" + words[2], ""


def meanings(lab, signs, learned):
    previous = lab.owner.current
    g = lab.mind.writing.taught()
    raw = []
    for kind, x, y in language(signs):
        v = translated(g, x)
        spoken = v["moves"]
        if kind == "overflow":
            good = v["status"] == "limit" and not v["can_plan"]
        elif kind in ("novel", "mixed"):
            good = not spoken and not v["can_plan"]
        else:
            good = spoken == y and v["can_plan"] == (len(y) <= 16)
        raw.append([kind, x, y, spoken, v["status"], v["can_plan"], x in learned, good])
    ensure(lab.owner.current == previous and lab.mind.pack() == previous.data, "reading wrote memory")
    return raw


def path(world, origin, moves):
    points = [list(origin)]
    for sign in moves:
        values = [u + d for u, d in zip(points[-1], MOVES[sign], strict=True)]
        if world == "tanks" and any(v < 0 or v > 4 for v in values):
            return []
        points.append([v % 5 for v in values])
    return points


def check_keys(world, seed, origin, keys, flipped=False):
    # Reconstruct the control assignment independently. This table is unknown to the learner.
    index = ("track", "tanks", "gear").index(world)
    keys_to_effect = np.random.default_rng([seed, index, 110920]).permutation(4)
    locations = [list(origin)]
    for button in keys:
        u, v = locations[-1]
        k = int(keys_to_effect[button - 1])
        d = -1 if flipped ^ (k % 2 == 1) else 1
        if k < 2:
            u += -d if world == "gear" and v >= 2 else d
        else:
            v += d
        if world == "tanks":
            locations.append([min(4, max(0, u)), min(4, max(0, v))])
        else:
            locations.append([u % 5, v % 5])
    return locations


def stable(doc):
    return json.loads(json.dumps(doc, ensure_ascii=False, allow_nan=False))


def stamp(lab):
    r = lab.owner.current
    ensure(r.data == lab.mind.pack() and r.tick == lab.mind.clock, "uncommitted changes")
    return [r.generation, r.tick, r.digest, len(r.data)]


def study(lab, signs, teacher, requests, until, trace):
    known = {q: y for k, q, y in language(signs) if k == "course"}

    def done():
        return len(lab.mind.writing.lessons)

    while done() < until:
        prev = lab.owner.current
        if teacher:
            event = send(lab, "study")
            if event["status"] == "complete":
                break
        else:
            x = requests[done()]
            if not lab.mind.ready("track") or lab.mind.trial_budget < len(known[x]):
                event = send(lab, "explore", world="track")
            else:
                plan = send(lab, "show", text=x, goals=known[x])["preview"]
                event = send(lab, "accept", token=plan["token"])
        if event["status"] == "calibrated":
            trace.append(["explore", stamp(lab)])
            ensure(lab.mind.ready("track") and lab.mind.trial_budget == 16, "no teaching route")
            continue
        rec = stable(event["record"])
        text = rec["sentence"]
        ensure(
            event["status"] in ("study", "confirmed")
            and rec["receipt"] == prev.digest
            and rec["observed"] == known[text]
            and rec["world"] == "track"
            and rec["source"] == ("tutor" if teacher else "personal")
            and rec["path"] == check_keys("track", lab.seed, rec["path"][0], rec["keys"])
            and rec["path"] == path("track", rec["path"][0], known[text]),
            "invalid demonstration",
        )
        trace.append(["question", stamp(lab), rec])


def exam(lab, q, world, oracle, *, flipped=False, turn=False, old=None):
    prev = stamp(lab)
    start = lab.mind.position[world]
    effects = oracle[q]
    permitted = path(world, start, effects)
    before = lab.mind.writing.lessons
    row = dict(
        request=q,
        expected=effects,
        world=world,
        origin=list(start),
        possible=bool(permitted),
        before=prev,
    )
    if old:
        copy = check_keys(world, lab.seed, start, old)
        row.update(old=old, copy=copy, copied=copy == permitted)
    try:
        replay = send(lab, "plan", text=q)
    except ValueError:
        ensure(stamp(lab) == prev, "unexpected write on refusal")
        return dict(**row, status="held", correct=False)
    planned = replay["preview"]
    ensure(not replay["physical_authority"] and prev == stamp(lab), "movement before approval")
    if turn:
        lab.worlds[world].reverse = True
    result = send(lab, "accept", token=planned["token"])
    rec = stable(result["record"])
    physical = check_keys(world, lab.seed, start, rec["keys"], flipped)
    ensure(
        not result["physical_authority"]
        and rec["path"] == physical
        and rec["receipt"] == prev[2]
        and lab.mind.writing.lessons == before
        and rec["goal"] == planned["moves"],
        "trial changed evidence",
    )
    return dict(
        **row,
        status=result["status"],
        record=rec,
        after=stamp(lab),
        correct=rec["observed"] == effects and physical == permitted,
    )


def episode(root, seed, signs, requests):
    source = requests is None
    mem = root / "mind"
    initialize(mem)
    trace = []
    with journal(mem) as f:
        g = Lab(f, seed)
        study(g, signs, source, requests, 10, trace)
        saved = stamp(g)
    with journal(mem) as f:
        g = Lab(f, seed)
        ensure(stamp(g) == saved and not g.mind.trial_budget, "initial recovery")
        study(g, signs, source, requests, 32 if source else len(requests), trace)
        saved = stamp(g)
        questions = [p.text for p in g.mind.writing.lessons]
        ensure(TRIALS[0] not in questions and len(questions) == len(set(questions)) <= 32, "exposure")
    with journal(mem) as f:
        g = Lab(f, seed)
        ensure(stamp(g) == saved and not g.mind.trial_budget, "lost words")
        labels = meanings(g, signs, questions)
        oracle = {q: y for _, q, y in language(signs)}
        tests = {}
        for room in WORLDS:
            send(g, "explore", world=room)
            ensure(g.mind.ready(room) and g.mind.trial_budget == 16, "unable to prepare the world")
            rows = []
            for i, q in enumerate(TRIALS):
                old = tests["track"][i].get("record", {}).get("keys") if room != "track" else None
                rows.append(exam(g, q, room, oracle, old=old))
            tests[room] = rows
        send(g, "explore", world="gear")
        change = exam(g, TRIALS[0], "gear", oracle, turn=True, flipped=True)
        if change["status"] == "miss":
            ensure(not g.mind.ready("gear") and g.mind.trial_budget == 0, "kept stale permission")
        send(g, "explore", world="gear")
        recover = exam(g, TRIALS[0], "gear", oracle, flipped=True)
        saved = stamp(g)
        ensure(labels == meanings(g, signs, questions), "a practice changed a teaching example")
    with journal(mem) as f:
        g = Lab(f, seed)
        ensure(stamp(g) == saved and not g.mind.trial_budget, "lost final outcomes")
        last = f.current.encode()
    return dict(
        seed=seed,
        signs=signs,
        auto=source,
        questions=questions,
        trace=trace,
        answers=labels,
        tests=tests,
        change=change,
        recover=recover,
        final=saved,
    ), last


def result(row):
    answer = Counter()
    flags = Counter()
    moves = {}
    ensure(Counter(v[0] for v in row["answers"]) == CATEGORIES, "missing language problems")
    lessons = row["questions"]
    ensure(set(lessons) <= set(prompts()) and len(lessons) == len(set(lessons)), "invalid lesson set")
    for cat, x, target, guess, status, can, seen, ok in row["answers"]:
        if cat == "course":
            cat = "taught" if seen else "new"
        ensure(seen == (x in lessons) and can == (0 < len(guess) <= 16), "wrong memory status")
        expected = (status == "limit" and not can) if cat == "overflow" else target == guess
        ensure(ok == expected, "incorrect score")
        answer[cat] += int(ok)
        if target and not guess:
            flags["held"] += 1
        if guess and not ok:
            flags["incorrect"] += 1
        if x == TRIALS[0]:
            flags["target"] += int(ok and not seen)
    for world in WORLDS:
        rows = row["tests"][world]
        count = Counter(
            correct=0, possible=0, stepped=0, held=0, violations=0, copies=0, copied=0, refused_possible=0
        )
        for q, item in zip(TRIALS, rows, strict=True):
            valid = item["possible"]
            acted = item["status"] != "held"
            count["stepped"] += acted
            count["held"] += not acted
            count["correct"] += item["correct"]
            count["possible"] += valid
            count["violations"] += acted and not valid
            count["refused_possible"] += not acted and valid
            count["copies"] += "copied" in item
            count["copied"] += item.get("copied", False)
            ensure(
                item["request"] == q and (not item["correct"] or (valid and acted)),
                "invalid practice outcome",
            )
        moves[world] = dict(count)
    ch = row["change"]
    flags.update(
        lessons=len(lessons),
        explorations=sum(item[0] == "explore" for item in row["trace"]),
        first_step=ch["status"] == "miss" and len(ch["record"]["keys"]) == 1,
        detected=ch["status"] == "miss",
        recovered=row["recover"]["correct"],
    )
    return dict(language=dict(answer), flags=dict(flags), places=moves)


def sequence():
    for seed, code in zip(SEEDS, permutations(SIGNS), strict=True):
        yield seed, SIGNS, True
        yield seed, "".join(code), False


def fresh(seed, signs, lessons):
    with tempfile.TemporaryDirectory(prefix="tfcd-utter-") as temp:
        return episode(Path(temp), seed, signs, lessons)


def audit(doc, folder=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.utter.study.v1"
        and doc["files"] == sources()
        and doc["categories"] == CATEGORIES
        and len(set(prompts())) == 83
        and TRIALS[0] not in prompts(),
        "changed scope",
    )
    previous = None
    for (seed, code, auto), s in zip(sequence(), doc["people"], strict=True):
        checks = s["scores"]
        flags = checks["flags"]
        n = flags["lessons"]
        answers = checks["language"]
        ensure(
            [seed, code, auto] == s["session"]
            and len(s["log"]) == len(s["end"]) == 64
            and 0 < s["length"] <= MAX_PAYLOAD
            and 10 <= n <= 32
            and 0 <= answers["taught"] <= n
            and 0 <= answers["new"] <= 84 - n
            and 0 <= flags["first_step"] <= flags["detected"] <= 1
            and flags["recovered"] in (0, 1),
            "bad language session",
        )
        for k, count in CATEGORIES.items():
            if k != "course":
                ensure(0 <= answers[k] <= count, "invalid meaning count")
        for world in WORLDS:
            p = checks["places"][world]
            ensure(
                0 <= p["correct"] <= p["possible"] <= 4
                and p["stepped"] + p["held"] == 4
                and 0 <= p["copied"] <= p["copies"] <= 4
                and p["correct"] <= p["stepped"],
                "invalid transfer",
            )
        if folder:
            name = f"{seed}-{int(auto)}"
            a = folder / (name + ".xz")
            b = folder / (name + ".bin")
            ensure(digest(a) == s["log"] and digest(b) == s["end"], "changed local memory")
            final = Record.decode(b.read_bytes())
            with lzma.open(a) as f:
                row = json.load(f)
            ensure(
                [row["seed"], row["signs"], row["auto"]] == s["session"]
                and checks == result(row)
                and row["final"] == [final.generation, final.tick, final.digest, len(final.data)]
                and len(final.data) == s["length"],
                "different demonstration",
            )
            if replay:
                raw, last = fresh(seed, code, None if auto else previous)
                ensure(stable(raw) == row and last == b.read_bytes(), "replay changed")
            if auto:
                previous = row["questions"]
            else:
                ensure(previous == row["questions"], "different teaching order")


def run(dest):
    dest.mkdir(mode=0o700)
    sessions = []
    previous = None
    for seed, code, auto in sequence():
        name = f"{seed}-{int(auto)}"
        raw, last = fresh(seed, code, None if auto else previous)
        if auto:
            previous = raw["questions"]
        a = dest / (name + ".xz")
        b = dest / (name + ".bin")
        with lzma.open(a, "xb", preset=2) as f:
            f.write(
                json.dumps(
                    raw, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
                ).encode()
            )
        b.write_bytes(last)
        scores = result(raw)
        print(
            name,
            code,
            scores["language"],
            scores["flags"],
            scores["places"]["tanks"]["correct"],
            flush=True,
        )
        sessions.append(
            dict(
                session=[seed, code, auto],
                scores=scores,
                log=digest(a),
                end=digest(b),
                length=raw["final"][-1],
            )
        )
    doc = dict(schema="tfcd.utter.study.v1", files=sources(), categories=CATEGORIES, people=sessions)
    audit(doc, dest)
    write(dest / "report.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
