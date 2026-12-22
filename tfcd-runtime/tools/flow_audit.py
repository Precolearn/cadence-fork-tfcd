"""Score the delayed teacher from the previously archived seconds. No future label enters a query."""

import argparse
import json
import lzma
from collections import Counter
from itertools import pairwise
from pathlib import Path

import flow_trial as trial
import motion_audit
import numpy as np
import pace_clock
import scout_eval
import support_eval

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.motion_data import foundation
from tfcd.rhythm import Trail
from tfcd.senses import Senses
from tfcd.trace import ensure

FRAME = trial.FRAME
NS = trial.NS
NAMES = trial.NAMES
MODES = {"delayed": (True, 3), "fixed": (False, 3), "instant": (True, 0), "immediate_fixed": (False, 0)}


def same(x, y, label):
    ensure(scout_eval.dump(x) == scout_eval.dump(y), label)


def point(v):
    a = []
    for j, x in enumerate(v):
        u = x + 16
        if j % 10 < 7:
            p = 1 << (int(u).bit_length() - 1)
            a.append(8 * (p.bit_length() - 1) + (u - p) * 8 // p)
        else:
            a.append(x // 32)
    return np.array(a, dtype=np.int64)


def distance(a, b):
    return int(np.abs(a - b).sum())


def nearest(bank, current):
    def ref(slot):
        return dict(lesson=bank[slot][0], second=bank[slot][1], word=bank[slot][2], distance=int(d[slot]))

    if not bank:
        return dict(guess=None, accepted=None, nearest=None, alternative=None)
    d = np.abs(np.array([v[4] for v in bank]) - current).sum(axis=1)
    order = d.argsort(kind="stable").tolist()
    best = ref(order[0])
    second = next((ref(i) for i in order if bank[i][2] != best["word"]), None)
    v = best["distance"]
    w = best["word"] if second is None or v < second["distance"] else None
    accepted = w if second and v < 100 and v * 5 < second["distance"] * 4 else None
    return dict(guess=w, accepted=accepted, nearest=best, alternative=second)


def teach(bank, example):
    sizes = Counter(r[2] for r in bank)
    k = example[2]
    bank.append(example)
    if sizes[k] >= 16 or len(bank) > 96:
        candidates = {k} if sizes[k] >= 16 else {v for v, n in sizes.items() if n == max(sizes.values())}
        _, slot, _ = min(
            (distance(a[4], b[4]), i, j)
            for i, a in enumerate(bank)
            if a[2] in candidates
            for j, b in enumerate(bank)
            if i < j and a[2] == b[2]
        )
        bank.pop(slot)


def request(active, paid, spent, asked, vector, u, prev, vote):
    due = paid // 60 - spent
    if not due:
        return None
    wait = paid - 60 * (spent + 1)
    near = [distance(u, c) for c in asked[-12:]]
    if vote["nearest"]:
        near.append(vote["nearest"]["distance"])
    gap = min(near, default=100)
    power = 128 + sum(vector[::10])
    x = power.bit_length() - 1
    strength = (x - 7) * 8 + (power * 8) // (2**x)
    drift = distance(u, prev)
    score = (gap + 10) * strength * 1800
    price = 360 * (40 + drift) * max(0, 180 - wait)
    if active and score < price:
        return None
    return dict(
        due=due,
        wait=wait,
        distance=gap,
        activity=strength,
        change=drift,
        score=score,
        price=price,
        ask=True,
    )


def count(r, y, vote, known):
    r["seconds"] += 1
    if y > 0:
        w = NAMES[y]
        r["labelled"] += 1
        r["seen"] += int(w in known)
        r["nearest_correct"] += int(vote["guess"] == w)
        r["nearest_none"] += int(vote["guess"] is None)
        r["correct"] += int(vote["accepted"] == w)
        r["wrong"] += int(vote["accepted"] is not None and vote["accepted"] != w)
        r["abstain"] += int(vote["accepted"] is None)
        r["unknown_called"] += int(w not in known and vote["accepted"] is not None)
    else:
        field = "unmarked" if not y else "mixed"
        r[field] += 1
        r[field + "_called"] += int(vote["accepted"] is not None)


KEYS = (
    "seconds",
    "labelled",
    "seen",
    "nearest_correct",
    "nearest_none",
    "correct",
    "wrong",
    "abstain",
    "unknown_called",
    "unmarked",
    "unmarked_called",
    "mixed",
    "mixed_called",
    "asked",
    "received",
    "five_consistent",
    "short_delay",
    "waiting",
    "saved",
    "changes",
    "predicted",
    "right",
    "baseline_right",
    "starts",
    "new_names",
)


def sequence(z):
    matrix = np.asarray(z, dtype=np.int64)
    scan = np.concatenate((np.zeros((1, 30), dtype=np.int64), matrix.cumsum(axis=0)))
    for j in range(len(z)):
        lo = max(0, j - 4)
        v = ((scan[j + 1] - scan[lo]) // (j + 1 - lo)).tolist()
        yield v, point(v)


def forecast(t, mask, i, prior, row, tally):
    before = t.total
    t = t.step(mask)
    change = t.total != before
    ensure(
        row["observed"] == mask
        and row["state"] == t.now
        and row["event"] == ("state" if change else "observation"),
        "activity or stable state mismatch",
    )
    ensure(
        ("next_change" in row) == change and ("outcome" in row) == (change and prior is not None),
        "future missing or present early",
    )
    if not change:
        return t, prior
    if prior is not None:
        old, last = prior
        tally["changes"] += 1
        tally["predicted"] += int(old.guess is not None)
        tally["right"] += int(old.guess == mask)
        tally["baseline_right"] += int(old.committee == mask)
        same(
            row["outcome"],
            dict(actual=mask, predicted=old.guess, wait=i - last),
            "wrong forecast resolution",
        )
    else:
        tally["starts"] += 1
    f = t.forecast()
    same(
        row["next_change"],
        dict(
            guess=f.guess,
            supported=f.supported,
            suffix=f.path,
            prior_changes=sum(f.votes),
            matches=len(f.matched),
            most_recent=f.matched[-1] if f.matched else None,
            historical_median_seconds=f.seconds,
            net_gain=f.credit,
            baseline=f.committee,
            active=f.branches,
        ),
        "changed prediction of a future transition",
    )
    return t, (f, i)


def compare(archive, inputs, mode, pilot):
    active, delay = MODES[mode]
    live = mode == "delayed"
    elapsed = paid = spent = last = tick = 0
    history = []
    bank = []
    known = set()
    total = Counter()
    parts = []
    points = []
    t = Trail()
    old_digest = None
    for session, (person, z, y) in enumerate(inputs, 1):
        tally = Counter(dict.fromkeys(KEYS, 0))
        prior = None
        if live:
            t = t.interrupt()
            record, body = archive[person]
            if old_digest is not None:
                ensure(body["opened"][1]["sha256"] == old_digest, "memory not carried")
            first = body["boundary"][-1] if session > 1 else body["opened"][1]
            ensure(
                first["session"] == session
                and first["through_ns"] == -1
                and first["seconds"] == elapsed
                and first["lessons"] == len(bank)
                and first["spent"] == spent
                and first["eligible_seconds"] == paid
                and first["scale"] == "public"
                and first["pending"] is None,
                "bad starting point",
            )
            old_digest = first["sha256"]
            answers = iter(body["replies"])
        pending = None
        phase = 0
        tick += 1
        queue = []
        for k, ((vector, u), truth) in enumerate(zip(sequence(z), y, strict=True), 1):
            elapsed += 1
            end = (25 * k - 1) * FRAME
            vote = nearest(bank, u)
            count(tally, truth, vote, known)
            if live:
                row = body["visits"][k - 1][1]
                mask = sum(1 << j for j, a in enumerate(z[k - 1][::10]) if a >= 256)
                t, prior = forecast(t, mask, k, prior, row, tally)
                ensure(
                    row["physical_authority"] is False
                    and row["at_ns"] == end
                    and row["second"] == elapsed
                    and row["seconds_in_view"] == min(k, 5)
                    and row["session"] == session,
                    "out of order",
                )
                same(vote, {key: row[key] for key in vote}, "prior nearest lesson")
            choice = None
            if pending:
                tally["waiting"] += 1
            else:
                phase += 1
                if phase == 5:
                    paid += 5
                    choice = request(active, paid, spent, history, vector, u, queue[-2], vote)
                    phase = 0
            queue = [*queue[-1:], u]
            if choice or elapsed - last >= 60:
                tick += 1
                tally["saved"] += 1
                last = elapsed
            if live:
                ensure(
                    row["saved_through_second"] == last and ("question" in row) == bool(choice),
                    "wrong question or disk cutoff",
                )
                ensure((old_digest != row["sha256"]) == (last == elapsed), "unexpected save")
                old_digest = row["sha256"]
            if choice:
                when = min(k + delay, len(y))
                page = dict(
                    question=tick,
                    session=session,
                    second=elapsed,
                    from_ns=(k - 5) * NS,
                    through_ns=end,
                    prior=vote,
                    choice=choice,
                    closed=0,
                    word=None,
                )
                if live:
                    q = row["question"].copy()
                    ensure(len(bytes.fromhex(q.pop("id"))) == 16, "invalid key")
                    same(page, q, "wrong question evidence")
                tally["asked"] += 1
                history.append(u)
                spent += 1
                pending = (when, k, page, vector, u)
            if pending and pending[0] == k:
                _, asked, page, values, pos = pending
                label = y[asked - 1]
                word = NAMES[label] if label > 0 else None
                tally["short_delay"] += int(k - asked < delay)
                tick += 1
                last = elapsed
                tally["saved"] += 1
                if word is not None:
                    tally["received"] += 1
                    tally["five_consistent"] += int(all(v == label for v in y[asked - 5 : asked]))
                    tally["new_names"] += int(word not in known)
                    known.add(word)
                    teach(bank, (tick, page["second"], word, values, pos))
                if live:
                    reply = next(answers)
                    ensure(reply[:3] == [asked, k, label], "wrong teacher")
                    a = reply[-1]
                    ensure(
                        a["event"] == ("learned" if word else "skipped")
                        and a["lessons"] == len(bank)
                        and a["seconds"] == elapsed
                        and a["spent"] == spent
                        and a["eligible_seconds"] == paid
                        and a["credit"] == paid // 60 - spent
                        and a["pending"] is None
                        and a["physical_authority"] is False
                        and a["sha256"] != old_digest,
                        "incomplete lesson",
                    )
                    same(
                        a["episode"], dict(page, closed=tick, word=word), "lesson does not match question"
                    )
                    same(a["replay"], nearest(bank, pos), "lesson replay differs")
                    old_digest = a["sha256"]
                points.append([person, asked, k, label])
                pending = None
        ensure(pending is None, "carried unanswered request")
        if last != elapsed:
            tick += 1
            last = elapsed
            tally["saved"] += 1
        if live:
            ensure(next(answers, None) is None, "unexpected teaching")
            final = body["saved"][1]
            old_digest = record.digest
            ensure(
                record.tick == record.generation == tick
                and not record.reserved
                and final["sha256"] == old_digest
                and final["dropped_partial_frames"] == 0
                and final["seconds"] == elapsed,
                "wrong final receipt",
            )
            memory = Senses.read(json.loads(record.data)["senses"], tick)
            same([v[:4] for v in bank], memory.examples, "different final example set")
            ensure(
                memory.observed == paid
                and memory.spent == spent
                and memory.trail == t
                and memory.through == end
                and memory.session == session
                and not memory.pending,
                "lost learning",
            )
        total.update(tally)
        parts.append(
            dict(
                person=person,
                score=dict(tally),
                known=sorted(known),
                retained=len(bank),
                paid=paid,
                spent=spent,
            )
        )
    return dict(parts=parts, total=dict(total), lessons=scout_eval.code(points))


def baseline(folder, pilot):
    data, _, report = support_eval.read_origin(folder, False)
    tool = foundation()
    records = []
    for meta, x, y in data:
        if meta["person"] not in trial.settings(pilot)["people"]:
            continue
        x, y = trial.short(x, y, pilot)
        records.append((meta["person"], [tool.values(v) for v in x], y))
    return data, records, report


def load_archive(path, items):
    return {
        j: (
            Record.decode((path / str(j) / "record.bin").read_bytes()),
            json.loads(lzma.decompress((path / str(j) / "trace.xz").read_bytes())),
        )
        for j, _, _ in items
    }


def times(body):
    raw = body["sent"]
    count = len(raw)
    ensure(count == 25 * len(body["visits"]), "wrong number of messages")
    stamp = body["begin"]
    t = body["start"]
    ready, header = body["opened"]
    ensure(
        t <= ready <= stamp
        and header["event"] == "ready"
        and header["pending"] is None
        and header["physical_authority"] is False,
        "invalid process start",
    )
    if body["boundary"]:
        x, y, z, m = body["boundary"]
        ensure(
            ready <= x <= y <= z <= stamp and m["event"] == "segment" and not m["physical_authority"],
            "bad switch",
        )
    posts = []
    returns = []
    replies = []
    done = []
    learning = []
    all_times = {}
    previous = stamp
    by_second = {a[1]: a for a in body["replies"]}
    ensure(len(by_second) == len(body["replies"]), "multiple replies in a second")
    lessons = 0
    for j, (p, q) in enumerate(raw):
        due = stamp + j * FRAME
        ensure(max(due, previous) <= p <= q, "sender time went backwards or arrived early")
        posts.append(p - due)
        returns.append(q - due)
        previous = q
        if j % 25 != 24:
            continue
        second = j // 25 + 1
        at, row = body["visits"][second - 1]
        ensure(q <= at, "reply before request")
        replies.append(at - due)
        previous = at
        if second in by_second:
            _, _, _, x, y, z, _ = by_second[second]
            ensure(at <= x <= y <= z, "teacher time invalid")
            learning.append(z - x)
            lessons += 1
            previous = z
        done.append(previous - due)
        all_times[second] = (previous - stamp, lessons, row["second"])
    saved, state = body["saved"]
    end = body["end"]
    ensure(
        previous <= body["finish"] <= saved <= end
        and state["event"] == "saved"
        and state["physical_authority"] is False,
        "shutdown time invalid",
    )
    return (
        dict(post=posts, written=returns, result=replies, complete=done, teaching=learning),
        all_times,
        dict(first_ns=ready - t, save_ns=saved - body["finish"], exit_ns=end - saved, whole_ns=end - t),
    )


def interval(person, clocks):
    diffs = []
    residual = []
    news = []
    duration = 0
    elapsed = 0
    for a, b in pairwise(clocks):
        seconds = b[0] - a[0]
        expected = seconds * NS
        span = b[1] - a[1]
        lag = b[2] - a[2]
        delta = span - expected
        diffs.append(delta)
        residual.append(span - lag)
        if abs(delta) > max(100_000_000, expected // 500):
            news.append([a[0], b[0], delta])
        duration += expected
        elapsed += span
    return dict(
        person=person,
        pairs=len(diffs),
        target_ns=duration,
        windows_ns=elapsed,
        worst_ns=max(abs(v) for v in diffs),
        difference_ns=elapsed - duration,
        host_minus_guest_ns=sum(residual),
        over=news,
    )


def stats(values):
    return {k: motion_audit.stats(v) if v else None for k, v in values.items()}


def observe(folder, prior, pilot):
    conf = trial.settings(pilot)
    read = scout_eval.read
    main = read(folder / "record.json")
    ensure(
        not main["preflight"]
        and main["config"] == conf
        and main["dataset"] == trial.signals.SHA
        and main["sources"] == trial.files(),
        "unknown acquisition",
    )
    names = sorted((folder / "source").glob("*.py"))
    ensure(main["code"] == {f.name: digest(f) for f in names}, "archived source changed")
    for name in ("observe", "senses", "life", "journal", "ingest", "attention", "rhythm", "movement"):
        ensure(name + ".py" in main["code"], "incomplete source")
    series, inputs, report = baseline(prior, pilot)
    raw = load_archive(folder, inputs)
    overall = {}
    parts = []
    clocks = []
    path = folder / "clock-windows.log"
    rows, host = pace_clock.stamps(path)
    ensure(
        (folder / "flow.log").read_text().splitlines() == [v for _, v in rows],
        "host and guest did not see the same report",
    )
    messages = iter(rows)
    labels = 0
    frames = 0
    prev = None
    for entry, person, (meta, _, _), (key, _, y) in zip(
        main["parts"], conf["people"], series[: len(inputs)], inputs, strict=True
    ):
        folder_i = folder / str(person)
        record, body = raw[person]
        ensure(prev is None or prev <= body["start"], "overlapping learner processes")
        prev = body["end"]
        ensure(
            entry["live"]
            and key == person == meta["person"]
            and entry["meta"] == meta
            and entry == read(folder_i / "run.json")
            and len(bytes.fromhex(entry["source"])) == 32,
            "wrong person or archive",
        )
        ensure(
            entry["rows"] == len(y) * 25
            and entry["seconds"] == len(y)
            and entry["lessons"] == len(body["replies"])
            and entry["digest"] == record.digest,
            "input length or final digest differs",
        )
        ensure(
            entry["files"] == {v: digest(folder_i / v) for v in ("trace.xz", "record.bin")},
            "changed record",
        )
        ensure((body["boundary"] is None) == (person == 4), "wrong boundary count")
        d, when, starts = times(body)
        for k, v in d.items():
            overall.setdefault(k, []).extend(v)
        beats = []
        for start in range(0, len(y), conf["beat"]):
            stop = min(start + conf["beat"], len(y))
            clock, info = next(messages)
            tick, answered, second = when[stop]
            ensure(
                info == f"beat {person} {stop} {len(y)} {tick} {answered} {second}",
                "timing progress mismatch",
            )
            beats.append((stop, clock, tick))
        clocks.append(interval(person, beats))
        labels += entry["lessons"]
        frames += entry["rows"]
        parts.append(
            dict(
                person=person,
                n=entry["rows"],
                measure=stats(d),
                disk_bytes=len(record.encode()),
                input=entry["source"],
                **starts,
            )
        )
    _, done = next(messages)
    ensure(done == f"complete {frames} {labels}" and next(messages, None) is None, "incomplete progress")
    ensure((folder / "local" / "state").read_bytes() == record.encode(), "unexpected final state")
    shares = sum(v["target_ns"] for v in clocks)
    measured = sum(v["windows_ns"] for v in clocks)
    trials = {k: compare(raw, inputs, k, pilot) for k in MODES}
    return dict(
        schema="tfcd.flow.v1",
        config=conf,
        source=trial.files(),
        program=digest(Path(__file__)),
        origin=report["inputs"],
        snapshot=scout_eval.code(main["code"]),
        record=digest(folder / "record.json"),
        log=digest(path),
        clock=dict(
            summary=host,
            windows_ns=measured,
            target_ns=shares,
            over=sum(len(v["over"]) for v in clocks),
            parts=clocks,
        ),
        parts=parts,
        timing=stats(overall),
        strategies=trials,
    )


def audit(doc, report, pilot, folder=None, prior=None):
    conf = trial.settings(pilot)
    ensure(
        doc["schema"] == "tfcd.flow.v1"
        and doc["config"] == conf
        and doc["source"] == trial.files()
        and doc["program"] == digest(Path(__file__))
        and doc["origin"] == report["inputs"],
        "changed acquisition",
    )
    n = 180 if pilot else 16033
    ensure(set(doc["strategies"]) == set(MODES), "missing comparison")
    for key, data in doc["strategies"].items():
        z = data["total"]
        ensure(
            [v["person"] for v in data["parts"]] == conf["people"]
            and all(z[k] == sum(v["score"][k] for v in data["parts"]) for k in KEYS),
            "part mismatch",
        )
        ensure(
            z["seconds"] == n == z["labelled"] + z["mixed"] + z["unmarked"]
            and z["labelled"] == z["correct"] + z["wrong"] + z["abstain"]
            and z["correct"] <= z["nearest_correct"] <= z["seen"] <= z["labelled"]
            and z["unknown_called"] <= z["wrong"]
            and z["five_consistent"] <= z["received"] <= z["asked"] <= n // 60
            and z["waiting"] <= z["asked"] * MODES[key][1],
            "bad accounting",
        )
        end = data["parts"][-1]
        ensure(
            end["spent"] == z["asked"]
            and end["paid"] // 60 >= end["spent"]
            and end["retained"] <= 96
            and len(end["known"]) == z["new_names"] <= 12,
            "word or request cap",
        )
    actual = doc["strategies"]["delayed"]["total"]
    ensure(
        (actual["changes"], actual["right"], actual["baseline_right"])
        == ((7, 2, 2) if pilot else (1191, 592, 593)),
        "different underlying activity prediction",
    )
    for k in ("post", "written", "result", "complete", "teaching"):
        sample = doc["timing"][k]
        amount = n * 25 if k in ("post", "written") else actual["asked"] if k == "teaching" else n
        parts = [v["measure"][k] for v in doc["parts"] if v["measure"][k] is not None]
        ensure(
            sample["n"] == amount
            and sample["high"] == max(x["high"] for x in parts)
            and 0 <= sample["p50"] <= sample["p99"] <= sample["p999"] <= sample["high"]
            and all(sample[v] == sum(x[v] for x in parts) for v in ("n", "over", "total")),
            "timing mismatch",
        )
    if folder is not None:
        same(doc, observe(folder, prior, pilot), "changed raw response log")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = observe(args.folder, args.prior, args.pilot)
    audit(result, scout_eval.read(args.prior / "report.json"), args.pilot)
    write(args.output, result)
    print(result["timing"], result["clock"]["over"])
    for mode, d in result["strategies"].items():
        print(mode, d["total"])
