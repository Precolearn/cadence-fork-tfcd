"""End-to-end private paged chronology. All intervention choices are offline."""

import argparse
import hashlib
import json
import lzma
import sys
from pathlib import Path

import agent_replay as replay
import agent_stream as trial
import chronicle_eval as queries
import listen_source as source
import pages_curve as curve
import timing_eval as prediction
import timing_stream

from tfcd.artifacts import digest, write
from tfcd.experience import tape
from tfcd.journal import Record
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.pages import Pages
from tfcd.recall import observed
from tfcd.trace import ensure

SCHEMA = "tfcd.pages.study.v1"


def files():
    names = (
        "research/PAGES_PROTOCOL.md",
        "research/PACKED_MEMORY_PROTOCOL.md",
        "src/tfcd/page_codes.py",
        "tools/pages_curve.py",
        "tools/pages_eval.py",
        "tools/chronicle_eval.py",
        "src/tfcd/pages.py",
        "src/tfcd/page_room.py",
        "src/tfcd/page_cli.py",
        "src/tfcd/life.py",
        "src/tfcd/lab.py",
        "src/tfcd/experience.py",
        "src/tfcd/data/electric.bin",
    )
    return {**prediction.files(), **{k: digest(source.ROOT / k) for k in names}}


def begin(method):
    origin = Record(0, 0, 0, bytes(32), b"")
    lab = Lab(replay.Shadow(origin), 200)
    for action, op in (("chronicle", method), ("timing", "enable")):
        lab.apply(dict(action=action, op=op, sha256=lab.owner.current.digest))
    return lab.owner.current


def collect(cache, dest, method):
    catalog = source.source(cache)
    dest.mkdir(mode=0o700)
    home = dest / "private"
    state = home / "state"
    for module, flag in (("page_cli", "--" + method), ("timing_cli", "--on")):
        trial.call([sys.executable, "-m", "tfcd." + module, "--store", str(home), flag, "--json"])
    (dest / "initial.bin").write_bytes(state.read_bytes())
    ensure(Record.decode(state.read_bytes()) == begin(method), "incorrect page starting state")
    index = 0
    for stage in ("first", "rest"):
        for key, base, masks, values in trial.clock.subjects(stage, cache, catalog):
            folder = dest / key
            folder.mkdir(mode=0o700)
            if op := trial.SWITCH.get(index):
                fresh = trial.procedure(home, op)
                (folder / "changed.bin").write_bytes(fresh.encode())
            wire = trial.independent(values, base, masks)
            raw = trial.call(
                [
                    sys.executable,
                    str(Path(__file__).with_name("agent_offline.py")),
                    "--store",
                    str(home),
                    "--packed",
                    "--practice",
                    str(trial.PRACTICE),
                ],
                wire,
            )
            (folder / "output.xz").write_bytes(lzma.compress(raw, preset=0))
            (folder / "state.bin").write_bytes(state.read_bytes())
            print(key, len(values), len(raw), len(state.read_bytes()), flush=True)
            index += 1


def sources(doc, parents):
    # The tutor stores a reference to the journal before the demonstration.
    # A run stores a digest of the applicable lessons, including these references.
    lessons = doc.get("writing", [[], []])[0]
    for run in doc.get("crossings", [[]])[0]:
        subset = [p for p in lessons if p[0] < run[0]]
        image = json.dumps(subset, separators=(",", ":"), ensure_ascii=False).encode()
        ensure(run[1] == hashlib.sha256(image).hexdigest(), "unverified lesson prefix")
        run[1] = [p[0] for p in subset]
    for item in lessons:
        ensure(item[7] in parents and parents[item[7]][1] == item[0], "not the tutor's preceding receipt")
        item[7] = parents[item[7]]


def compare_state(a, b, method, parents):
    # The two journals have the same number of writes but persistence-specific
    # hashes and different event layouts. All other semantic state must agree.
    newer = json.loads(a.data)
    earlier = json.loads(b.data)
    ensure(
        newer.pop("schema") == (26 if method == "compact" else 25) and earlier.pop("schema") == 24,
        "wrong format",
    )
    newer.pop("pages")
    earlier.pop("chronicle")
    sources(newer, parents[0])
    sources(earlier, parents[1])
    ensure(
        newer == earlier
        and a.generation == b.generation
        and a.tick == b.tick
        and a.reserved == b.reserved,
        "differences outside storage format",
    )


def compare_output(one, prior, parents):
    for i, (row, earlier) in enumerate(zip(one, prior, strict=True)):
        r = dict(row)
        r["sha256"] = earlier["sha256"]
        ensure(r == earlier, "policy, learning or prediction changed")
        if r.get("event", {}).get("action") == "lesson":
            ensure(i > 0, "teacher without prior observation")
            for stream, mapping in zip((one, prior), parents, strict=True):
                before = stream[i - 1]
                ensure(before["sha256"] not in mapping, "duplicate tutor receipt")
                mapping[before["sha256"]] = (before["revision"], r["tick"])


def sequence(masks):
    last = -2
    for i, raw in enumerate(masks.tolist()):
        if raw == source.UNSEEN:
            continue
        yield int(raw) + 16 * int(last + 1 != i)
        last = i


def prefix(codes, mind, old):
    live = mind.living
    log = mind.chronicle
    recent = list(observed(live.study))
    complete = list(curve.ref_events(codes))
    retained = list(log.events())
    end = len(codes)
    ensure(
        isinstance(log, Pages)
        and end == live.study.cursor == old["seconds"]
        and len(complete) == live.changes == log.total == old["changes"]
        and sum(int(e.first) for e in complete) == old["starts"]
        and retained == complete[log.dropped :]
        and recent == complete[-16:],
        "event trace not preserved",
    )
    width = end // 4
    result = {}
    for name, start, stop in (("whole", 1, end), ("old", 1, width), ("new", end - width + 1, end)):
        one = queries.examine(complete, recent, retained, start, stop)
        ensure(
            one["full"] == old[name]["full"] and one["recent"] == old[name]["recent"],
            "different questions or observations",
        )
        result[name] = one["extended"]
    return dict(dropped=log.dropped, space=len(log.data), earliest=log.start, kept=log.size, **result)


def inspect(cache, dest, prior, original, chronicle, method):
    catalog = source.source(cache)
    record = begin(method)
    ensure((dest / "initial.bin").read_bytes() == record.encode(), "wrong initial storage")
    parents = ({}, {})
    compare_state(record, timing_stream.begin(), method, parents)
    codes = bytearray()
    parts = []
    base = 0
    for i, key in enumerate(source.ORDER):
        folder = dest / key
        template = prior / key
        info = catalog["people"][key]
        masks, x = source.read(cache, key, info, verify=True)
        earlier = original["parts"][i]
        if op := trial.SWITCH.get(i):
            record = replay._change(record, op)
            ensure((folder / "changed.bin").read_bytes() == record.encode(), "incorrect change")
            compare_state(record, Record.decode((template / "changed.bin").read_bytes()), method, parents)
        else:
            ensure(not (folder / "changed.bin").exists(), "extra change")
        packet = trial.independent(x, base, masks)
        answers = lzma.decompress((folder / "output.xz").read_bytes())
        previous = lzma.decompress((template / "output.xz").read_bytes())
        baseline = Record.decode((template / "state.bin").read_bytes())
        ensure(
            earlier["key"] == key
            and earlier["sample"]["packed"] == trial.sha(packet)
            and earlier["sample"]["raw"] == trial.sha(previous)
            and baseline.digest == earlier["sample"]["after"],
            "bad retained comparison",
        )
        lines = [json.loads(x) for x in answers.splitlines()]
        old = [json.loads(x) for x in previous.splitlines()]
        compare_output(lines, old, parents)
        after = Record.decode((folder / "state.bin").read_bytes())
        reconstructed, act = replay.stream(
            record, info, base, masks, lines, "practice", [v for v in old if "second" in v]
        )
        ensure(after == reconstructed, "not the independently reconstructed journal")
        compare_state(after, baseline, method, parents)
        actual = Mind.recover(replay.Shadow(after))
        codes.extend(sequence(masks))
        old_section = chronicle["parts"][i]
        parts.append(
            dict(
                key=key,
                before=record.digest,
                after=after.digest,
                steps=act["policy"],
                commits=act["commits"],
                payload=len(after.data),
                difference=len(after.data) - len(baseline.data),
                receipts=trial.sha(answers),
                seconds=len(codes),
                **prefix(bytes(codes), actual, old_section),
            )
        )
        record = after
        base += len(masks) + 1
    ensure(record.encode() == (dest / "private/state").read_bytes(), "storage changed after replay")
    real = bytes(codes)
    ensure(real[0] >= 16, "requires a source start before repetition")
    tests = [
        ("wearable", curve.ref_events(real)),
        ("four_rounds", curve.ref_events(real * 4)),
        ("electric", curve.ref_events(tape("electric"))),
    ]
    cases = [
        curve.compare_stream(events, k, packed=method == "compact")
        for k, events in [*tests, *curve.synthesized()]
    ]
    return dict(
        schema=SCHEMA,
        method=method,
        files=files(),
        input=digest(cache / "input.json"),
        prior=prediction.fingerprint(original),
        questions=prediction.fingerprint(chronicle),
        queries=len(parts) * 3 * len(queries.QUESTIONS),
        parts=parts,
        streams=cases,
        end=record.digest,
    )


def audit(doc, base, legacy, cache=None, dest=None, prior=None, *, replay_full=False):
    ensure(
        doc["schema"] == SCHEMA
        and doc["method"] in ("deflate", "compact")
        and doc["files"] == files()
        and doc["input"] == base["input"]
        and doc["prior"] == prediction.fingerprint(base)
        and doc["questions"] == prediction.fingerprint(legacy)
        and doc["queries"] == legacy["queries"] == 18582
        and doc["end"] == doc["parts"][-1]["after"]
        and [r["key"] for r in doc["parts"]] == list(source.ORDER),
        "different questions, code or input",
    )
    for r, p, q in zip(doc["parts"], base["parts"], legacy["parts"], strict=True):
        ensure(
            p["key"] == r["key"] == q["key"]
            and p["steps"] == r["steps"]
            and p["commits"] == r["commits"]
            and r["seconds"] == q["seconds"]
            and r["payload"] - p["bytes"] == r["difference"]
            and 0 < r["space"] <= 4096
            and 0 < r["kept"] <= 8192
            and r["kept"] + r["dropped"] == q["changes"]
            and r["dropped"] % 256 == 0,
            "incorrect record size or study path",
        )
        for key in ("whole", "old", "new"):
            score = r[key]
            truth = q[key]["full"]
            ensure(
                0 <= score["equal"] <= score["present"] <= truth["present"]
                and score["examples"] <= truth["examples"]
                and 0 <= score["retained"] <= r["kept"],
                "unsupported reconstruction",
            )
            if not r["dropped"]:
                ensure(score["digest"] == truth["digest"], "missing event despite full retention")
        if dest:
            folder = dest / r["key"]
            saved = Record.decode((folder / "state.bin").read_bytes())
            ensure(
                saved.digest == r["after"]
                and trial.sha(lzma.decompress((folder / "output.xz").read_bytes())) == r["receipts"],
                "changed binary sample",
            )
    curves = doc["streams"]
    ensure(
        [s["name"] for s in curves] == ["wearable", "four_rounds", "electric", "short", "wide", "mixed"]
        and curves[0]["events"] == 4205
        and curves[1]["events"] == 4 * curves[0]["events"]
        and curves[0]["kept"] == [3334, doc["parts"][-1]["kept"]],
        "inconsistent streams",
    )
    for row in curves:
        ensure(
            row["events"] == row["better"] + row["tie"] + row["worse"]
            and max(row["bytes"]) <= 4096
            and row["kept"][1] <= 8192
            and row["kept"][0] <= 4096
            and row["worst"] <= row["kept"][1] - row["kept"][0] <= row["best"]
            and row["events"] - row["kept"][1] >= 256 * row["evictions"]
            and sum(row["compression"][:3]) == row["events"] // 256
            and (doc["method"] == "compact" or row["compression"][1] == 0),
            "impossible retention statistics",
        )
    if dest:
        ensure(doc == replay.read(dest / "report.json"), "changed report")
    if replay_full:
        ensure(
            doc == inspect(cache, dest, prior, base, legacy, doc["method"]),
            "different independent replay",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("timing", type=Path)
    p.add_argument("chronicle", type=Path)
    p.add_argument("--method", choices=("compact", "deflate"), required=True)
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if not a.inspect:
        collect(a.cache, a.out, a.method)
    base = replay.read(a.timing / "report.json")
    legacy = replay.read(a.chronicle)
    result = inspect(a.cache, a.out, a.timing, base, legacy, a.method)
    audit(result, base, legacy)
    write(a.out / "report.json", result)
    print(result["end"], result["queries"], result["parts"][-1]["kept"])
