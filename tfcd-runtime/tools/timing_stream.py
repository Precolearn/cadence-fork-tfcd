"""Activate time memory for an actual 19-process sensor and policy replay."""

import argparse
import hashlib
import json
import lzma
import sys
from pathlib import Path

import agent_replay as existing
import agent_stream as trial
import listen_source as source
import timing_eval as study

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.trace import ensure

SCHEMA = "tfcd.timing-live.v1"


def begin():
    record = existing.entry()
    owner = existing.Shadow(record)
    lab = Lab(owner, 200)
    lab.apply(dict(action="timing", op="enable", sha256=record.digest))
    return owner.current


def capture(cache, out):
    catalog = source.source(cache)
    out.mkdir(mode=0o700)
    home = out / "private"
    store = ["--store", str(home)]
    state = home / "state"
    for command in ("chronicle_cli", "timing_cli"):
        init = trial.call([sys.executable, "-m", "tfcd." + command, *store, "--on", "--json"])
        ensure(
            Record.decode(state.read_bytes()).digest == json.loads(init)["sha256"], "activation failed"
        )
    before = Record.decode(state.read_bytes())
    ensure(before == begin(), "initial timing state")
    (out / "initial.bin").write_bytes(before.encode())
    log = []
    for stage in ("first", "rest"):
        for key, base, masks, x in trial.clock.subjects(stage, cache, catalog):
            folder = out / key
            folder.mkdir(mode=0o700)
            if operation := trial.SWITCH.get(len(log)):
                before = trial.procedure(home, operation)
                (folder / "changed.bin").write_bytes(before.encode())
            packed = trial.independent(x, base, masks)
            raw = trial.call(
                [
                    sys.executable,
                    str(Path(__file__).with_name("agent_offline.py")),
                    *store,
                    "--packed",
                    "--practice",
                    str(trial.PRACTICE),
                ],
                packed,
            )
            after = Record.decode(state.read_bytes())
            view = trial.call(
                [sys.executable, "-m", "tfcd.timing_cli", *store, "--within", "5", "--json"]
            )
            ensure(state.read_bytes() == after.encode() and raw.endswith(b"\n"), "view changed state")
            (folder / "state.bin").write_bytes(after.encode())
            (folder / "output.xz").write_bytes(lzma.compress(raw, preset=0))
            (folder / "view.json").write_bytes(view)
            log.append(
                dict(
                    key=key,
                    before=before.digest,
                    after=after.digest,
                    raw=trial.sha(raw),
                    packed=trial.sha(packed),
                    view=trial.sha(view),
                    archive=digest(folder / "output.xz"),
                )
            )
            print(key, len(x), after.generation, after.tick, len(after.data), flush=True)
            before = after
    write(
        out / "record.json",
        dict(schema=SCHEMA, files=study.files(), log=log, input=digest(cache / "input.json")),
    )


def compare(a, b):
    # The opt-in transaction increments the journal clock and generation
    # once before all the matching observations. The independent fold
    # verifies the changed hash, even on non-durable receipts.
    for x, y in zip(a, b, strict=True):
        item = dict(x)
        item["tick"] -= 1
        item["revision"] -= 1
        item["sha256"] = y["sha256"]
        ensure(item == y, "visible output changed between streams")


def inspect(cache, root, baseline, offline):
    catalog = source.source(cache)
    actual = existing.read(root / "record.json")
    log = actual["log"]
    ensure(
        actual == dict(schema=SCHEMA, files=study.files(), log=log, input=digest(cache / "input.json"))
        and len(log) == len(source.ORDER),
        "unverified capture",
    )
    parts = []
    record = begin()
    ensure((root / "initial.bin").read_bytes() == record.encode(), "initial timing payload")
    base = 0
    for i, key in enumerate(source.ORDER):
        info = catalog["people"][key]
        masks, x = source.read(cache, key, info, verify=True)
        folder = root / key
        original = baseline / "practice" / key
        if operation := trial.SWITCH.get(i):
            record = existing._change(record, operation)
            ensure((folder / "changed.bin").read_bytes() == record.encode(), "missing change")
        else:
            ensure(not (folder / "changed.bin").exists(), "unexpected change")
        packed = trial.independent(x, base, masks)
        raw = lzma.decompress((folder / "output.xz").read_bytes())
        view = (folder / "view.json").read_bytes()
        after = Record.decode((folder / "state.bin").read_bytes())
        ensure(
            log[i]
            == dict(
                key=key,
                before=record.digest,
                after=after.digest,
                raw=trial.sha(raw),
                packed=trial.sha(packed),
                view=trial.sha(view),
                archive=digest(folder / "output.xz"),
            ),
            "capture mismatch",
        )
        rows = [json.loads(r) for r in raw.splitlines()]
        prior = lzma.decompress((original / "output.xz").read_bytes())
        old = [json.loads(r) for r in prior.splitlines()]
        compare(rows, old)
        sync = [v for v in old if "second" in v]
        replayed, actions = existing.stream(record, info, base, masks, rows, "practice", sync)
        ensure(after == replayed, "independent journal replay")
        record = after
        check = Lab(existing.Shadow(after), 200)
        t = check.mind.timing
        old_image = Record.decode((original / "state.bin").read_bytes())
        other = Mind.recover(existing.Shadow(old_image))
        ensure(
            other.living.pack() == check.mind.living.pack()
            and other.chronicle.pack() == check.mind.chronicle.pack(),
            "changed sensor archive",
        )
        stamp = offline["carry"]["series"][key]["checkpoint"]
        ensure(
            study.fingerprint(t.pack()) == stamp["digest"]
            and t.age == stamp["elapsed"]
            and t.table.metrics.pack() == stamp["score"]
            and t.events == t.table.rounds + int(t.current is not None),
            "offline and live timing differ",
        )
        query = check.apply(dict(action="timing", op="show", horizon=5, sha256=record.digest))
        ensure(json.loads(view) == query and check.owner.current == record, "different read-only reply")
        preview = query["timing"]
        parts.append(
            dict(
                key=key,
                sample=log[i],
                initial=old_image.digest,
                prior=hashlib.sha256(prior).hexdigest(),
                checkpoint=stamp["digest"],
                commits=actions["commits"],
                steps=actions["policy"],
                count=len(rows),
                seconds=len(x),
                asked=preview["forecast"] is not None,
                pending=preview.get("earliest"),
                age=t.age,
                retained=len(t.table.history),
                bytes=len(after.data),
                delta=len(after.data) - len(old_image.data),
                added=t.table.added,
                retired=t.table.retired,
                closed=t.table.rounds,
                events=t.events,
                cuts=t.table.rounds - t.table.metrics.seen,
                score=t.table.metrics.pack(),
            )
        )
        base += len(masks) + 1
    ensure((root / "private/state").read_bytes() == record.encode(), "wrong final state")
    return dict(
        schema=SCHEMA,
        input=actual["input"],
        files=actual["files"],
        parts=parts,
        base=begin().digest,
        end=record.digest,
        offline=study.fingerprint(offline),
    )


def audit(doc, offline, agent, cache=None, root=None, baseline=None):
    entries = doc["parts"]
    ensure(
        doc["schema"] == SCHEMA
        and doc["base"] == begin().digest
        and doc["files"] == study.files()
        and doc["input"] == offline["inputs"] == agent["input"]
        and doc["end"] == entries[-1]["sample"]["after"]
        and doc["offline"] == study.fingerprint(offline)
        and [p["key"] for p in entries] == list(source.ORDER),
        "wrong timing stream",
    )
    for p, record, old in zip(entries, agent["logs"]["practice"], agent["parts"], strict=True):
        row = offline["carry"]["series"][p["key"]]
        point = row["checkpoint"]
        ensure(
            p["initial"] == record["after"]
            and p["prior"] == record["output"]
            and p["sample"]["packed"] == record["input"]
            and p["seconds"] == row["ticks"]
            and p["count"] >= p["seconds"] + p["steps"] + 2
            and p["commits"] == old["practice"]["commits"]
            and p["steps"] == old["practice"]["policy"]
            and p["closed"] == point["learned"]
            and p["events"] == point["events"]
            and p["retained"] == min(271, p["closed"])
            and p["delta"] == p["bytes"] - old["practice"]["size"] > 0
            and p["checkpoint"] == point["digest"]
            and p["score"] == point["score"]
            and 0 <= p["added"] - p["retired"] <= 7
            and p["cuts"] == p["closed"] - p["score"][1],
            "incorrect learning result",
        )
    if root:
        ensure(
            existing.read(root / "report.json") == doc and inspect(cache, root, baseline, offline) == doc,
            "live timing reconstruction",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("offline", type=Path)
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    if not a.audit_only:
        capture(a.cache, a.out)
    record = existing.read(a.offline)
    result = inspect(a.cache, a.out, a.baseline, record)
    audit(result, record, existing.read(a.baseline / "report.json"))
    write(a.out / "report.json", result)
    print(result["end"], result["parts"][-1]["score"])
