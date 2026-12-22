"""Rebuild the durable chain from checked source bits. Replay world effects using a separate truth table."""

from __future__ import annotations

import argparse
import json
import lzma
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import agent_restart
import agent_stream as trial
import crossing_reference as external
import listen_source as data
from agent_offline import draws
from agent_stream import MODES, sha
from chronicle_eval import canonical

from tfcd.artifacts import digest, write
from tfcd.chronicle import Chronicle
from tfcd.circuit_lesson import SIM
from tfcd.cross_room import STOP, Context, recorded, step
from tfcd.journal import Record
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.life_room import receipt
from tfcd.living import Life
from tfcd.trace import ensure

SCHEMA = "tfcd.agent-study.v1"
SHARED = (
    "at_ns",
    "second",
    "mask",
    "segment",
    "discarded",
    "stable",
    "changes",
    "confirmed",
    "predict",
    "order",
)


class Shadow:
    """An ordinary memory image with an independently constructed commit record, no files."""

    def __init__(self, start):
        self.current = start

    def publish(self, tick, data, *, reserve=0):
        p = self.current
        ensure(tick > p.tick and reserve >= 0, "bad update")
        self.current = Record(p.generation + 1, p.reserved + reserve, tick, bytes.fromhex(p.digest), data)
        return self.current

    def reserve(self, frames):
        p = self.current
        limit = p.reserved + frames
        ensure(limit > p.reserved, "invalid reservation")
        self.current = Record(p.generation + 1, limit, p.tick, bytes.fromhex(p.digest), p.data)
        return p.reserved, limit


def additions(mode):
    return 0 if mode == "reduced" else 48


def entry():
    empty = Record(0, 0, 0, bytes(32), b"")
    data = Mind(clock=1, living=Life.create(live=True), chronicle=Chronicle()).pack()
    return Record(1, 0, 1, bytes.fromhex(empty.digest), data)


def _change(p, op):
    lab = Lab(Shadow(p), 200)
    lab.apply(dict(action="home", op=op, sha256=p.digest))
    return lab.owner.current


def as_json(obj):
    return json.loads(canonical(obj))


def costs(mind):
    out = Counter()
    if mind.fieldbook:
        field = mind.fieldbook
        arm = field.bench
        schedule = field.view(SIM).joint.schedule
        out.update(
            read=sum(schedule.seen(j) for j in range(3)),
            probes=arm.trials,
            diagnostic_read=3 * (arm.trials + arm.presses),
            diagnostic_press=arm.presses,
            revoked=arm.revised,
        )
    out.update(demos=len(mind.writing.lessons), instruments=mind.living.spent)
    return out


@draws()
def stream(start, meta, base, masks, lines, mode, sync):
    lab = Lab(Shadow(start), 200)
    previous = costs(lab.mind)
    q = iter(lines)
    dirty = saved = changes = steps = received = max_pending = 0
    limit = additions(mode)
    stats = Counter()
    plans = []
    actions = Counter()

    def match(**expected):
        current = lab.owner.current
        live = lab.mind.living
        obs = next(q)
        ensure(
            canonical(obs)
            == canonical(
                dict(
                    **expected,
                    through=live.through,
                    saved=live.study.cursor,
                    tick=current.tick,
                    revision=current.generation,
                    sha256=current.digest,
                    physical_authority=False,
                )
            ),
            "different receipt at " + str(received) + "/" + expected["kind"],
        )

    def rehearse():
        nonlocal steps, limit
        if not limit:
            return
        c = Context(lab.mind)
        if not c.reader.known:
            return
        choice = c.choose()
        if choice.action in STOP:
            return
        snap = step(lab, c, choice)
        snap.pop("report", None)
        steps += 1
        limit = 0 if snap["stop"] else limit - 1
        match(kind="policy", step=steps, event=snap)
        actions[choice.action] += 1
        if snap["action"] == "run":
            e = lab.mind.crossings.episodes[-1]
            truth = lab.mind.fieldbook.bench.mechanism
            expected = external.answer(
                tuple(e.evidence.arm.options()), e.phrase.words, ("???", "???", None, e.edge.limit)
            )
            ensure(
                expected[0] == "ready" and expected[4] == e.path.keys and expected[5] == e.path.states,
                "instruction was not licensed",
            )
            actual = external.replay(truth, expected)
            ensure(
                actual == [e.actual.status, list(e.actual.states)] and e.automatic and snap["stop"],
                "wrong feedback",
            )
            plans.append(dict(**recorded(e), source_second=lab.mind.living.study.cursor, truth=truth))

    state = deepcopy(lab.mind.living)

    def publish(reason):
        nonlocal dirty, saved, state
        old = lab.mind
        later = replace(old, living=state, clock=old.clock + state.clock - old.living.clock)
        lab.owner.publish(later.clock, later.pack())
        lab.mind = later
        saved += 1
        dirty = 0
        stats[reason] += 1

    match(kind="start", interval=12, practice=limit)
    prior = -2
    stable = last = None
    for pos, mask in enumerate(masks.tolist()):
        if mask == 255:
            continue
        first = pos != prior + 1
        prior = pos
        stamp = (pos + base) * 10**9 + 960_000_000
        if first:
            last = stable = None
        ok = last == mask and stable != mask
        if ok:
            changes += 1
            stable = mask
        last = mask
        received += 1
        dirty += 1
        if state is lab.mind.living:
            state = deepcopy(state)
        trip = state.listen(mask + 16 * first, stamp)
        study = state.study
        expected = sync[received - 1]
        prediction = study.prediction()
        common = dict(
            at_ns=stamp,
            second=study.cursor,
            mask=mask,
            segment=first,
            discarded=0,
            stable=stable,
            changes=state.changes,
            confirmed=study.history[-1]._asdict() if ok else None,
            predict=prediction.likely if prediction else None,
            order=study.ideas.predict() if prediction else None,
        )
        ensure(
            canonical(common) == canonical({k: expected[k] for k in SHARED}),
            "changed sensing or forecast",
        )
        reason = "confirmed" if ok else "segment" if first else "interval" if dirty == 12 else ""
        if reason:
            publish(reason)
        max_pending = max(max_pending, dirty)
        match(
            kind="durable" if reason else "seen",
            reason=reason,
            frame=received * 25,
            **common,
            trial=receipt(state, trip) if trip else None,
            uncommitted=dirty,
        )
        if reason:
            rehearse()
            state = lab.mind.living
    if dirty:
        publish("eof")
        match(kind="durable", reason="eof", uncommitted=0)
    while limit:
        prior_steps = steps
        rehearse()
        if prior_steps == steps:
            break
    match(
        kind="end",
        frames=25 * received,
        markers=0,
        seconds=received,
        commits=saved,
        steps=steps,
        incomplete=0,
        discarded=0,
        trailing_cut=False,
        additions=meta["work"]["used"],
        early=meta["work"]["earlier"],
    )
    ensure(next(q, None) is None and received == len(sync) == meta["valid"], "incomplete stream")
    final = lab.owner.current
    newer = Mind.recover(Shadow(final))
    add = costs(newer)
    add.subtract(previous)
    ensure(newer.pack() == final.data and all(v >= 0 for v in add.values()), "bad checkpoint")
    return final, dict(
        commits=saved,
        confirmations=changes,
        policy=steps,
        max_pending=max_pending,
        reasons=dict(stats),
        actions=dict(actions),
        plans=as_json(plans),
        costs=dict(add),
        size=len(final.data),
        tick=final.tick,
    )


def read(path):
    return json.loads(path.read_bytes())


def analyse(cache, root, baseline):
    catalog = data.source(cache)
    item = digest(cache / "input.json")
    ancestry = trial.sources()
    record = entry()
    latest = {k: record for k in MODES}
    logs = {}
    for mode in MODES:
        d = root / mode
        ensure((d / "initial.bin").read_bytes() == record.encode(), "different start")
        obj = read(d / "record.json")
        logs[mode] = obj["parts"]
        ensure(
            obj
            == dict(
                version="tfcd.agent-capture.v1", mode=mode, files=ancestry, input=item, parts=logs[mode]
            )
            and len(logs[mode]) == len(data.ORDER),
            "wrong collection",
        )
    base = 0
    parts = []
    for index, key in enumerate(data.ORDER):
        info = catalog["people"][key]
        mask, x = data.read(cache, key, info, verify=True)
        plain = b"".join(trial.clock.packets(x, base, mask))
        packed = trial.independent(x, base, mask)
        sync = [
            json.loads(s)
            for s in lzma.decompress((baseline / key / "output.xz").read_bytes()).splitlines()
        ]
        expected = Record.decode((baseline / key / "state.bin").read_bytes())
        reference = Mind.recover(Shadow(expected))
        exercise = None
        change = trial.SWITCH.get(index)
        part = dict(
            key=key,
            valid=len(x),
            base=base,
            change=change,
            sync=expected.digest,
            work=info["work"]["used"],
            early=info["work"]["earlier"],
        )
        for mode in MODES:
            d = root / mode / key
            start = latest[mode]
            if mode != "reduced" and change:
                start = _change(start, change)
                ensure((d / "changed.bin").read_bytes() == start.encode(), "unverified change")
            else:
                ensure(not (d / "changed.bin").exists(), "unexpected change")
            path = d / "output.xz"
            given = plain if mode == "json" else packed
            raw = lzma.decompress(path.read_bytes())
            now = Record.decode((d / "state.bin").read_bytes())
            ensure(
                logs[mode][index]
                == dict(
                    key=key,
                    before=start.digest,
                    after=now.digest,
                    input=sha(given),
                    output=sha(raw),
                    archive=digest(path),
                    bytes=len(given),
                ),
                "invalid capture",
            )
            if mode == "json":
                ensure(raw == exercise and now == latest["practice"], "non-reproducible rehearsal")
            else:
                rows = [json.loads(z) for z in raw.splitlines()]
                predicted, part[mode] = stream(start, info, base, mask, rows, mode, sync)
                ensure(now == predicted, "different state")
                if mode == "reduced":
                    ensure(
                        (now.tick, now.data) == (expected.tick, expected.data), "passive payload changed"
                    )
                else:
                    exercise = raw
                    active = Mind.recover(Shadow(now))
                    ensure(
                        canonical(active.living.study.pack()) == canonical(reference.living.study.pack())
                        and active.chronicle.pack() == reference.chronicle.pack(),
                        "practice changed sensing memory",
                    )
            latest[mode] = now
        parts.append(part)
        base += len(mask) + 1
    for mode, v in latest.items():
        ensure((root / mode / "private/state").read_bytes() == v.encode(), "wrong final store")
    interruptions = agent_restart.audit(root / "cuts")
    ensure(
        read(root / "cuts/report.json") == dict(schema="tfcd.agent-restart.v1", probes=interruptions),
        "changed stops",
    )
    return dict(
        schema=SCHEMA,
        files=ancestry,
        initial=record.digest,
        input=item,
        logs=logs,
        parts=parts,
        cuts=interruptions,
        summary=summary(parts, logs),
    )


def summary(parts, logs):
    total = Counter()
    reasons = Counter()
    events = Counter()
    results = Counter()
    extra = Counter()
    for p in parts:
        a, b = p["reduced"], p["practice"]
        total.update(
            seconds=p["valid"],
            work=p["work"],
            early=p["early"],
            steps=b["policy"],
            commits=a["commits"],
            confirmed=a["confirmations"],
        )
        reasons.update(a["reasons"])
        events.update(b["actions"])
        extra.update(b["costs"])
        for e in b["plans"]:
            results.update([e["result"]])
            extra.update(route_press=e["presses"], route_read=e["reads"])
    return dict(
        **total,
        reasons=dict(reasons),
        steps_by_kind=dict(events),
        outcomes=dict(results),
        extra=dict(extra),
        maximum_pending=max(p["reduced"]["max_pending"] for p in parts),
        packed=sum(d["bytes"] for d in logs["reduced"]),
        json=sum(d["bytes"] for d in logs["json"]),
    )


def audit(report, cache=None, root=None, baseline=None):
    meta = report["logs"]
    parts = report["parts"]
    s = report["summary"]
    ensure(
        report["schema"] == SCHEMA
        and report["files"] == trial.sources()
        and report["initial"] == entry().digest
        and set(meta) == set(MODES)
        and all(len(m) == 19 for m in meta.values())
        and [p["key"] for p in parts] == list(data.ORDER)
        and s == summary(parts, meta)
        and s["seconds"] == 45464
        and s["packed"] == 8 * 19 + 700 * 45464,
        "invalid agent study",
    )
    for j, p in enumerate(parts):
        a, b = p["reduced"], p["practice"]
        ensure(
            p["change"] == trial.SWITCH.get(j)
            and 0 <= a["max_pending"] == b["max_pending"] < 12
            and a["reasons"] == b["reasons"]
            and 0 < a["commits"] == b["commits"] == sum(a["reasons"].values()) <= p["valid"]
            and a["confirmations"] == b["confirmations"] == a["reasons"].get("confirmed", 0)
            and not a["plans"]
            and a["policy"] == 0
            and not a["actions"]
            and 0 <= b["policy"] == sum(b["actions"].values()) <= 48
            and len(b["plans"]) == b["actions"].get("run", 0) <= 1,
            "unbalanced steps",
        )
        r, u, v = (meta[m][j] for m in MODES)
        ensure(
            r["key"] == u["key"] == v["key"] == p["key"]
            and r["input"] == u["input"]
            and r["bytes"] == u["bytes"] == p["valid"] * 700 + 8
            and u["before"] == v["before"]
            and u["after"] == v["after"]
            and u["output"] == v["output"]
            and u["archive"] == v["archive"],
            "different inputs or choices",
        )
        for row in b["plans"]:
            keys = tuple("ABC".index(x) for x in row["expected"]["keys"])
            path = tuple(sum(int(c) << i for i, c in enumerate(x)) for x in row["expected"]["states"])
            seen = [sum(int(c) << i for i, c in enumerate(x)) for x in row["actual"]]
            result = external.replay(row["truth"], (None, None, None, None, keys, path))
            ensure(
                result == [row["result"], seen]
                and len(seen) == row["presses"] + 1
                and row["reads"] == len(seen) * 3
                and row["truth"] == (38 if j < 3 else 6 if j < 10 else 9),
                "wrong switch result",
            )
    stops = report["cuts"]
    ensure(
        len(stops) == 14
        and [(c["period"], c["stage"]) for c in stops]
        == [(w, k) for w in (12, 60) for k in agent_restart.STOPS],
        "missing kill",
    )
    for d in stops:
        n = d["period"]
        ensure(
            d["said"] == (n + 2 if d["stage"] == "durable" else 2)
            and d["found"] == (n + 2 if d["stage"] in ("rename", "directory_sync", "durable") else 2)
            and d["replayed"] + d["found"] == n + 11,
            "wrong rollback",
        )
    if root:
        ensure(report == analyse(cache, root, baseline), "different replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("baseline", type=Path)
    args = p.parse_args()
    doc = analyse(args.cache, args.out, args.baseline)
    audit(doc)
    write(args.out / "report.json", doc)
    print(doc["summary"])
