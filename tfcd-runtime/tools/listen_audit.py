"""Replay the clocked life CLI from public observations, receipts and separately timed host events."""

import argparse
import hashlib
import json
import lzma
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import listen_clock as trial
import listen_source as data
import numpy as np
import pace_clock
import play_eval
import play_oracle
from life_eval import GENESIS, oracle
from listen_clock import NS, P
from observer_recovery import encoded

from tfcd.artifacts import digest, write
from tfcd.journal import MAX_PAYLOAD, Record
from tfcd.life import Mind
from tfcd.life_room import receipt
from tfcd.living import ROOMS, Life
from tfcd.trace import ensure


def load(path):
    return json.loads(path.read_bytes())


def stats(values):
    x = np.sort(np.asarray(values, dtype=np.int64))
    n = len(x)
    if not n:
        return dict(n=0, total=0, late=0, second=0)
    ensure(x[0] >= 0, "negative duration")
    return dict(
        n=n,
        total=int(x.sum()),
        late=int((x > P).sum()),
        second=int((x > NS).sum()),
        **{
            name: int(x[(n * q - 1) // 1000])
            for name, q in (("p50", 500), ("p95", 950), ("p99", 990), ("p999", 999), ("worst", 1000))
        },
    )


def timing(m, flags):
    start = m[:, 1] - m[:, 0]
    cost = m[:, 3] - m[:, 0]
    state = cost.reshape(-1, 25)
    return dict(
        known_late=int((start > P).sum()),
        submission=stats(start),
        write=stats(m[:, 2] - m[:, 0]),
        round_trip=stats(m[:, 3] - m[:, 1]),
        all=stats(cost),
        pending=stats(state[:, :24].ravel()),
        commit=stats(state[:, 24]),
        event=stats(state[flags[0], 24]),
        active=stats(state[flags[1], 24]),
    )


def host(blocks, key, cfg, times, masks, reply):
    previous = None
    groups = []
    elapsed = []
    n = len(masks)
    for j in range(0, n, cfg["beat"]):
        i = min(n, j + cfg["beat"])
        w, line = next(blocks)
        prefix, tag, upto, slots, t, rows, seconds, events = line.split()
        s = int(np.count_nonzero(masks[:i] != data.UNSEEN))
        a = reply[s - 1]["changes"] if s else 0
        t = int(t)
        ensure(
            (prefix, tag, int(upto), int(slots), int(rows), int(seconds), int(events))
            == ("beat", key, i, n, s * 25, s, a)
            and t >= i * NS
            and (not s or t >= int(times[s * 25 - 1, 3]))
            and (s == len(reply) or t <= int(times[s * 25, 1])),
            "inconsistent live trace",
        )
        if previous:
            groups.append(int(w - previous[0] - (t - previous[1])))
        previous = (w, t)
        elapsed.append(t)
    return dict(
        count=len(groups),
        over=sum(abs(k) > P for k in groups),
        high=max(map(abs, groups), default=0),
        difference=sum(groups),
        last=elapsed[-1],
    )


def previous(folder):
    if folder is None:
        return GENESIS
    raw = (folder / data.FIRST[-1] / "state.bin").read_bytes()
    prior = load(folder / "record.json")
    r = Record.decode(raw)
    ensure(
        prior["parts"][-1]["after"] == r.digest and prior["settings"] == trial.settings("first"),
        "wrong predecessor",
    )
    return r


def rates(s):
    return Counter(
        dict(
            **asdict(s.study.stats),
            changes=s.changes,
            samples=s.study.cursor,
            cost=s.spent,
            total=sum(q.attempts for q in s.rooms.values()),
            done=sum(q.done for q in s.rooms.values()),
            impossible=sum(q.refused for q in s.rooms.values()),
            incomplete=sum(q.incomplete for q in s.rooms.values()),
        )
    )


def on_trial(agent, trip, counter):
    a = trip.attempt
    possible = oracle(trip.room).lookup(0, a.goal) is not None
    play_eval.verify_trial(a, play_oracle.edges(agent.rooms[trip.room].toy), possible, False)
    ensure(
        trip.auto
        and set(a.goal.words) <= set(agent.study.ideas.qualified())
        and a.goal.avoid is None
        and 16 <= len(a.steps) + agent.credit <= 24,
        "not an allowed action",
    )
    counter[a.decision] += 1
    counter["possible"] += int(possible)
    counter["duet"] += int(len(a.goal.words) == 2)
    counter["presses"] += len(a.steps)


def reproduce(folder, item, agent, r, masks, x, base, cfg, blocks):
    key = item["key"]
    path = folder / key
    ensure(
        load(path / "part.json") == item and item["files"] == {k: digest(path / k) for k in trial.FILES},
        "changed recordings",
    )
    ensure(item["opening"] == agent.through and item["before"] == r.digest, "failed restart")
    n = item["rows"]
    check_input = hashlib.sha256()
    for line in trial.packets(x, base, masks):
        check_input.update(line)
    ensure(check_input.hexdigest() == item["input"], "different input stream")
    times = np.frombuffer(lzma.decompress((path / "elapsed.xz").read_bytes()), "<i8").reshape(n, 4)
    offsets = np.flatnonzero(masks != data.UNSEEN)[:, None] * NS + P * np.arange(25)
    ensure(
        np.array_equal(offsets.ravel(), times[:, 0])
        and np.all(np.diff(times, axis=1) >= 0)
        and np.all(times[1:, 1] >= times[:-1, 3])
        and int(times[-1, -1]) <= item["elapsed"],
        "reordered input",
    )
    with lzma.open(path / "replies.xz") as f:
        replies = [json.loads(line) for line in f]
    ensure(len(replies) * 25 == n == 25 * len(x), "wrong number of complete seconds")
    clock = host(blocks, key, cfg, times, masks, replies)
    ensure(clock["last"] <= item["elapsed"], "guest end is premature")
    sent = hashlib.sha256()
    initial = rates(agent)
    last = -2
    flags = np.zeros((2, len(x)), dtype=bool)
    steps = Counter()
    largest = 0
    for j, (pos, v) in enumerate(
        zip(np.flatnonzero(masks != data.UNSEEN).tolist(), replies, strict=True)
    ):
        start = (base + pos) * NS
        for i in range(24):
            sent.update(encoded(dict(pending=i + 1, at_ns=start + P * i, physical_authority=False)))
        sent.update(encoded(v))
        stamp = start + 24 * P
        new = pos != last + 1
        code = int(masks[pos])
        count = agent.changes
        trip = agent.listen(code + 16 * new, stamp)
        if trip:
            on_trial(agent, trip, steps)
        state = Mind(living=agent, clock=agent.clock).pack()
        r = Record(j + 1 + initial["samples"], 0, agent.clock, bytes.fromhex(r.digest), state)
        largest = max(largest, len(state))
        event = agent.changes != count
        flags[:, j] = event, trip is not None
        current = agent.study
        p = current.prediction()
        expected = dict(
            at_ns=stamp,
            second=current.cursor,
            mask=code,
            segment=new,
            discarded=0,
            stable=current.pulse.stable,
            changes=agent.changes,
            confirmed=current.history[-1]._asdict() if event else None,
            predict=p.likely if p else None,
            order=current.ideas.predict() if p else None,
            trial=receipt(agent, trip) if trip else None,
            tick=r.tick,
            revision=r.generation,
            sha256=r.digest,
            physical_authority=False,
        )
        ensure(encoded(v) == encoded(expected), "different observation, decision or state digest")
        last = pos
    ensure(
        sent.hexdigest() == item["replies"]
        and r.digest == item["after"]
        and (path / "state.bin").read_bytes() == r.encode(),
        "different outputs",
    )
    after = Mind.recover(SimpleNamespace(current=r))
    ensure(after.pack() == r.data, "end state failed to reload")
    return (
        dict(
            key=key,
            clock=clock,
            timing=timing(times, flags),
            deltas=dict(rates(agent) - initial),
            press=dict(steps),
            peak=largest,
        ),
        after.living,
        r,
        times,
        flags,
    )


def analyze(root, stage):
    folder = root / stage
    cache = root / "input"
    catalog = data.source(cache)
    cfg = trial.settings(stage)
    doc = load(folder / "record.json")
    ensure(
        doc["sources"] == trial.sources()
        and doc["input"] == digest(cache / "input.json")
        and doc["settings"] == cfg
        and doc["schema"] == "tfcd.listen.clock.v1",
        "different command",
    )
    code = folder / "source"
    ensure(
        doc["snapshot"] == {p.name: digest(p) for p in code.glob("*.py")}
        and all(
            doc["snapshot"][v + ".py"] == doc["sources"]["src/tfcd/" + v + ".py"] for v in trial.TRACK
        ),
        "incomplete program snapshot",
    )
    clock, windows = pace_clock.stamps(folder / "clock-windows.log")
    ensure(
        (folder / "output.log").read_text().splitlines() == [t[1] for t in clock], "different progress"
    )
    blocks = iter(clock)
    r = previous(root / "first" if stage == "rest" else None)
    agent = Mind.recover(SimpleNamespace(current=r)).living or Life.create(live=True)
    first = rates(agent)
    people = []
    data_rows = []
    flags = []
    for key, d in zip(cfg["people"], doc["parts"], strict=True):
        base, n = trial.config_for(stage, catalog, key)
        masks, x = data.read(cache, key, catalog["people"][key], verify=True)
        masks = masks[:n]
        x = x[: np.count_nonzero(masks != data.UNSEEN)]
        ensure(d["key"] == key and d["base"] == base and d["slots"] == n, "unexpected timeline")
        q, agent, r, m, f = reproduce(folder, d, agent, r, masks, x, base, cfg, blocks)
        people.append(q)
        data_rows.append(m)
        flags.append(f)
    joined = np.concatenate(data_rows)
    picks = np.concatenate(flags, axis=1)
    _, line = next(blocks)
    ensure(
        next(blocks, None) is None
        and line.split()
        == ["complete", stage, str(len(joined)), str(r.generation), str(r.tick), r.digest],
        "missing final progress",
    )
    costs = Counter()
    for key in cfg["people"]:
        masks, x = data.read(cache, key, catalog["people"][key])
        row = data.measure(x[:40] if stage == "pilot" else x)[1]
        costs.update({k: v for k, v in row.items() if k != "bins"})
    return dict(
        schema="tfcd.listen.audit.v1",
        stage=stage,
        run=doc,
        windows=windows,
        files={p: digest(folder / p) for p in ("record.json", "output.log", "clock-windows.log")},
        results=people,
        scores=dict(rates(agent) - first),
        timing=timing(joined, picks),
        steps=sum((Counter(y["press"]) for y in people), Counter()),
        work=costs,
        cumulative=rates(agent),
        size=len(r.data),
        known={k: agent.rooms[k].graph.known for k in ROOMS},
    )


def audit(report, stage, root=None, prior=None):
    cfg = trial.settings(stage)
    run = report["run"]
    ensure(
        report["schema"] == "tfcd.listen.audit.v1"
        and report["stage"] == stage
        and run["settings"] == cfg
        and run["sources"] == trial.sources()
        and run["schema"] == "tfcd.listen.clock.v1",
        "incorrect protocol",
    )
    if stage == "rest":
        ensure(
            prior
            and prior["stage"] == "first"
            and prior["run"]["snapshot"] == run["snapshot"]
            and prior["run"]["input"] == run["input"],
            "not a continuation",
        )
        prev = Counter(prior["cumulative"])
        last = prior["run"]["parts"][-1]["after"]
    else:
        prev = Counter()
        last = GENESIS.digest
    t = report["timing"]
    aggregate = Counter()
    steps = Counter()
    slots = 0
    for key, item, v in zip(cfg["people"], run["parts"], report["results"], strict=True):
        h = v["clock"]
        d = Counter(v["deltas"])
        c = Counter(v["press"])
        u = v["timing"]
        ensure(
            key == v["key"] == item["key"]
            and last == item["before"]
            and item["rows"] == 25 * d["samples"] == u["all"]["n"]
            and item["resume"] > 0
            and item["child_cpu"] > 0
            and item["elapsed"] >= h["last"] >= item["slots"] * NS
            and h["count"] == (item["slots"] - 1) // cfg["beat"]
            and 0 <= h["over"] <= h["count"]
            and abs(h["difference"]) <= h["count"] * h["high"]
            and 0 < v["peak"] <= MAX_PAYLOAD,
            "wrong source or clock",
        )
        ensure(
            d["changes"] == u["event"]["n"]
            and 0 <= d["hits"] <= d["scored"] < d["changes"] + 1
            and d["done"] == c["done"]
            and d["impossible"] == c["impossible"]
            and d["incomplete"] == c["budget"] + c["unknown"]
            and 0 <= d["done"] <= c["possible"] <= d["total"] - d["impossible"]
            and d["cost"] == c["presses"] <= 24 * d["total"]
            and d["done"] + d["incomplete"] + d["impossible"] == d["total"] == u["active"]["n"],
            "bad decision count",
        )
        slots += item["slots"]
        aggregate.update(d)
        steps.update(c)
        last = item["after"]
    target = {"pilot": (80, 80), "first": (8278, 8278), "rest": (44754, 37186)}
    n = aggregate["samples"]
    ensure(
        (slots, n) == target[stage]
        and aggregate == Counter(report["scores"])
        and steps == Counter(report["steps"])
        and aggregate + prev == Counter(report["cumulative"])
        and report["work"]["all"] == 75 * n
        and 0 < report["work"]["used"] <= 75 * n
        and 0 < report["size"] <= max(q["peak"] for q in report["results"])
        and report["windows"]["windows_ns"] > 0
        and set(report["known"]) == set(ROOMS)
        and all(0 <= v <= 32 for v in report["known"].values()),
        "wrong experiment size",
    )
    ensure(
        t["all"]["n"] == 25 * n
        and t["commit"]["n"] == n
        and t["pending"]["n"] == 24 * n
        and t["known_late"] == t["submission"]["late"] <= t["all"]["late"]
        and t["all"]["late"] == t["commit"]["late"] + t["pending"]["late"],
        "incomplete timing counts",
    )
    for k in ("all", "submission", "write", "round_trip", "commit", "pending", "active", "event"):
        for metric in ("n", "total", "late", "second"):
            ensure(
                t[k][metric] == sum(row["timing"][k][metric] for row in report["results"]), "timing sum"
            )
        ensure(
            t[k].get("worst", 0) == max(row["timing"][k].get("worst", 0) for row in report["results"]),
            "timing maximum",
        )
    if root:
        ensure(report == analyze(root, stage), "replay disagrees")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=trial.CONFIG)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    doc = analyze(args.root, args.stage)
    audit(doc, args.stage, prior=load(args.prior) if args.prior else None)
    write(args.output, doc)
    print("Verified", args.stage, doc["scores"], doc["steps"], doc["work"])
    for k in ("all", "commit", "active"):
        print(k, doc["timing"][k])
