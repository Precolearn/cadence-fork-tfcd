"""Compare disjoint one-second motions against full integer search, with blinded reassembly."""

import argparse
import base64
import hashlib
import json
import shutil
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import continuous_eval as continuous
import numpy as np
import watch_eval
from field_eval import LABELS, SHA, episode
from response_eval import MOVES, teach_lab
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.pulse import Lesson, Memory, Receiver, excerpt
from tfcd.response import Listener
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/PULSE_PROTOCOL.md"
SEEDS = (*watch_eval.SEEDS, 237163)
MODES = ("swift", "patient")


def samples(raw, start):
    return [
        dict(at_ns=40000000 * (start + j), torso=r[:3], arm=r[3:6], leg=r[6:])
        for j, r in enumerate(raw.tolist())
    ]


def fit(data, p, store, prior):
    initialize(store)
    h = hashlib.sha256()
    with journal(store) as disk:
        app = Lesson(disk)
        classic = Record(0, 0, 0, bytes(32), b"")
        step = 0
        selected = []
        for blocks, _, _, _ in episode(p, 200):
            for batch in blocks:
                for i in batch:
                    for t, item in enumerate(samples(data[i], step)):
                        msg = app.accept(item)
                        ensure((msg is None) == (t != 124), "unexpected teaching clock")
                    step += 125
                q = msg["question"]
                j = int(batch[(q["clip"] - 1) % 10])
                selected.append(j)
                h.update(j.to_bytes(2, "little"))
                result = app.accept(dict(answer=q["token"], word=LABELS[j // 60]))
                ensure(result["lessons"] == len(selected), "missing answer")
                classic = Record(
                    len(selected), 0, len(selected), bytes.fromhex(classic.digest), app.memory.book.pack()
                )
        ensure(
            prior["questions"] == h.hexdigest() and prior["sensor"] == classic.digest, "different lessons"
        )
        receipt = disk.current
    with journal(store) as disk:
        book = Memory.load(disk)
        ensure(book.pack() == receipt.data and disk.current == receipt, "failed to reload")
        amounts = book.lengths()
        return dict(
            person=p + 1,
            selected=selected,
            questions=h.hexdigest(),
            long=classic.digest,
            sensor=receipt.digest,
            bytes=len(receipt.data),
            sizes=amounts,
            words=[LABELS.index(w) for w in book.book.names],
            setup=(sum(amounts) ** 2 - sum(n * n for n in amounts)) // 2,
        )


def features(frames):
    v = frames.reshape(-1, 25, 3, 3) / 9.80665
    xy = np.concatenate((v, np.sqrt((v * v).sum(axis=3, keepdims=True))), axis=3)
    raw = np.concatenate(
        [
            xy.mean(axis=1) * 6,
            np.log(0.001 + xy.std(axis=1)),
            0.7 * np.log(0.001 + np.diff(xy, axis=1).std(axis=1)),
        ],
        axis=2,
    )
    return np.floor(128 * np.clip(raw, -10, 10) + 0.5).astype(np.int16).reshape(-1, 36)


def reference(book, frames):
    lengths = book.lengths()
    examples = np.vstack(tuple(book.clips.values())).astype(np.int64)
    queries = features(frames)
    native = np.stack([excerpt(x) for x in frames.reshape(-1, 25, 3, 3)])
    ensure(np.array_equal(queries, native), "feature quantization")
    values = []
    for start in range(0, len(queries), 64):
        x = queries[start : start + 64].astype(np.int64)
        squared = (
            (x * x).sum(axis=1)[:, None] + (examples * examples).sum(axis=1)[None, :] - 2 * x @ examples.T
        )
        values.append(np.minimum.reduceat(squared, np.cumsum([0, *lengths[:-1]]), axis=1))
    costs = np.vstack(values)
    code = costs.argmin(axis=1)
    minima = np.sort(costs, axis=1)
    a, b = minima[:, 0], minima[:, 1]
    accept = (a <= 294912) & (a < b) & (5 * a <= 4 * b)
    names = np.array([LABELS.index(w) for w in book.book.names])
    return np.where(accept, names[code], -1), np.where(accept, 1 + (5 * a <= 3 * b).astype(int), 0)


def observe(p, group, store, path, signal, summary, routes):
    archive = path / "initial"
    with journal(store) as disk:
        book = Memory.load(disk)
        raw, quality = reference(book, signal)
        fast = Receiver(disk, swift=True)
        patient = Receiver(disk)
        full = Receiver(disk, full=True)
        receivers = (fast, patient, full)
        cost = []
        labels = []
        decisions = {k: [] for k in MODES}
        for j, sec in enumerate(signal.reshape(-1, 25, 9)):
            for d in samples(sec, 25 * j):
                a, b, c = (r.accept(d) for r in receivers)
            ensure(
                all(
                    m["clip"] == j + 1
                    and m["at_ns"] == (25 * j + 24) * 40000000
                    and m["sha256"] == summary["sensor"]
                    and m["physical_authority"] is False
                    for m in (a, b, c)
                ),
                "missing sample",
            )
            ensure(
                all(
                    (watch_eval.label(m["observed"]), m["strength"]) == (raw[j], quality[j])
                    for m in (a, b, c)
                ),
                "different full or reference decisions",
            )
            ensure(
                a["examined"] == b["examined"]
                and c["examined"] == full.search.size
                and not c["early"]
                and b["agreement"] == c["agreement"]
                and b["stable"] == c["stable"],
                "different path with early termination",
            )
            cost.append((a["examined"], int(a["early"])))
            labels.append((int(raw[j]) + 1, int(quality[j])))
            for mode, item in zip(MODES, (a, b), strict=True):
                decisions[mode].append(item)
        ensure(disk.current.digest == summary["sensor"], "writes on test")
    runs = {}
    for mode in MODES:
        target = shutil.copytree(archive, path / f"{group}-{mode}")
        with journal(target) as tape:
            app = Lab(tape, 200 + p)
            response = Listener(app, 128)
            events = []
            for item in decisions[mode]:
                reply = response.feed(item)
                ensure((reply is not None) == bool(item["stable"]), "discrepant latch")
                if reply is None or reply["status"] == "unmapped":
                    continue
                name = reply["word"]
                ensure(name in routes and not reply["physical_authority"], "unverified term")
                if reply["moved"]:
                    word, d, clip, task = app.mind.responses[-1]
                    ensure(
                        word == name
                        and d == summary["sensor"]
                        and clip == item["clip"]
                        and task.moves() == [MOVES[k] for k in routes[name]]
                        and task.path == tuple(reply["executed"]),
                        "incorrect path history",
                    )
                events.append([item["clip"], LABELS.index(name), reply["status"]])
            stamp = tape.current.digest
        with journal(target) as restored:
            ensure(
                restored.current.digest == stamp
                and len(Lab(restored, 200 + p).mind.responses)
                == min(24, sum(e[2] == "performed" for e in events)),
                "lost actions",
            )
        runs[mode] = dict(events=events, receipt=stamp)
    return dict(raw=pack(labels), cost=pack(cost), runs=runs)


def pack(rows):
    return base64.b64encode(np.asarray(rows, dtype="<u2").tobytes()).decode("ascii")


def unpack(code):
    v = np.frombuffer(base64.b64decode(code, validate=True), dtype="<u2").reshape(-1, 2)
    ensure(len(v) == 2845, "different length")
    return v.astype(int)


def votes(raw, known, mode):
    expected = []
    last = -1
    for t, (label, quality) in enumerate(raw):
        if t < 1 or not quality or label != raw[t - 1, 0] or label == last:
            continue
        if mode == "patient":
            if t < 2 or label != raw[t - 2, 0]:
                continue
            if max(quality, raw[t - 1, 1]) < 2 or max(raw[t - 1, 1], raw[t - 2, 1]) < 2:
                continue
        last = label
        if label - 1 in known:
            expected.append((t + 1, label - 1))
    return expected


def summarize(rows, seed, prior, *, modes=MODES, verify=votes):
    results = {}
    for mode in modes:
        counts = Counter(
            {k: 0 for k in ("false_wake", "wrong_cue", "wrong_move", "missed", "duplicate", "limited")}
        )
        delays = []
        for p, info in enumerate(rows):
            item = info["tests"][str(seed)]
            raw = unpack(item["raw"])
            distances = unpack(item["cost"])
            references = prior["groups"][0]["rows"][p]
            known = {LABELS.index(k) for k in references["paths"]}
            ensure(
                all(
                    (label == level == 0) or ((label - 1) in info["words"] and 1 <= level <= 2)
                    for label, level in raw
                ),
                "unknown decision",
            )
            n = sum(info["sizes"])
            ensure(
                all(
                    (
                        1 <= v <= n
                        and shortcut == 1
                        and raw[j, 1] == 2
                        and j > 0
                        and raw[j, 0] == raw[j - 1, 0]
                        and v <= info["sizes"][info["words"].index(raw[j, 0] - 1)]
                    )
                    or (v == n and not shortcut)
                    for j, (v, shortcut) in enumerate(distances)
                ),
                "shortcut count",
            )
            counts["compared"] += int(distances[:, 0].sum())
            counts["early"] += int(distances[:, 1].sum())
            counts["full"] += len(raw) * n
            counts["setup"] += info["setup"]
            counts["windows"] += len(raw)
            test = item["runs"][mode]
            expected = verify(raw, known, mode)
            ensure(
                [(t, y) for t, y, _ in test["events"]] == expected
                and len(bytes.fromhex(test["receipt"])) == 32,
                "mismatched motion confirmations",
            )
            offset, order, _, starts = continuous.schedule(p, seed)
            counts["positive"] += sum(name in known for name in order)
            counts["negative"] += sum(name not in known for name in order)
            counts["not_taught"] += sum(name in known and name not in info["words"] for name in order)
            seen = set()
            hit = set()
            completed = set()
            for j, (clip, label, status) in enumerate(test["events"]):
                ensure(
                    status in ("performed", "not_ready", "unavailable", "budget", "limit")
                    and (status == "limit") == (j >= 128),
                    "bad simulation",
                )
                end = offset + clip * 25
                at = int(np.searchsorted(starts, end - 1, side="right")) - 1
                target = order[at]
                counts["limited"] += int(status == "limit")
                counts["wakes"] += 1
                counts["duplicate"] += int(at in seen)
                seen.add(at)
                if label != target:
                    counts["wrong_cue" if target in known else "false_wake"] += 1
                    counts["wrong_move"] += int(status == "performed")
                    continue
                if at not in hit:
                    hit.add(at)
                    delays.append((end - starts[at]) * 40)
                if status == "performed":
                    completed.add(at)
            counts["hit"] += len(hit)
            counts["completed"] += len(completed)
        counts["wrong_wake"] = counts["wrong_cue"] + counts["false_wake"]
        counts["missed"] = counts["positive"] - counts["hit"]
        counts["median_ms"] = statistics.median(delays)
        counts["p95_ms"] = sorted(delays)[(95 * len(delays) - 1) // 100]
        results[mode] = dict(counts)
    return results


def audit(doc, prior, root=None):
    ensure(
        doc["dataset"] == SHA
        and doc["protocol"] == digest(PROTOCOL)
        and doc["schema"] == "tfcd.pulse.v1"
        and doc["real_time"] is False
        and doc["physical_authority"] is False,
        "wrong pulse protocol",
    )
    rows = doc["rows"]
    ensure(len(rows) == 8 and set(doc["totals"]) == set(map(str, SEEDS)), "missing cases")
    for p, item in enumerate(rows):
        source = prior["groups"][0]["rows"][p]
        chosen = item["selected"]
        blocks = [group for groups, _, _, _ in episode(p, 200) for group in groups]
        ensure(
            len(chosen) == 57 and all(j in group for j, group in zip(chosen, blocks, strict=True)),
            "non-teaching data",
        )
        names = [j // 60 for j in chosen]
        sizes = [5 * min(8, names.count(i)) for i in dict.fromkeys(names)]
        check = hashlib.sha256(b"".join(int(i).to_bytes(2, "little") for i in chosen)).hexdigest()
        ensure(
            item["person"] == p + 1
            and check == item["questions"] == source["questions"]
            and item["long"] == source["sensor"],
            "different questions or sensor book",
        )
        ensure(
            item["words"] == list(dict.fromkeys(names))
            and sizes == item["sizes"]
            and item["setup"] == (sum(sizes) ** 2 - sum(s * s for s in sizes)) // 2,
            "wrong capacity or cost",
        )
        ensure(
            set(item["tests"]) == set(map(str, SEEDS))
            and len(bytes.fromhex(item["sensor"])) == 32
            and 0 < item["bytes"] < 262144,
            "bad receipts",
        )
        if root:
            state = Record.decode((root / f"{p + 1}.rec").read_bytes())
            book = Memory.restore(state.data)
            ensure(
                state.digest == item["sensor"]
                and state.tick == state.generation == 57
                and not state.reserved
                and len(state.data) == item["bytes"]
                and book.lengths() == sizes
                and list(book.book.names) == [LABELS[k] for k in item["words"]],
                "stored pulse memory changed",
            )
    for seed in SEEDS:
        ensure(summarize(rows, seed, prior) == doc["totals"][str(seed)], "changed pulse scores")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/watch.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ensure(digest(args.source) == SHA, "source mismatch")
    prior = json.loads(args.prior.read_bytes())
    args.output.mkdir(mode=0o700)
    rows = []
    with ZipFile(args.source) as z:
        for p in range(8):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                original = prior["groups"][0]["rows"][p]
                data = signals(z, p)
                summary = fit(data, p, path / "sensor", original)
                with journal(path / "sensor") as disk:
                    (args.output / f"{p + 1}.rec").write_bytes(disk.current.encode())
                initialize(path / "initial")
                routes = teach_lab(p, path / "initial")
                ensure({a: list(b) for a, b in routes.items()} == original["paths"], "different routes")
                summary["tests"] = {}
                for k in SEEDS:
                    offset, _, ids, _ = continuous.schedule(p, k)
                    sequence = data[ids].reshape(-1, 9)[offset : offset + 569 * 125]
                    summary["tests"][str(k)] = observe(
                        p, k, path / "sensor", path, sequence, summary, routes
                    )
                rows.append(summary)
                print("completed", p + 1, summary["bytes"], flush=True)
    totals = {str(k): summarize(rows, k, prior) for k in SEEDS}
    doc = dict(
        schema="tfcd.pulse.v1",
        dataset=SHA,
        protocol=digest(PROTOCOL),
        real_time=False,
        physical_authority=False,
        rows=rows,
        totals=totals,
    )
    audit(doc, prior, args.output)
    with (args.output / "pulse.json").open("x", encoding="utf-8") as f:
        print(json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
    for k in SEEDS:
        for name, item in totals[str(k)].items():
            print(
                k,
                name,
                *[
                    item[s]
                    for s in (
                        "hit",
                        "wrong_wake",
                        "completed",
                        "wrong_move",
                        "median_ms",
                        "p95_ms",
                        "early",
                        "compared",
                        "full",
                        "limited",
                    )
                ],
            )


if __name__ == "__main__":
    main()
