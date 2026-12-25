"""Replay expiry experiments through the split native calls before and after seal."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_capacity import recover
from check_context_lock import as_bits, bank, sample, votes
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import native

CHECK = "41c4e4252f7a14a69ce71ee1069120ae6fe5e82ea0d605ea082f348138147739"
KEYS = ("timely", "late", "disagree", "lead", "lead_diff")
NAMES = [
    "sites",
    "now",
    "later",
    "next_context",
    "later_action",
    "won",
    "lost",
    "win_then_loss",
    "loss_then_win",
]


class Host:
    """Decide the clock after begin, without a preview or current reward."""

    def __init__(self, lib, model, x, y, *, state=None):
        self.lib = lib
        self.buffers = [ct.create_string_buffer(lib.tfcd_size(index) + 63) for index in range(3)]
        self.addr = [(ct.addressof(block) + 63) & ~63 for block in self.buffers]
        self.frame = (ct.c_uint64 * 16)()
        self.record = (ct.c_uint64 * 8)()
        require(model.shape == (1346,) and x.shape == (680, 4) and len(y) == 680, "native input")
        self.model = np.ascontiguousarray(model, dtype="<f8")
        self.x = np.ascontiguousarray(x, dtype="<f8")
        self.y = list(map(int, y))
        require(lib.tfcd_initialize(*self.addr) == 0, "init")
        if state is None:
            require(lib.tfcd_filter(self.addr[2], 1, self.record) == 0, "guard")
        else:
            n = len(state) // 8
            buf = (ct.c_uint64 * n).from_buffer_copy(state)
            require(lib.tfcd_checkpoint(*self.addr, buf, n, 1) == n, "load")

    def state(self):
        buf = (ct.c_uint64 * 8192)()
        n = self.lib.tfcd_checkpoint(*self.addr, buf, 8192, 0)
        require(4 < n <= 8192, "save")
        return ct.string_at(buf, n * 8)

    def next(self, t, last, mode, lead=0):
        # The optional closing tick delivers the last outcome using the first input again.
        require(type(t) is int and 0 <= t <= 680, "tick")
        channel, actor, teacher = self.addr
        lib = self.lib
        f = self.frame
        time = 1 + 3999995 * t
        reward = 2 if not t else int(self.y[t - 1] == last)
        code = lib.tfcd_begin(
            channel,
            actor,
            self.model.ctypes.data,
            self.x.ctypes.data + 32 * (t % 680),
            t,
            1 << 63,
            time,
            time,
            reward,
            8000000,
            1,
            f,
        )
        require(code == 0, "begin")
        switch = f[9] != f[10]
        if mode == "early":
            lag = 9
        else:
            flagged = (
                mode == "late"
                or (mode == "disagree" and switch)
                or (lead > 0 and (mode == "lead" or (mode == "lead_diff" and switch)))
            )
            lag = 11 if t >= 60 and flagged else 10
        require(lib.tfcd_seal(actor, time + lag, 8000000, 1, f) == 0, "seal")
        require(f[12] == int(t < 2 or lag > 10) and f[11] == f[10 if f[12] else 9], "selected")
        if t >= 2:
            require(f[2] == time - 7999990, "release")
        ok = lib.tfcd_microstep(channel, teacher, self.model.ctypes.data, 1, 1 << 63, 0, self.record)
        require(ok == int(t > 0), "delivery")
        if ok:
            require(lib.tfcd_submit(channel, teacher, 1) == 0, "publisher")
        return bytes(f) + (bytes(self.record) if ok else b"")


def schedule(host, mode):
    past = []
    records = []
    words = {}
    picks = []
    previous = None
    for t in range(680):
        if mode == "timely" and 60 <= t <= 637:
            words[t] = host.state()
        records.append(host.next(t, previous, mode, sum(past[-8:])))
        f = host.frame
        picks.append((f[5], f[9], f[10], f[11], f[12]))
        previous = f[11]
        past.append((f[10] - f[9]) * (2 * host.y[t] - 1))
    return ["".join(map(str, col)) for col in zip(*picks, strict=True)], records, words


def reroute(inputs, start, words, old, reference, mode, hasher):
    host = Host(*inputs, state=words)
    prior = int(old[3][start - 1])
    choices = []
    changed = []
    for t in range(start, start + 43):
        block = host.next(t, prior, mode if t == start else "timely")
        if mode == "early":
            baseline = reference[t]
            require(
                block[:104] + block[112:] == baseline[:104] + baseline[112:]
                and (t == start or block == baseline),
                "placebo",
            )
        else:
            if t == start:
                require(block[:88] + block[120:] == reference[t][:88] + reference[t][120:], "same start")
            hasher.update(block)
        prior = host.frame[11]
        choices.append(prior)
        changed.append(int(host.frame[5] != int(old[0][t])))
    if mode == "late":
        body = hashlib.sha256(host.model.tobytes()).digest() + host.state()
        hasher.update(hashlib.sha256(body).digest() + body)
    return choices, changed


def row_counts(item, model, lib, x, y, i, source, layout):
    states = {}
    baseline = []
    ready = item["routes"]["timely"]
    require(set(item["routes"]) == set(KEYS), "routes")
    for policy in KEYS:
        stream, packets, points = schedule(Host(lib, model, x, y), policy)
        require(stream == item["routes"][policy], "clock trajectory")
        if policy == "timely":
            baseline = packets
            states = points
    original = source["paths"][layout]
    require(
        [ready[k] for k in (0, 2, 3, 4)] == [original[k] for k in ("context", "local", "action", "safe")],
        "parent path",
    )
    counts = {tag: np.zeros(len(NAMES), dtype=int) for tag in ("agree", "ahead", "tie", "behind")}
    witness = None
    stamp = hashlib.sha256()
    trial = (lib, model, x, y)
    correct = [int(label == int(a)) for a, label in zip(ready[3], y, strict=True)]
    gain = [
        int(label == int(h)) - correct[t] for t, (label, h) in enumerate(zip(y, ready[2], strict=True))
    ]
    for t, entry in zip(range(60, 638), item["pairs"], strict=True):
        if t in (60, 159, 419, 637):
            reroute(trial, t, states[t], ready, baseline, "early", None)
        acts, context = reroute(trial, t, states[t], ready, baseline, "late", stamp)
        require(entry == [int(as_bits(v[::-1]), 2) for v in (acts, context)], "intervention bits")
        hit = [int(u == v) for u, v in zip(acts, y[t : t + 43], strict=True)]
        total = sum(hit) - sum(correct[t : t + 43])
        change = next((offset for offset in range(1, 43) if hit[offset] != correct[t + offset]), None)
        past = sum(gain[t - 8 : t])
        tag = "agree" if gain[t] == 0 else ("tie" if not past else "behind" if past < 0 else "ahead")
        if witness is None and tag == "agree" and change is not None:
            witness = [i, t, change, context[1], total]
        d = gain[t]
        counts[tag] += [
            1,
            d,
            total - d,
            context[1],
            int(change is not None),
            int(total > 0),
            int(total < 0),
            int(d == 1 and total < 0),
            int(d == -1 and total > 0),
        ]
    require(stamp.hexdigest() == item["stamp"], "native updates and states")
    return counts, witness


def tally(path, target, with_recovery):
    _, a, h, issued, flags = path
    scores = sum(x == y for x, y in zip(issued[60:], target[60:], strict=True))
    bills = [t for t in range(60, 680) if flags[t] == "1"]
    same = len([i for i in bills if h[i] == a[i]])
    rates = []
    if with_recovery:
        rates = [
            recover(issued[lo:hi], target[lo:hi])
            for lo, hi in ((160, 300), (300, 420), (420, 560), (560, 680))
        ]
    return [scores, len(bills), same, rates]


def final_cell(rows, founder):
    grouped = {name: np.zeros(9, dtype=int) for name in ("agree", "ahead", "tie", "behind")}
    ex = None
    for counts, witness, _ in rows:
        if ex is None:
            ex = witness
        for name, v in counts.items():
            grouped[name] += v
    routes = {}
    for policy in (*KEYS, "knn48"):
        totals = [v[policy] for _, _, v in rows]
        result = {
            "hits": sum(record[0] for record in totals),
            "late": sum(record[1] for record in totals),
            "late_agree": sum(record[2] for record in totals),
            "delta": [v[policy][0] - v["timely"][0] for _, _, v in rows],
        }
        if founder:
            times = [i for current in totals for i in current[3]]
            result.update(times=times, met=len([k for k in times if k and k <= 42]))
        routes[policy] = result
    lead = routes["lead_diff"]
    verdict = (
        lead["met"] == 80
        if founder
        else all(lead["hits"] > routes[ref]["hits"] for ref in ("timely", "late"))
        and lead["hits"] >= routes["knn48"]["hits"]
    )
    return dict(
        slots={k: v.tolist() for k, v in grouped.items()}, example=ex, routes=routes, passed=verdict
    )


def restore_inputs(source, pool, raw):
    i = source["index"]
    if source["track"] == "founders":
        x, q = raw[i], raw[(i + 10) % 20]
        cls = (x[:, 1] > x[:, 0]).astype(int)
    else:
        (x, cls), (q, _) = sample(
            pool, raw, i, True, draw=20000 if source["track"] == "real" else 25122508
        )
    require(
        hashlib.sha256(np.vstack((x, q)).astype("<f8").tobytes()).hexdigest() == source["input_sha256"],
        "samples",
    )
    y = cls.copy()
    if source["world"] == "reversing":
        y[160:300] ^= 1
        y[420:560] ^= 1
    require(as_bits(y) == source["truth"], "truth")
    knn = next(votes(x, y, q, lengths=(48,)))[0]
    require(source["paths"]["knn48"]["action"] == knn, "knn")
    return x, list(map(int, y)), knn


def verify(har, capacity, ledger, summary):
    info = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())
    require(
        sha(har) == info["har"]
        and sha(capacity) == info["ledger"]
        and sha(ROOT / "research/EXPIRY_PROTOCOL.md") == CHECK,
        "input identity",
    )
    expected = json.loads(summary.read_bytes())
    require(
        expected["ledger"] == sha(ledger)
        and expected["capacity"] == sha(capacity)
        and expected["protocol"] == CHECK,
        "report identity",
    )
    models, raw, _ = fixture()
    pool = bank(har)
    results = {}
    with (
        tempfile.TemporaryDirectory() as tmp,
        capacity.open() as prior,
        gzip.open(ledger, "rt", encoding="ascii") as file,
    ):
        versions = {name: native(compile_variant(Path(tmp), name)) for name in ("native", "dual64")}
        for layout in versions:
            for part in ("actor", "control"):
                require(
                    sha(Path(tmp) / layout / "src" / (part + ".rs")) == info["source"][layout][part],
                    "source",
                )
        for record in prior:
            parent = json.loads(record)
            track, world, i = (parent[field] for field in ("track", "world", "index"))
            if track == "margin":
                continue
            x, y, k = restore_inputs(parent, pool, raw)
            for key, lib in versions.items():
                label = "/".join([key, track, world])
                case = results.setdefault(label, [])
                item = json.loads(file.readline())
                require(item["source"] == [key, track, world, i] and i == len(case), "case order")
                counts, witness = row_counts(item, models[i], lib, x, y, i, parent, key)
                paths = dict(item["routes"], knn48=["", k, k, k, "0" * 680])
                scores = {
                    name: tally(v, parent["truth"], track == "founders") for name, v in paths.items()
                }
                case.append((counts, witness, scores))
                if len(case) == 20:
                    print("Replayed", label, flush=True)
        require(
            not file.read(1)
            and len(results) == 10
            and all(len(group) == 20 for group in results.values()),
            "incomplete",
        )
    cells = {k: final_cell(rows, "/founders/" in k) for k, rows in results.items()}
    decisions = {
        key: sum(c["passed"] for name, c in cells.items() if name.startswith(key + "/")) == 5
        for key in versions
    }
    require(
        expected
        == dict(
            protocol=CHECK,
            capacity=sha(capacity),
            ledger=sha(ledger),
            fields=NAMES,
            cells=cells,
            passed=decisions,
        ),
        "count or verdict",
    )
    print("Verified 115600 interventions, 800 placebos, 1000 closed trajectories", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "capacity", "ledger", "summary"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.har, args.capacity, args.ledger, args.summary)
