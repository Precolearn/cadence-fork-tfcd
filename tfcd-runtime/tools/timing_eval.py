"""Prequential waiting-time forecasts on complete ticks and a separate dense minute stream."""

import argparse
import hashlib
import json
from pathlib import Path
from struct import Struct

import agent_stream as trial
import listen_source as source
import timing_reference as ref

from tfcd.artifacts import digest, write
from tfcd.duration import Cue, Interval, Table, alternatives, gates
from tfcd.experience import METER_SHA, tape
from tfcd.intervals import Debounce
from tfcd.timing import Timing
from tfcd.trace import ensure

ORDER = source.ORDER
GROUPS = {
    "development": source.FIRST,
    "movement": source.NEXT,
    "pamap": source.OTHER,
    "electric": ("electric",),
}
MODELS = ("frequency", "age", "mask", "tree", "combined")
ROW = Struct("<QQ?BBBQ40H")


def files():
    paths = [
        "research/TIMING_PROTOCOL.md",
        "tools/timing_eval.py",
        "tools/timing_reference.py",
        "tools/timing_stream.py",
        *[f"src/tfcd/{n}.py" for n in ("duration", "timing", "timing_cli", "timing_room")],
    ]
    return {**trial.sources(), **{p: digest(source.ROOT / p) for p in paths}}


def compact(masks):
    sequence = bytearray()
    new = True
    for value in masks.tolist():
        if value == source.UNSEEN:
            new = True
        else:
            sequence.append(value + 16 * new)
            new = False
    return bytes(sequence)


def recordings(cache):
    catalog = source.source(cache)
    parts = {}
    for name in ORDER:
        masks, _ = source.read(cache, name, catalog["people"][name], verify=True)
        parts[name] = compact(masks)
    parts["electric"] = tape("electric")
    return parts


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


class Run:
    def __init__(self, parts):
        self.book = Table()
        self.position = 0
        self.mirror = ref.Mirror([ref.rows(part) for part in parts])

    def trial(self, key, codes, archive=None):
        sofar = self.book
        state = Debounce()
        score = ref.Score()
        start = 0
        pending = None
        evidence = hashlib.sha256()
        structure = []
        changes = 0
        cuts = 0
        first = None
        last = None

        def finish(end, hit):
            nonlocal pending
            ensure(pending is not None and end >= start, "missing start")
            row = Interval(pending.cue, end - start, hit)
            before = self.book
            models = alternatives(pending)
            other = self.mirror.check(row, start, before.tree, pending, models)
            score.expand(row, other)
            raw = ROW.pack(start, row.length, row.changed, *row.cue, *(p for v in models for p in v))
            evidence.update(raw)
            if archive is not None:
                archive.write(raw)
            after = before.learn(row, pending)
            ensure(
                after.tree == self.mirror.shape
                and score.n == after.metrics.at_risk - sofar.metrics.at_risk
                and score.hits == after.metrics.seen - sofar.metrics.seen
                and score.errors
                == [v - u for u, v in zip(sofar.metrics.errors, after.metrics.errors, strict=True)],
                "changed dense score or topology",
            )
            if after.added != before.added or after.retired != before.retired:
                structure.append([after.rounds, after.added, after.retired, sorted(gates(after.tree))])
            self.book = after
            pending = None

        for k, v in enumerate(codes, 1):
            clean = bool(v & 24)
            if clean:
                cuts += 1
                if pending is not None:
                    finish(k - 1, False)
            state, confirm = state.sample(v)
            if not confirm:
                continue
            mask = state.stable
            if pending is None:
                cue = Cue(mask)
            else:
                cue = pending.cue.successor(mask, k - start)
                finish(k, True)
            start = k
            changes += 1
            first = first or start
            last = start
            # All five vectors are committed to this episode before any later tick.
            pending = self.book.predict(cue)

        anchor = Timing(
            0,
            0,
            self.position + len(codes),
            self.book,
            self.position + start if pending else 0,
            pending.cue if pending else None,
        )
        checkpoint = dict(
            digest=fingerprint(anchor.pack()),
            elapsed=anchor.age,
            events=anchor.events,
            learned=anchor.table.rounds,
            score=anchor.table.metrics.pack(),
        )
        if pending:
            finish(len(codes), False)
        self.position += len(codes)
        ensure(score.rows == changes, "missing event")
        return dict(
            key=key,
            ticks=len(codes),
            markers=cuts,
            first=first,
            last=last,
            source=hashlib.sha256(codes).hexdigest(),
            prediction=evidence.hexdigest(),
            checkpoint=checkpoint,
            score=score.pack(),
            updates=len(structure),
            path=fingerprint(structure),
            added=self.book.added - sofar.added,
            retired=self.book.retired - sofar.retired,
            retained=len(gates(self.book.tree)),
            seen=self.book.rounds,
            final=fingerprint(self.book.pack()),
        )


def merge(scores):
    total = ref.Score()
    for item in scores:
        total.rows += item["rows"]
        total.n += item["n"]
        total.hits += item["hits"]
        for i, x in enumerate(item["loss"]):
            total.errors[i] += x
            for j, bin_data in enumerate(item["bins"][i]):
                for k, amount in enumerate(bin_data):
                    total.bins[i][j][k] += amount
    return total.pack()


def summary(series):
    data = {}
    for k, keys in GROUPS.items():
        group = [series[key] for key in keys]
        data[k] = dict(
            score=merge([p["score"] for p in group]),
            ticks=sum(p["ticks"] for p in group),
            added=sum(p["added"] for p in group),
            retired=sum(p["retired"] for p in group),
            wins=sum(p["score"]["loss"][-1] < p["score"]["loss"][2] for p in group),
            losses=sum(p["score"]["loss"][-1] > p["score"]["loss"][2] for p in group),
        )
    return data


def analyse(cache, out=None):
    parts = recordings(cache)
    payload = {}
    for mode, runs in (("carry", (ORDER, ("electric",))), ("fresh", [(key,) for key in parts])):
        series = {}
        for run in runs:
            if run == ("electric",) and mode == "fresh":
                # The minute series is always a single cold start.
                series["electric"] = payload["carry"]["series"]["electric"]
                continue
            runner = Run([parts[k] for k in run])
            for key in run:
                if out:
                    with (out / (mode + "-" + key + ".bin")).open("xb") as f:
                        result = runner.trial(key, parts[key], f)
                    s = result["score"]
                    print(mode, key, result["ticks"], s["rows"], s["hits"], s["n"], s["loss"], flush=True)
                else:
                    result = runner.trial(key, parts[key])
                series[key] = result
            ensure(runner.mirror.index == len(runner.mirror.events), "leftover confirmations")
        payload[mode] = dict(series=series, groups=summary(series))
    return dict(
        schema="tfcd.timing.v1",
        files=files(),
        inputs=digest(cache / "input.json"),
        electric=METER_SHA,
        models=list(MODELS),
        width=ROW.size,
        **payload,
    )


def check_score(s):
    ensure(
        0 <= s["hits"] <= min(s["rows"], s["n"]) and len(s["bins"]) == len(s["loss"]) == 5, "score shape"
    )
    for bins, loss in zip(s["bins"], s["loss"], strict=True):
        ensure(
            len(bins) == 10
            and sum(v[0] for v in bins) == s["n"]
            and sum(v[2] for v in bins) == s["hits"]
            and sum(v[3] for v in bins) == loss,
            "incomplete calibration",
        )
        for j, (n, p, y, q) in enumerate(bins):
            ensure(
                0 <= y <= n
                and n <= q <= n * 4095**2
                and n <= p <= n * 4095
                and j * n * 4096 <= 10 * p <= (j + 1) * n * 4096,
                "invalid calibration bounds",
            )


def audit(doc, cache=None, root=None, replay=False):
    ensure(
        doc["schema"] == "tfcd.timing.v1"
        and doc["files"] == files()
        and doc["electric"] == METER_SHA
        and doc["width"] == ROW.size
        and doc["models"] == list(MODELS),
        "forecast protocol",
    )
    if cache:
        ensure(digest(cache / "input.json") == doc["inputs"], "input mismatch")
    for mode in ("carry", "fresh"):
        series = doc[mode]["series"]
        ensure(
            set(series) == {*ORDER, "electric"} and doc[mode]["groups"] == summary(series),
            "missing timing group",
        )
        for group, n in zip(("development", "movement", "pamap"), source.VALID, strict=True):
            ensure(doc[mode]["groups"][group]["ticks"] == n, "incomplete wearable sequence")
        running = ref.Score().pack()
        held = 0
        for name in (*ORDER, "electric"):
            if name == "electric" or mode == "fresh":
                running = ref.Score().pack()
                held = 0
            p = series[name]
            s = p["score"]
            check_score(s)
            running = merge([running, s])
            ck = p["checkpoint"]
            held += p["added"] - p["retired"]
            opened = ck["events"] - ck["learned"]
            ensure(
                name == p["key"]
                and 0 <= p["markers"] <= p["ticks"]
                and s["n"] + s["rows"] <= p["ticks"]
                and held == p["retained"]
                and 0 <= held <= 7
                and p["added"] >= 0
                and p["retired"] >= 0
                and running["rows"] == p["seen"] == ck["events"]
                and opened in (0, 1)
                and ck["score"][0] + max(0, ck["elapsed"] - 1) == running["n"]
                and ck["score"][1] == running["hits"]
                and all(x <= y for x, y in zip(ck["score"][2], running["loss"], strict=True)),
                "invalid clock or withheld terminal",
            )
            if root and not (name == "electric" and mode == "fresh"):
                path = root / (mode + "-" + name + ".bin")
                ensure(
                    path.stat().st_size == ROW.size * s["rows"] and digest(path) == p["prediction"],
                    "changed prequential trace",
                )
    for k in ("m1", "electric"):
        ensure(doc["carry"]["series"][k] == doc["fresh"]["series"][k], "first cold case")
    if root:
        ensure(json.loads((root / "report.json").read_bytes()) == doc, "archive mismatch")
    if replay:
        ensure(cache is not None and analyse(cache) == doc, "independent replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(mode=0o700)
    report = analyse(a.cache, a.out)
    write(a.out / "report.json", report)
    audit(report, a.cache, a.out)
    print("complete", digest(a.out / "report.json"))
