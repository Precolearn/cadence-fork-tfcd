"""Paired processor package measurements, rebuilding and updating the same tables."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import host_energy as host
import paired_meter as paired
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "research/DELTA_ENERGY_PROTOCOL.md"
EVIDENCE = ROOT / "research/evidence"
INPUT = EVIDENCE / "delta-input.json"
MODE = "transfer_active"
ENGINES = ("rebuild", "incremental")
RUNS = {"table": 64, "stream": 1}


def read(path):
    return json.loads(path.read_bytes())


def binary(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def fingerprint(data):
    return hashlib.sha256(binary(data)).hexdigest()


def settings(mode):
    sources = (
        "native/pulse.c",
        "native/pulse_delta.c",
        "native/tfcd_delta.h",
        "native/tfcd_pulse.h",
        "native/signal.c",
        "tools/host_trial.py",
        "tools/natural_eval.py",
        "tools/natural_source.py",
        "tools/delta_eval.py",
        "tools/delta_energy.py",
        "src/tfcd/live.py",
        "src/tfcd/pulse.py",
        "src/tfcd/delta.py",
        "src/tfcd/field.py",
        "src/tfcd/familiar.py",
        "src/tfcd/grounding.py",
        "src/tfcd/journal.py",
    )
    return dict(
        task="tfcd.delta.energy.v1",
        clock="CLOCK_MONOTONIC_RAW",
        mode=mode,
        method=host.sha(METHOD),
        manifest=host.sha(INPUT),
        passes=RUNS[mode],
        inputs={n: host.sha(EVIDENCE / (n + ".json")) for n in ("delta", "natural", "pam-quality")},
        sources={n: host.sha(ROOT / n) for n in sources},
    )


def documents():
    return [read(EVIDENCE / (name + ".json")) for name in ("delta", "natural", "pam-quality")]


def prepare(encoded, before, quality):
    import delta_eval as delta

    from tfcd.pulse import Memory

    examples = delta.lessons(encoded, before, quality)
    plan = []
    for entry in before["modes"][MODE]["rows"]:
        p = entry["person"]
        m, stamp = delta.seed_memory(quality, p, MODE, examples)
        check(stamp.digest == entry["initial"], "different initial dictionary")
        outcomes = [(Memory.restore(m.pack()), None, next(iter(m.clips.values()))[0])]
        for _, i, k, sha in entry["questions"]:
            name = delta.ns.NAMES[k]
            stamp = delta.update(m, stamp, name, examples[p, i])
            check(stamp.digest == sha, "different lesson")
            outcomes.append((Memory.restore(m.pack()), name, m.clips[name][-1]))
        plan.append(outcomes)
    return plan


def tables(plan, name, *, verify=False):
    from tfcd.delta import Delta
    from tfcd.pulse import Search

    incremental = name == "incremental"
    output = []
    for sequence in plan:
        old = None
        for memory, word, query in sequence:
            state = Delta(memory, old, word) if incremental else Search(memory)
            if incremental and verify:
                state.crosscheck()
            output.append([state.size, state.setup_pairs, *state.find(query)])
            old = state
        old = state = None
    return output


def make_manifest():
    encoded, before, quality = documents()
    plan = prepare(encoded, before, quality)
    reference = before["modes"][MODE]
    counts = encoded["summary"][MODE]["totals"]
    expected = {}
    first = None
    for name in ENGINES:
        rows = tables(plan, name, verify=True)
        outcomes = [[r[0], *r[2:]] for r in rows]
        check(first is None or first == outcomes, "different table queries")
        first = outcomes
        key = "full" if name == "rebuild" else "incremental"
        pairs = sum(r[1] for r in rows)
        check(len(rows) == counts["tables"] and pairs == counts[key], "different build effort")
        expected[name] = dict(digest=fingerprint(rows), count=len(rows), pairs=pairs)
    active = reference["summary"]["totals"]
    return dict(
        schema="tfcd.delta.inputs.v1",
        protocol=host.sha(METHOD),
        physical_authority=False,
        dataset=quality["dataset"] if "dataset" in quality else encoded["dataset"],
        table=expected,
        stream=dict(
            count=active["joint"],
            digest=fingerprint(reference["rows"]),
            answers=active["questions"],
            seconds=active["seconds"],
        ),
    )


def analysis(doc):
    mode = doc["mode"]
    control = read(INPUT)
    checksums = set()

    def validate(name, row, elapsed):
        expected = control["table"][name] if mode == "table" else control["stream"]
        check(
            row["count"] == RUNS[mode] * expected["count"] and row["finished"] == [expected] * RUNS[mode],
            "different reindexing outputs",
        )
        check(
            all(len(bytes.fromhex(row["libraries"][n])) == 32 for n in ("pulse", "delta", "signal")),
            "executable integrity",
        )
        checksums.add(fingerprint(row["libraries"]))

    result = paired.analyse(doc, settings(mode), ENGINES, validate)
    check(len(checksums) == 1, "native libraries changed within a run")
    return result


def stream(records, folders, incremental):
    import natural_eval as ne

    return [
        ne.run(rec, folder, MODE, incremental=incremental)
        for rec, folder in zip(records, folders, strict=True)
    ]


def worker(dataset, mode):
    import host_trial
    import natural_eval as ne
    import natural_source as ns

    from tfcd.artifacts import HOME

    libs = {k: host.sha(HOME / f"libtfcd_{k}.so") for k in ("pulse", "delta", "signal")}
    encoded, before, quality = documents()
    check(host.sha(dataset) == ns.SHA, "wrong PAMAP2 archive")
    manifest = read(INPUT)
    check(make_manifest() == manifest, "input or library changed")
    with tempfile.TemporaryDirectory(prefix="tfcd-delta-", dir=Path.home()) as temp:
        folder = Path(temp)
        if mode == "stream":
            records = list(ns.read(dataset))
            check(ns.describe(records) == quality, "different raw timeline")
            for rec in records:
                who = rec.info["person"]
                h = ne.teach_start(folder / str(who), ne.donors(quality["people"], who), records)
                check(h == before["modes"][MODE]["rows"][who - 1]["initial"], "wrong start")
        else:
            plan = prepare(encoded, before, quality)
        print(json.dumps(settings(mode)), flush=True)
        for i, name in enumerate(paired.sequence(*ENGINES)):
            if mode == "stream":
                folders = [shutil.copytree(folder / str(k), folder / f"{i}-{k}") for k in ns.PEOPLE]
            clocks = host_trial.boundary(i, name)
            if mode == "table":
                results = [tables(plan, name) for _ in range(RUNS[mode])]
            else:
                results = [stream(records, folders, name == "incremental")]
            cpu = time.thread_time_ns() - clocks[2]
            host_trial.stop(clocks)
            finished = []
            for rows in results:
                if mode == "table":
                    score = dict(count=len(rows), pairs=sum(r[1] for r in rows), digest=fingerprint(rows))
                    check(score == manifest["table"][name], "wrong probe or cost")
                else:
                    check(rows == before["modes"][MODE]["rows"], "changed learning results")
                    score = dict(
                        count=sum(rec.info["joint"] for rec in records),
                        digest=fingerprint(rows),
                        answers=sum(len(r["questions"]) for r in rows),
                        seconds=sum(r.info["seconds"] for r in records),
                    )
                    check(score == manifest["stream"], "changed input sizes")
                finished.append(score)
            del results
            print(
                json.dumps(
                    dict(
                        count=sum(r["count"] for r in finished),
                        cpu_ns=cpu,
                        libraries=libs,
                        finished=finished,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest").add_argument("target", type=Path)
    work = sub.add_parser("worker")
    work.add_argument("dataset", type=Path)
    work.add_argument("mode", choices=RUNS)
    meter = sub.add_parser("measure")
    meter.add_argument("mode", choices=RUNS)
    meter.add_argument("path", type=Path)
    meter.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cmd == "manifest":
        data = make_manifest()
        with args.target.open("xb") as f:
            f.write(binary(data) + b"\n")
    elif args.cmd == "worker":
        worker(args.dataset, args.mode)
    else:
        paired.collect(args.path, args.mode, args.command, settings(args.mode), ENGINES, analysis)
