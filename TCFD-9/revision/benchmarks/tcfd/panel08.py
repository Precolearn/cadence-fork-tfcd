"""Paired dialogue panel. Verify recorded answers and costs without replaying Qwen.

Each mode starts each dialogue after a cache reset. The measured interval is
one respond() call, including all internal attempts and tool executions. Count
failures in the cost numerator. Energy measures the whole CPU package and can
include other work. A missing interval invalidates the corresponding total.
"""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

from benchmarks import provenance
from benchmarks.tcfd import meter, score08, weights08
from cadence.receipts import Receipt, canonical_json, source_manifest

MODES = ("pure", "tools", "hybrid")
KIND = "tcfd-panel08-v1"
LOG = "dialogues.jsonl"
RESULT = "summary.json"


def sources():
    from benchmarks.tcfd import panel07

    names = (
        "drift tracker tracker05 tracker07 chat07 agent08 plan08 model08 evidence08 "
        "native08 weights08 score08 panel08"
    )
    files = [f"{name}.py" for name in names.split()]
    files.extend((score08.CASES.name, "demo08/checks.json", "demo07/simulation/simulation.json"))
    return panel07.sources() + [
        (f"benchmarks/tcfd/{name}", Path(__file__).parent / name) for name in files
    ]


def order(cases):
    for index in range(len(cases)):
        pos = index % len(MODES)
        for mode in MODES[pos:] + MODES[:pos]:
            yield index, mode


def _natural(*values):
    if any(type(n) is not int or n < 0 for n in values):
        raise ValueError("expected nonnegative integer counts or timings")


def _timed(fn, *args, **kwargs):
    elapsed, cpu = time.monotonic_ns(), time.process_time_ns()
    result = fn(*args, **kwargs)
    cpu = time.process_time_ns() - cpu
    return result, dict(elapsed_ns=time.monotonic_ns() - elapsed, cpu_ns=cpu)


def _stats(rows, scores):
    turns = [turn for row in rows for turn in row["turns"]]
    flags = [t["passed"] for dialogue in scores["traces"] for t in dialogue]
    intervals = [(t["start"], t["stop"], int(ok)) for t, ok in zip(turns, flags, strict=True)]
    costs = meter.pool(intervals)
    n = costs["successes"]
    if [n, len(turns)] != scores["summary"]["turns"]:
        raise ValueError("scorer and success denominator disagree")
    elapsed = [turn["elapsed_ns"] for turn in turns]
    cpu = sum(turn["cpu_ns"] for turn in turns)
    usage = [t["response"]["usage"] for t in turns]
    return dict(
        **costs,
        intervals=len(turns),
        measured_intervals=sum(meter.interval(a, b) is not None for a, b, _ in intervals),
        input_tokens=sum(u["input"] for u in usage),
        output_tokens=sum(u["output"] for u in usage),
        elapsed_ms=sum(elapsed) / 1e6,
        cpu_ms=cpu / 1e6,
        median_ms=statistics.median(elapsed) / 1e6,
        p95_ms=sorted(elapsed)[(95 * len(elapsed) - 1) // 100] / 1e6,
        elapsed_ms_per_success=sum(elapsed) / (1e6 * n) if n else None,
        cpu_ms_per_success=cpu / (1e6 * n) if n else None,
        init_elapsed_ms=sum(r["init"]["elapsed_ns"] for r in rows) / 1e6,
        init_cpu_ms=sum(r["init"]["cpu_ns"] for r in rows) / 1e6,
    )


def panel(rows, seed, *, require_energy=False):
    cases = score08.cases()
    _natural(seed)
    intervals = []
    for row, (index, mode) in zip(rows, order(cases), strict=True):
        _natural(row["case"], row["seed"], row["init"]["elapsed_ns"], row["init"]["cpu_ns"])
        if (row["case"], row["mode"], row["seed"]) != (index, mode, seed):
            raise ValueError("unexpected seed, order or mode")
        for t, prompt in zip(row["turns"], cases[index], strict=True):
            start, stop, out = t["start"], t["stop"], t["response"]
            _natural(
                t["cpu_ns"],
                t["elapsed_ns"],
                start["monotonic_ns"],
                stop["monotonic_ns"],
                out["usage"]["input"],
                out["usage"]["output"],
            )
            if (
                t["prompt"] != prompt
                or t["elapsed_ns"] > stop["monotonic_ns"] - start["monotonic_ns"]
                or (intervals and intervals[-1][1]["monotonic_ns"] > start["monotonic_ns"])
                or not isinstance(out["trace"], list)
                or not isinstance(out["reply"], str)
                or not isinstance(out["status"], str)
            ):
                raise ValueError("invalid dialogue or timing")
            intervals.append((start, stop, 0))
    if require_energy and meter.pool(intervals)["package_joules"] is None:
        raise ValueError("incomplete energy panel")
    result = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        outputs = [[t["response"] for t in r["turns"]] for r in group]
        scores = score08.score(outputs, pure=mode == "pure")
        result[mode] = dict(**scores, stats=_stats(group, scores))
    return result


def _recompute(log, seed, require_energy):
    raw = log.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if raw != "".join(canonical_json(row) + "\n" for row in rows).encode():
        raise ValueError("invalid dialogue log encoding")
    return dict(
        dialogues_sha256=hashlib.sha256(raw).hexdigest(),
        summary=panel(rows, seed, require_energy=require_energy),
    )


def verify(out: Path, seed=None, *, require_energy=False):
    def check(body):
        _natural(body["seed"], body["load"]["elapsed_ns"], body["load"]["cpu_ns"])
        if seed is not None and seed != body["seed"]:
            return "seed mismatch"
        if body["model"]["digest"] != weights08.SHA256 or not body["model"]["name"]:
            return "model identity mismatch"
        if type(body["require_energy"]) is not bool or not body["execution"]["python"]:
            return "invalid execution metadata"
        expected = _recompute(out / LOG, body["seed"], require_energy or body["require_energy"])
        if any(canonical_json(body[k]) != canonical_json(v) for k, v in expected.items()):
            return "dialogue digest, scores or costs disagree"
        return None

    ok, message = Receipt.verify(out / RESULT, sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    receipt = Receipt.read(out / RESULT)
    if receipt.kind != KIND:
        raise ValueError("wrong receipt kind")
    return receipt.body


def run(out: Path, seed=21, *, model=None, require_energy=False):
    _natural(seed)
    if (out / RESULT).exists() or (out / LOG).exists():
        raise FileExistsError("need a fresh output directory")
    if require_energy:
        start = meter.sample()
        time.sleep(0.25)
        if meter.interval(start, meter.sample()) is None:
            raise RuntimeError("no advancing Linux RAPL CPU package readings")

    files = sources()
    initial = source_manifest(files)
    from benchmarks.tcfd.agent08 import Agent, load_model

    lm, load = _timed(load_model, model)
    if lm is None or lm.digest != weights08.SHA256:
        raise ValueError("expected the pinned local Qwen3-0.6B GGUF")
    execution = provenance.environment()
    for package in ("llama-cpp-python", "opencc", "opencc-python-reimplemented"):
        try:
            execution["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    cases = score08.cases()
    out.mkdir(exist_ok=True, parents=True)
    with (out / LOG).open("x", encoding="utf-8", newline="\n") as log:
        for index, mode in order(cases):
            lm.clear_cache()
            agent, init = _timed(Agent, lm, mode=mode, seed=seed)
            turns = []
            for text in cases[index]:
                start = meter.sample()
                response, timing = _timed(agent.respond, text)
                stop = meter.sample()
                # Freeze mutable session traces before the next turn can reuse them.
                snapshot = json.loads(canonical_json(response))
                turns.append(dict(prompt=text, response=snapshot, start=start, stop=stop, **timing))
                if require_energy and meter.interval(start, stop) is None:
                    raise RuntimeError(f"invalid energy interval at case {index} mode {mode}")
            row = dict(case=index, mode=mode, seed=seed, init=init, turns=turns)
            log.write(canonical_json(row) + "\n")
            log.flush()
            print(index + 1, mode, len(turns), flush=True)
    body = dict(
        execution=execution,
        seed=seed,
        require_energy=require_energy,
        model=dict(name=lm.name, digest=lm.digest),
        load=load,
        **_recompute(out / LOG, seed, require_energy),
    )
    receipt = Receipt.build(KIND, body, files)
    if receipt.source != initial:
        raise RuntimeError("benchmark changed during execution")
    receipt.write(out / RESULT)
    return verify(out, seed, require_energy=require_energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--require-energy", action="store_true")
    parser.add_argument(
        "--fresh", action="store_true", help="Use the second, independent dialogue set"
    )
    args = parser.parse_args()
    if args.fresh:
        # Select only within this CLI process. Source binding includes the question set.
        score08.CASES = Path(__file__).with_name("fresh08.json")
        score08.PINS[score08.CASES] = (
            "a4b2c382c489cf82eff3dc9731dffe4350ef92d13c58b5d9430bc8fe7c42ae68"
        )
    if args.verify is not None:
        if args.model is not None:
            parser.error("verification uses saved answers and does not load a model")
        body = verify(args.verify, args.seed, require_energy=args.require_energy)
    else:
        seed = args.seed if args.seed is not None else 21
        body = run(args.out, seed, model=args.model, require_energy=args.require_energy)
    for mode in MODES:
        entry = body["summary"][mode]
        print(mode, entry["summary"], entry["stats"])


if __name__ == "__main__":
    main()
