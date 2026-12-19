"""Five-way TCFD 12 assessment with independently scored semantic operators.

Holdout operation labels are used only after response completion. Wrong,
skipped and unaligned stages never earn credit. Untrained, shuffled and raw
proposal comparisons are conditional on actual decisions, not reruns of
the task under alternate policies.

Each arm learns on its own cold sequence. Each transfer and post probe
starts on a fresh copy of that arm's end-cold database. The fixed and 11
arms use the same execution interface with independently tracked memory.
Probe writes and conversation state never flow into another trial.

As in panel09, charge session initialization and every response attempt, including
tools, retries, memory updates, failures and refusals. Fixture copying, scoring,
model load and shared acquisition are outside these intervals. Package energy
includes other work. Require complete readings before publishing group joules.
"""

import argparse
import hashlib
import importlib.metadata
import json
import re
import tempfile
import time
from pathlib import Path

from benchmarks import provenance
from benchmarks.tcfd import meter, panel08, panel09, panel10, panel11, weights08
from cadence.receipts import Receipt, canonical_json, source_manifest

MODES = ("pure", "tools", "fixed", "tcfd11", "tcfd12")
RECHECK = ("tools", "tcfd12")
PHASES = panel11.PHASES
DATABASES = {k: "skills.sqlite3" for k in ("fixed", "tcfd11", "tcfd12")}
OPS = ("ADD", "SUB", "MUL", "DIV", "MIN", "MAX")
CASES = Path(__file__).with_name("holdout12.json")
PIN = "1b09927a58625f0986ef5d449e36dcc9f8ce436eaddae5011d8cc76711a4a267"
KIND = "tcfd-panel12-v1"
LOG, RESULT = panel09.LOG, panel09.RESULT
PURE_LIMIT = panel11.PURE_LIMIT
BUDGET = 3


def sources():
    paths = [Path(__file__).with_name(f"{n}.py") for n in ("agent12", "semantic12", "panel12")]
    return panel11.sources() + [(f"benchmarks/tcfd/{p.name}", p) for p in paths + [CASES]]


def _dataset():
    raw = CASES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unknown holdout data")
    return json.loads(raw)


def order(tasks, modes=MODES):
    ids = {t["id"] for t in tasks}
    cold = {t["id"] for t in tasks if t["phase"] == "cold"}
    if (
        not all(ids)
        or len(ids) != len(tasks)
        or {t["phase"] for t in tasks} != {"old", "cold", "transfer"}
    ):
        raise ValueError("invalid task identifiers or phases")
    i = 0
    for phase in PHASES:
        source = "old" if phase in ("pre", "post") else phase
        arms = modes
        for task in tasks:
            if task["phase"] != source:
                continue
            parent = task.get("transfer")
            if (phase == "transfer" and parent not in cold) or (
                phase != "transfer" and parent is not None
            ):
                raise ValueError("invalid transfer link")
            parents = task.get("parents") or []
            if parents and (
                parent != parents[0]
                or len(parents) != len(set(parents))
                or not set(parents) <= cold
            ):
                raise ValueError("invalid source tasks")
            shift = i % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                yield phase, task, arm
            i += 1


def score(task, row, initial):
    item = panel11.score(task, row, initial)
    if task.get("refuse") and re.search(r"\d", row["response"]["reply"]):
        if "no_refusal" not in item["reasons"]:
            item["reasons"].append("no_refusal")
        item["passed"] = False
        item["numeric_claim"] = item["numeric_mismatch"] = True
    return item


def _stages(row):
    return [e for e in row["response"]["trace"] if e.get("tool") == "semantic"]


def _stats(rows, tasks):
    stats = panel09._stats(rows)
    stats.update(
        dict.fromkeys(
            (
                "semantic_tasks",
                "expected_ops",
                "executed_ops",
                "correct_ops",
                "native_ops",
                "native_correct",
                "native_only_successes",
                "fallback_ops",
                "zero_call_successes",
                "complete_sequences",
            ),
            0,
        )
    )
    controls = {k: [0, 0] for k in ("proposed", "untrained", "shuffled")}
    by_op = {k: [0, 0] for k in OPS}
    for row in rows:
        expected = tasks[row["id"]].get("ops") or []
        events = _stages(row)
        stats["semantic_tasks"] += int(bool(events))
        stats["expected_ops"] += len(expected)
        stats["executed_ops"] += len(events)
        stats["zero_call_successes"] += int(row["score"]["passed"] and not row["calls"])
        for ref in expected:
            by_op[ref][1] += 1
        for i, event in enumerate(events):
            if event.get("op") not in OPS or any(
                type(event.get(k)) is not bool for k in ("native", "fallback")
            ):
                raise ValueError("invalid semantic decision")
            stats["native_ops"] += int(event["native"])
            stats["fallback_ops"] += int(event["fallback"])
            if i >= len(expected):
                continue
            ref = expected[i]
            correct = event["op"] == ref
            stats["correct_ops"] += int(correct)
            stats["native_correct"] += int(correct and event["native"])
            by_op[ref][0] += int(correct)
            for key, pair in controls.items():
                prediction = event.get(key)
                if prediction in (None, ""):
                    continue
                if prediction not in OPS:
                    raise ValueError("invalid operator control")
                pair[0] += int(prediction == ref)
                pair[1] += 1
        complete = bool(expected) and expected == [e["op"] for e in events]
        stats["complete_sequences"] += int(complete)
        stats["native_only_successes"] += int(
            complete
            and all(e["native"] and not e["fallback"] for e in events)
            and not row["calls"]
            and row["score"]["passed"]
        )
    stats.update({k + "_accuracy": v for k, v in controls.items()})
    stats["by_op"] = by_op
    return stats


def panel(data, rows, seed, *, require_energy=False, modes=MODES):
    panel08._natural(seed)
    memory = {}
    intervals = []
    pre = {arm: {} for arm in modes}
    retention = {arm: [0, 0] for arm in modes}
    for row, (phase, task, arm) in zip(rows, order(data["tasks"], modes), strict=True):
        expected = dict(
            id=task["id"],
            phase=phase,
            mode=arm,
            seed=seed,
            prompt=task["prompt"],
            family=task["family"],
            transfer=task.get("transfer"),
            memory_in=memory.get(arm),
            parents=task.get("parents") or [],
        )
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("invalid order, task or memory continuation")
        out = row["memory_out"]
        if out is not None and (arm not in DATABASES or not re.fullmatch("[0-9a-f]{64}", out)):
            raise ValueError("invalid database record")
        if phase == "cold" and arm in DATABASES:
            memory[arm] = out
        start, stop = row["start"], row["stop"]
        panel08._natural(
            row["seed"],
            row["cpu_ns"],
            row["elapsed_ns"],
            start["monotonic_ns"],
            stop["monotonic_ns"],
        )
        if row["elapsed_ns"] > stop["monotonic_ns"] - start["monotonic_ns"] or (
            intervals and intervals[-1][1]["monotonic_ns"] > start["monotonic_ns"]
        ):
            raise ValueError("nonsequential interval")
        intervals.append((start, stop, 0))
        for call in row["calls"]:
            panel08._natural(call["input"], call["output"])
            if type(call["completed"]) is not bool:
                raise ValueError("invalid call")
        if arm == "pure" and len(row["calls"]) != 1:
            raise ValueError("pure model must be invoked once")
        if arm in RECHECK and len(row["calls"]) > BUDGET:
            raise ValueError("exceeded model budget")
        answer = row["response"]
        if not isinstance(answer["reply"], str) or not isinstance(answer["trace"], list):
            raise ValueError("invalid response")
        if canonical_json(row["score"]) != canonical_json(score(task, row, data["files"])):
            raise ValueError("invalid score")
        if phase == "pre":
            pre[arm][task["id"]] = row["score"]["passed"]
        if phase == "post" and pre[arm][task["id"]]:
            retention[arm][0] += int(row["score"]["passed"])
            retention[arm][1] += 1
    if require_energy and meter.pool(intervals)["package_joules"] is None:
        raise ValueError("incomplete energy panel")
    tasks = {task["id"]: task for task in data["tasks"]}
    matched = {}
    summary = {}
    for phase in PHASES:
        summary[phase] = {}
        for arm in modes:
            group = [r for r in rows if r["phase"] == phase and r["mode"] == arm]
            summary[phase][arm] = _stats(group, tasks)
        if "fixed" in modes and "tcfd11" in modes:
            grouped = [
                [r["memory_in"] for r in rows if r["phase"] == phase and r["mode"] == mode]
                for mode in ("fixed", "tcfd11")
            ]
            matched[phase] = [sum(a == b for a, b in zip(*grouped, strict=True)), len(grouped[0])]
    summary["matched_memory"] = matched
    summary["retention"] = retention
    return summary


def _recompute(out, seed, require_energy, modes):
    raw = (out / LOG).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if raw != "".join(canonical_json(r) + "\n" for r in rows).encode():
        raise ValueError("invalid task encoding")
    return dict(
        tasks_sha256=hashlib.sha256(raw).hexdigest(),
        summary=panel(_dataset(), rows, seed, require_energy=require_energy, modes=modes),
    )


def verify(out, seed=None, *, require_energy=False):
    def check(body):
        if seed is not None and body["seed"] != seed:
            return "seed mismatch"
        if (
            body["model"]["digest"] != weights08.SHA256
            or body["pure_limit"] != PURE_LIMIT
            or body["budget"] != BUDGET
        ):
            return "wrong model or generation limit"
        if type(body["require_energy"]) is not bool or not body["execution"]["python"]:
            return "invalid metadata"
        for cost in (body["load"], body["acquisition"]):
            panel08._natural(cost["elapsed_ns"], cost["cpu_ns"])
        modes = tuple(body["modes"])
        if modes not in (MODES, RECHECK):
            return "invalid panel membership"
        expected = _recompute(out, body["seed"], require_energy or body["require_energy"], modes)
        if any(canonical_json(body[k]) != canonical_json(v) for k, v in expected.items()):
            return "tasks, scores or costs disagree"
        return None

    ok, message = Receipt.verify(out / RESULT, sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    receipt = Receipt.read(out / RESULT)
    if receipt.kind != KIND:
        raise ValueError("wrong receipt kind")
    return receipt.body


def _session(model, root, arm, seed, search):
    if arm in RECHECK:
        from benchmarks.tcfd.agent12 import Agent12

        return Agent12(
            model, root, mode=arm, seed=seed, online=False, search=search, max_calls=BUDGET
        )
    mode = panel11.HOST if arm == "fixed" else arm
    return panel11._session(model, root, mode, seed, search)


def _task(data, phase, task, lm, arm, seed, memory, supplement):
    from benchmarks.tcfd.tools09 import Tools

    pre = memory.get(arm)

    def search(query):
        return [dict(r) for r in data["web"].get(query.strip().casefold(), [])]

    with tempfile.TemporaryDirectory(prefix="tcfd12-") as directory:
        root = Path(directory)
        for folder in ("docs", "files"):
            (root / folder).mkdir(mode=0o700)
            for name, text in data[folder].items():
                (root / folder / panel09._leaf(name)).write_text(text, encoding="utf-8")
        if pre is not None:
            db = root / DATABASES[arm]
            db.write_bytes(pre)
            db.chmod(0o600)
        lm.clear_cache()
        counted = panel10.Pure(lm, supplement) if arm == "pure" else panel09.Counted(lm)
        prompt = task["prompt"]

        def execute():
            return _session(counted, root, arm, seed, search).respond(prompt)

        start = meter.sample()
        output, timing = panel08._timed(execute)
        stop = meter.sample()
        tools = Tools(root)
        files = {name: tools.read(name) for name in tools.listing()}
        post = None
        for name in set(panel11.DATABASES.values()):
            db = root / name
            if db.exists():
                if name != DATABASES.get(arm):
                    raise ValueError("unintended persistence")
                wal = root / (name + "-wal")
                if wal.exists() and wal.stat().st_size:
                    raise RuntimeError("uncheckpointed memory database")
                post = db.read_bytes()
        if phase == "cold" and arm in DATABASES:
            memory[arm] = post
        row = dict(
            id=task["id"],
            phase=phase,
            mode=arm,
            seed=seed,
            prompt=prompt,
            transfer=task.get("transfer"),
            family=task["family"],
            parents=task.get("parents") or [],
            memory_in=panel10._sha(pre),
            memory_out=panel10._sha(post),
            response=output,
            calls=counted.calls,
            files=files,
            start=start,
            stop=stop,
            **timing,
        )
        row["score"] = score(task, row, data["files"])
        return row


def _bootstrap(seed):
    from benchmarks.tcfd.semantic12 import Semantic

    panel11._bootstrap(seed)
    # The controls train lazily. Charge them to acquisition on a fixed,
    # unrelated phrase before any trial. No data or predictions are retained.
    model = Semantic(seed)
    model.predict_shuffled("合計")
    model.predict_untrained("合計")


def run(out: Path, seed=21, *, model=None, require_energy=False, tools_only=False):
    modes = RECHECK if tools_only else MODES
    from benchmarks.tcfd.model08 import load_model

    panel08._natural(seed)
    if (out / RESULT).exists() or (out / LOG).exists():
        raise FileExistsError("need a fresh output directory")
    if require_energy:
        start = meter.sample()
        time.sleep(0.25)
        if meter.interval(start, meter.sample()) is None:
            raise RuntimeError("no advancing Linux RAPL CPU package readings")
    files = sources()
    initial = source_manifest(files)
    data = _dataset()
    supplement = "\n其他唯一可用的參考資料如下。你不能實際建立檔案。\n" + json.dumps(
        {k: data[k] for k in ("docs", "files", "web")},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    lm, load = panel08._timed(load_model, model)
    if lm is None or lm.digest != weights08.SHA256:
        raise ValueError("expected the pinned local Qwen3-0.6B GGUF")
    _, acquisition = panel08._timed(_bootstrap, seed)
    execution = provenance.environment()
    for package in ("llama-cpp-python", "opencc", "opencc-python-reimplemented"):
        try:
            execution["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    out.mkdir(exist_ok=True, parents=True)
    memory = {}
    with (out / LOG).open("x", encoding="utf-8", newline="\n") as log:
        for phase, task, arm in order(data["tasks"], modes):
            row = _task(data, phase, task, lm, arm, seed, memory, supplement)
            log.write(canonical_json(row) + "\n")
            log.flush()
            print(
                phase,
                task["id"],
                arm,
                len(row["calls"]),
                row["score"]["passed"],
                flush=True,
            )
            if require_energy and meter.interval(row["start"], row["stop"]) is None:
                raise RuntimeError("invalid energy interval")
    body = dict(
        seed=seed,
        model=dict(name=lm.name, digest=lm.digest),
        execution=execution,
        pure_limit=PURE_LIMIT,
        budget=BUDGET,
        load=load,
        acquisition=acquisition,
        require_energy=require_energy,
        modes=list(modes),
        **_recompute(out, seed, require_energy, modes),
    )
    receipt = Receipt.build(KIND, body, files)
    if receipt.source != initial:
        raise RuntimeError("panel source changed during measurement")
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
    parser.add_argument("--tools-only", action="store_true", help="Recheck revised agents only")
    args = parser.parse_args()
    if args.verify:
        if args.model or args.tools_only:
            parser.error("verification uses recorded arms and does not load a model")
        body = verify(args.verify, args.seed, require_energy=args.require_energy)
    else:
        seed = 21 if args.seed is None else args.seed
        body = run(
            args.out,
            seed,
            model=args.model,
            require_energy=args.require_energy,
            tools_only=args.tools_only,
        )
    print(json.dumps(body["summary"], indent=2))


if __name__ == "__main__":
    main()
