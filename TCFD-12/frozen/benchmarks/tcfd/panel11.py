"""Frozen TCFD 11 assessment, with matched memory and host controls.

Each arm has its own growing cold-task memory. Before/after old-task probes
and each transfer run on separate copies of initial/end-cold databases. No
probe or transfer writes are replayed into any subsequent task. tcfd11_host
starts with the same bytes as tcfd11, tcfd11_empty always starts empty. Every
chat is fresh, including its files. Only the ordinary prompt is presented.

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
from benchmarks.tcfd import meter, panel08, panel09, panel10, weights08
from cadence.receipts import Receipt, canonical_json, source_manifest

MODES = (*panel10.MODES, "tcfd11")
RECHECK = ("tools", "tcfd11")
EMPTY = "tcfd11_empty"
HOST = "tcfd11_host"
PHASES = panel10.PHASES
DATABASES = {
    "tcfd09": "experience.sqlite3",
    **{k: "skills.sqlite3" for k in ("tcfd10", "tcfd11", EMPTY, HOST)},
}
CASES = Path(__file__).with_name("holdout11.json")
PIN = "b3467aec9feed322987fbc6a019901c3fdbee4520ca4fca391f3b110e953128e"
KIND = "tcfd-panel11-v1"
LOG, RESULT = panel09.LOG, panel09.RESULT
PURE_LIMIT = panel10.PURE_LIMIT
BUDGET = 2


def sources():
    paths = [
        Path(__file__).with_name(f"{n}.py")
        for n in ("agent11", "bundle11", "compose11", "native11", "panel11")
    ]
    return panel10.sources() + [(f"benchmarks/tcfd/{p.name}", p) for p in paths + [CASES]]


def _dataset():
    raw = CASES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unknown holdout data")
    return json.loads(raw)


def _arms(phase, modes=MODES):
    return modes + (EMPTY, HOST) if phase == "transfer" else modes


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
        arms = _arms(phase, modes)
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


def _winner(reply, name):
    """Require an explicit decision, not merely both names in the arithmetic."""
    text = re.sub(r"[\s「」『』《》\"*]", "", panel09._normalize(reply))
    label = re.escape(panel09._normalize(name))
    marker = (
        r"(?<!不)(?:較便宜|更便宜|最便宜|較省|更省|最省|較低|更低|最低|較划算|勝出"
        r"|較便宜者|便宜方|較低價|勝者|應選|推薦|選擇|選)"
    )
    return bool(
        re.search(rf"{marker}(?:的|者|的是|的為)?[為是:]?[:]?{label}", text)
        or re.search(
            rf"(?<!比){label}(?:的)?(?:價格|總價|總額|成本|金額)?[,，]?(?:最|更|較)(?:低|便宜|省|划算)",
            text,
        )
        or re.fullmatch(rf"{label}[,，:、。]?(?:共|合計|總價|為)?[0-9,.]+元?[。.]?", text)
    )


def score(task, row, initial):
    item = panel10.score(task, row, initial)
    name = task.get("winner")
    if name and not _winner(row["response"]["reply"], name):
        item["reasons"].append("winner")
        item["passed"] = False
    return item


def _pre(memory, arm):
    return memory.get("tcfd11" if arm == HOST else arm)


def _novel(event, seen):
    # Stronger than counting an agent's own "composed" marker. The full
    # signature must not have occurred even on an unsuccessful cold attempt.
    return (
        all(event.get(k) is True for k in ("composed", "known", "hit"))
        and event.get("exact") is False
        and len(set(event.get("fragments", []))) >= 2
        and bool(event.get("signature"))
        and event["signature"] not in seen
    )


def _stats(rows, seen):
    """Events count at most once per task. The denominator includes all tasks."""
    stats = panel09._stats(rows)
    flags = ("composed", "router", "hit", "known", "exact", "risk")
    events = [
        [event for event in row["response"]["trace"] if event.get("tool") == "compose"]
        for row in rows
    ]
    stats["compose_tasks"] = sum(bool(group) for group in events)
    for key in flags:
        count = sum(any(event.get(key) is True for event in group) for group in events)
        stats[key] = count
        stats[key + "_rate"] = count / len(rows) if rows else None
    passed = [
        row
        for row, group in zip(rows, events, strict=True)
        if row["score"]["passed"] and any(e.get("composed") is True for e in group)
    ]
    stats["composed_successes"] = len(passed)
    stats["composed_zero_call_successes"] = sum(not row["calls"] for row in passed)
    stats["zero_call_successes"] = sum(r["score"]["passed"] and not r["calls"] for r in rows)
    if rows and rows[0]["phase"] == "transfer":
        novel = [
            row
            for row, group in zip(rows, events, strict=True)
            if row["score"]["passed"] and any(_novel(e, seen) for e in group)
        ]
        stats["novel_composed_successes"] = len(novel)
        stats["novel_composed_zero_call_successes"] = sum(not row["calls"] for row in novel)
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
            memory_in=_pre(memory, arm),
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
        if arm in ("tcfd11", "tools", EMPTY, HOST) and len(row["calls"]) > BUDGET:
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
    seen = {
        event["signature"]
        for row in rows
        if row["phase"] == "cold"
        for event in row["response"]["trace"]
        if event.get("tool") == "compose" and event.get("signature")
    }
    summary = {}
    for phase in PHASES:
        summary[phase] = {}
        for arm in _arms(phase, modes):
            group = [r for r in rows if r["phase"] == phase and r["mode"] == arm]
            summary[phase][arm] = _stats(group, seen)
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
    if arm in (*RECHECK, EMPTY, HOST):
        from benchmarks.tcfd.agent11 import Agent11

        return Agent11(
            model,
            root,
            mode={HOST: "host", "tools": "tools"}.get(arm, "tcfd11"),
            seed=seed,
            online=False,
            search=search,
            max_calls=BUDGET,
        )
    return panel10._session(model, root, arm, seed, search)


def _task(data, phase, task, lm, arm, seed, memory, supplement):
    from benchmarks.tcfd.tools09 import Tools

    pre = _pre(memory, arm)

    def search(query):
        return [dict(r) for r in data["web"].get(query.strip().casefold(), [])]

    with tempfile.TemporaryDirectory(prefix="tcfd11-") as directory:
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
        for name in set(DATABASES.values()):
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
    from benchmarks.tcfd.native11 import Router

    panel09._bootstrap(seed)
    Router(seed)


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
