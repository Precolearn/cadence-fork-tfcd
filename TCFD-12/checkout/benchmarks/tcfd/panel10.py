"""Frozen TCFD 10 five-way panel with isolated probes and observable file effects.

Start new chats with clean files on every task. Carry only each arm's own
database between unfamiliar tasks and through the transfer sequence. Probe old
tasks independently on copies of the initial and final state. A sixth transfer
arm starts blank on every trial. Never pass labels or reference answers to agents.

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
from benchmarks.tcfd import meter, panel08, panel09, weights08
from cadence.receipts import Receipt, canonical_json, source_manifest

MODES = ("pure", "tools", "tcfd08", "tcfd09", "tcfd10")
CONTROL = "tcfd10_empty"
PHASES = ("pre", "cold", "transfer", "post")
DATABASES = {"tcfd09": "experience.sqlite3", "tcfd10": "skills.sqlite3", CONTROL: "skills.sqlite3"}
CASES = Path(__file__).with_name("holdout10.json")
PIN = "46cb1fb7a0a95fbbec751633bfac63026701513f0900d55e180df7774f7f4f12"
KIND = "tcfd-panel10-v1"
LOG, RESULT = panel09.LOG, panel09.RESULT
PURE_LIMIT = 72


def sources():
    paths = [
        Path(__file__).with_name(f"{n}.py") for n in ("agent10", "graph10", "skills10", "panel10")
    ]
    return panel09.sources() + [(f"benchmarks/tcfd/{p.name}", p) for p in paths + [CASES]]


def _dataset():
    raw = CASES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unknown holdout data")
    return json.loads(raw)


def _arms(phase, modes=MODES):
    return modes + (CONTROL,) if phase == "transfer" else modes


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
            shift = i % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                yield phase, task, arm
            i += 1


def _amounts(text):
    """Remove source references before testing the final visible scalar."""
    text = panel09._normalize(text)
    text = re.sub(r"第\s*\d+\s*行|(?:[\w./-]+\.(?:txt|md))(?:[:#]\d+)?", " ", text)
    return list(panel09._numbers(text))


def score(task, row, initial):
    # Retain 09's text, refusal, status and filesystem checks. A numeric value
    # repeated as an operand or a price cannot by itself satisfy a total.
    item = panel09.score(task, row, initial)
    target = task.get("number")
    if target is None:
        return item
    percent = task["expected"].endswith("%")
    numbers = _amounts(row["response"]["reply"])

    def wrong(values):
        return bool(values) and abs(values[-1][0] - target) > 0.00500000001

    def match(values):
        return bool(values) and values[-1][1] == percent and not wrong(values)

    reasons = item["reasons"]
    if not match(numbers) and "result" not in reasons:
        reasons.append("result")
    name = task.get("save")
    if (
        name
        and not match(_amounts(row["files"].get(name, "")))
        and "missing_or_wrong_file" not in reasons
    ):
        reasons.append("missing_or_wrong_file")
    item.update(passed=not reasons, numeric_claim=bool(numbers), numeric_mismatch=wrong(numbers))
    return item


def _kept(phase, arm):
    return arm in MODES and arm in DATABASES and phase in ("cold", "transfer")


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
        )
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("invalid order, task or memory continuation")
        out = row["memory_out"]
        if out is not None and (arm not in DATABASES or not re.fullmatch("[0-9a-f]{64}", out)):
            raise ValueError("invalid database record")
        if _kept(phase, arm):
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
    summary = {}
    for phase in PHASES:
        summary[phase] = {}
        for arm in _arms(phase, modes):
            group = [r for r in rows if r["phase"] == phase and r["mode"] == arm]
            summary[phase][arm] = panel09._stats(group)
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
        if body["model"]["digest"] != weights08.SHA256 or body["pure_limit"] != PURE_LIMIT:
            return "wrong model or generation limit"
        if type(body["require_energy"]) is not bool or not body["execution"]["python"]:
            return "invalid metadata"
        for cost in (body["load"], body["acquisition"]):
            panel08._natural(cost["elapsed_ns"], cost["cpu_ns"])
        modes = tuple(body["modes"])
        if modes not in (MODES, ("tools", "tcfd10")):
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


class Pure(panel09.Counted):
    def generate(self, system, history, text, limit, **kwargs):
        return super().generate(system, history, text, min(limit, PURE_LIMIT), **kwargs)


def _session(model, root, arm, seed, search):
    if arm in ("tools", "tcfd10", CONTROL):
        from benchmarks.tcfd.agent10 import Agent10

        return Agent10(
            model,
            root,
            mode="tools" if arm == "tools" else "tcfd10",
            seed=seed,
            online=False,
            search=search,
        )
    return panel09._session(model, root, arm, seed, search)


def _sha(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def _task(data, phase, task, lm, arm, seed, memory, supplement):
    from benchmarks.tcfd.tools09 import Tools

    pre = memory.get(arm)

    def search(query):
        return [dict(r) for r in data["web"].get(query.strip().casefold(), [])]

    with tempfile.TemporaryDirectory(prefix="tcfd10-") as directory:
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
        counted = Pure(lm, supplement) if arm == "pure" else panel09.Counted(lm)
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
        if _kept(phase, arm):
            memory[arm] = post
        row = dict(
            id=task["id"],
            phase=phase,
            mode=arm,
            seed=seed,
            prompt=prompt,
            transfer=task.get("transfer"),
            family=task["family"],
            memory_in=_sha(pre),
            memory_out=_sha(post),
            response=output,
            calls=counted.calls,
            files=files,
            start=start,
            stop=stop,
            **timing,
        )
        row["score"] = score(task, row, data["files"])
        return row


def run(out: Path, seed=21, *, model=None, require_energy=False, tools_only=False):
    modes = ("tools", "tcfd10") if tools_only else MODES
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
        {k: data[k] for k in ("docs", "files", "web")}, ensure_ascii=False, separators=(",", ":")
    )
    lm, load = panel08._timed(load_model, model)
    if lm is None or lm.digest != weights08.SHA256:
        raise ValueError("expected the pinned local Qwen3-0.6B GGUF")
    _, acquisition = panel08._timed(panel09._bootstrap, seed)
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
            print(phase, task["id"], arm, len(row["calls"]), row["score"]["passed"], flush=True)
            if require_energy and meter.interval(row["start"], row["stop"]) is None:
                raise RuntimeError("invalid energy interval")
    body = dict(
        seed=seed,
        model=dict(name=lm.name, digest=lm.digest),
        execution=execution,
        pure_limit=PURE_LIMIT,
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
