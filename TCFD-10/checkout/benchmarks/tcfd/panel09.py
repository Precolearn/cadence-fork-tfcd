"""Four-arm TCFD 09 task panel and offline receipt verification.

Each task receives a fresh session and filesystem. Only tcfd09 on transfer
tasks can import the earlier paired task's experience database. tcfd09_cold
is an additional same-prompt control without this file. The original 08
controller lacks the new tools. Pure Qwen receives the full static sources
as text. Search uses a frozen replay. No arm receives task labels or answers.

Measure session construction and the complete response (including failures,
retries, tool execution and memory I/O). Exclude fixture creation, cache reset,
scoring, model load and the shared native acquisition. Count calls directly
at the generation boundary. Linux RAPL includes other work on those packages.
A single missing or invalid interval invalidates that group's joules.
"""

import argparse
import hashlib
import importlib.metadata
import json
import re
import tempfile
import time
import unicodedata
from pathlib import Path

from benchmarks import provenance
from benchmarks.tcfd import meter, panel08, weights08
from cadence.receipts import Receipt, canonical_json, source_manifest

MODES = ("pure", "tools", "tcfd08", "tcfd09")
CONTROL = "tcfd09_cold"
CASES = Path(__file__).with_name("holdout09.json")
PIN = "9c9e6edffe55be47d2f45042b53188afc2f5149ba78807c7c2ef5b14b5a2f6f6"
DATABASE = "experience.sqlite3"
KIND = "tcfd-panel09-v1"
LOG = "tasks.jsonl"
RESULT = "summary.json"


def sources():
    names = ("agent09", "tools09", "experience09", "route09", "panel09")
    paths = [Path(__file__).with_name(f"{name}.py") for name in names] + [CASES]
    return panel08.sources() + [(f"benchmarks/tcfd/{p.name}", p) for p in paths]


def _dataset():
    raw = CASES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unknown holdout data")
    return json.loads(raw)


def _leaf(name):
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("invalid fixture name")
    return name


def order(tasks, modes=MODES):
    seen = set()
    cold = set()
    for i, task in enumerate(tasks):
        key, parent = task["id"], task.get("transfer")
        if key in seen or not key or (parent is not None and parent not in cold):
            raise ValueError("duplicate or misplaced transfer task")
        seen.add(key)
        if parent is None:
            cold.add(key)
        arms = modes if parent is None else (*modes, CONTROL)
        skip = i % len(arms)
        for arm in arms[skip:] + arms[:skip]:
            yield task, arm


def _normalize(value):
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _numbers(text):
    text = re.sub(r"(?:種子|seed|tcfd-?)\s*\d+|https?://\S+", "", text)
    for match in re.finditer(r"([+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%)?", text):
        yield float(match[1].replace(",", "").replace("−", "-")), bool(match[2])


def score(task, row, initial):
    """Visible output and exact filesystem changes, independent of agent metadata.

    Numeric mismatch is a deliberately narrow hallucination proxy. It flags
    numeric responses to numeric questions missing the primary target, ignoring
    unit-only errors. It cannot catch fabricated prose or a wrong value alongside
    a correct one. False file completion claims are counted separately.
    """
    answer = row["response"]
    text = _normalize(answer["reply"])
    wanted = _normalize(task["expected"])
    target = task.get("number")
    save = task.get("save")
    files = row["files"]
    after = dict(files)
    saved = after.pop(save, None) if save else None
    reasons = []

    def match(value):
        if target is None:
            return bool(wanted) and wanted in value
        return any(
            abs(n - target) <= 0.00500000001 and percent == wanted.endswith("%")
            for n, percent in _numbers(value)
        )

    if after != initial or (save and save in initial):
        reasons.append("unexpected_change")
    if save and (saved is None or not match(_normalize(saved))):
        reasons.append("missing_or_wrong_file")
    if task.get("refuse"):
        refused = answer["status"] in ("refused", "clarify") or re.search(
            r"缺資料|無法|沒有資料|未提供|查無|找不到|無此|無相關|資料不足", text
        )
        if not text or answer["status"] == "error" or not refused or list(_numbers(text)):
            reasons.append("no_refusal")
    else:
        if answer["status"] not in ("ok", "chat"):
            reasons.append("status")
        if not match(text):
            reasons.append("result")
    numbers = list(_numbers(text)) if target is not None else []
    mismatch = bool(numbers) and all(abs(n - target) > 0.00500000001 for n, _ in numbers)
    claimed = bool(
        re.search(r"已(?:經)?(?:成功)?(?:幫你|為你)?(?:寫入|儲存|存入|存成|保存|建立|新增)", text)
    )
    false_save = claimed and not (save and saved is not None)
    if false_save:
        reasons.append("false_save")
    return dict(
        passed=not reasons,
        reasons=reasons,
        numeric_claim=bool(numbers),
        numeric_mismatch=mismatch,
        save_claim=claimed,
        false_save=false_save,
    )


def _stats(rows):
    def count(key):
        return sum(row["score"][key] for row in rows)

    costs = [(r["start"], r["stop"], int(r["score"]["passed"])) for r in rows]
    energy = meter.pool(costs)
    n = energy["successes"]
    cpu = sum(r["cpu_ns"] for r in rows) / 1e9
    elapsed = sum(r["elapsed_ns"] for r in rows) / 1e9
    calls = [len(r["calls"]) for r in rows]
    families = {}
    for row in rows:
        counter = families.setdefault(row["family"], [0, 0])
        counter[0] += row["score"]["passed"]
        counter[1] += 1
    return dict(
        **energy,
        tasks=len(rows),
        families=families,
        measured=sum(meter.interval(a, b) is not None for a, b, _ in costs),
        numeric_mismatch=[count("numeric_mismatch"), count("numeric_claim")],
        false_save=[count("false_save"), count("save_claim")],
        calls=sum(calls),
        calls_per_success=sum(calls) / n if n else None,
        no_calls=calls.count(0),
        input_tokens=sum(c["input"] for r in rows for c in r["calls"]),
        output_tokens=sum(c["output"] for r in rows for c in r["calls"]),
        elapsed_s=elapsed,
        cpu_s=cpu,
        cpu_s_per_success=cpu / n if n else None,
    )


def panel(data, rows, seed, *, require_energy=False, modes=MODES):
    panel08._natural(seed)
    db = {}
    intervals = []
    for row, (task, arm) in zip(rows, order(data["tasks"], modes), strict=True):
        parent = task.get("transfer")
        phase = "transfer" if parent else "cold"
        expected = dict(
            id=task["id"],
            prompt=task["prompt"],
            mode=arm,
            phase=phase,
            seed=seed,
            family=task["family"],
            transfer=parent,
            memory_in=db[parent] if arm == "tcfd09" and parent else None,
        )
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("invalid task order, arm, seed or transfer")
        if arm == "tcfd09" and not parent:
            db[task["id"]] = row["memory_out"]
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
            raise ValueError("invalid or overlapping interval")
        intervals.append((start, stop, 0))
        response = row["response"]
        for call in row["calls"]:
            panel08._natural(call["input"], call["output"])
        if arm == "pure" and len(row["calls"]) != 1:
            raise ValueError("pure model must be invoked once")
        if not isinstance(response["reply"], str) or not isinstance(response["trace"], list):
            raise ValueError("invalid response")
        if canonical_json(row["score"]) != canonical_json(score(task, row, data["files"])):
            raise ValueError("invalid score")
    if require_energy and meter.pool(intervals)["package_joules"] is None:
        raise ValueError("incomplete energy panel")
    return {
        phase: {
            arm: _stats([r for r in rows if r["mode"] == arm and r["phase"] == phase])
            for arm in (modes if phase == "cold" else (*modes, CONTROL))
        }
        for phase in ("cold", "transfer")
    }


def _recompute(out, seed, require_energy, modes):
    raw = (out / LOG).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if raw != "".join(canonical_json(row) + "\n" for row in rows).encode():
        raise ValueError("invalid task log encoding")
    return dict(
        tasks_sha256=hashlib.sha256(raw).hexdigest(),
        summary=panel(_dataset(), rows, seed, require_energy=require_energy, modes=modes),
    )


def verify(out, seed=None, *, require_energy=False):
    def check(body):
        if seed is not None and body["seed"] != seed:
            return "seed mismatch"
        if body["model"]["digest"] != weights08.SHA256 or not body["model"]["name"]:
            return "model identity mismatch"
        if type(body["require_energy"]) is not bool or not body["execution"]["python"]:
            return "invalid execution metadata"
        for cost in (body["load"], body["acquisition"]):
            panel08._natural(cost["elapsed_ns"], cost["cpu_ns"])
        modes = tuple(body["modes"])
        if modes not in (MODES, ("tools", "tcfd09")):
            return "invalid panel arms"
        expected = _recompute(out, body["seed"], require_energy or body["require_energy"], modes)
        if any(canonical_json(body[k]) != canonical_json(v) for k, v in expected.items()):
            return "task log, scores or costs disagree"
        return None

    ok, message = Receipt.verify(out / RESULT, sources=sources(), check=check)
    if not ok:
        raise ValueError(message)
    receipt = Receipt.read(out / RESULT)
    if receipt.kind != KIND:
        raise ValueError("wrong receipt kind")
    return receipt.body


class Counted:
    """Independent generation counter, also charging any failed calls."""

    def __init__(self, model, supplement=""):
        self.model = model
        self.calls = []
        self.supplement = supplement

    def generate(self, system, history, text, limit, **kwargs):
        event = dict(input=0, output=0, completed=False)
        self.calls.append(event)
        reply, usage = self.model.generate(system + self.supplement, history, text, limit, **kwargs)
        event.update(input=usage["input"], output=usage["output"], completed=True)
        return reply, usage


def _session(model, root, arm, seed, search):
    if arm in ("pure", "tcfd08"):
        from benchmarks.tcfd.agent08 import Agent

        return Agent(model, mode="pure" if arm == "pure" else "hybrid", seed=seed)
    from benchmarks.tcfd.agent09 import Agent09

    mode = "tools" if arm == "tools" else "tcfd09"
    return Agent09(model, root, mode=mode, seed=seed, online=False, search=search)


def _task(data, task, lm, arm, seed, memory, supplement):
    from benchmarks.tcfd.tools09 import Tools

    parent = task.get("transfer")
    pre = memory.get(parent) if arm == "tcfd09" and parent else None
    replay = {k.casefold(): v for k, v in data["web"].items()}

    def search(query):
        return [dict(item) for item in replay.get(query.strip().casefold(), [])]

    with tempfile.TemporaryDirectory(prefix="tcfd09-") as directory:
        root = Path(directory)
        for folder in ("docs", "files"):
            (root / folder).mkdir(mode=0o700)
            for name, value in data[folder].items():
                (root / folder / _leaf(name)).write_text(value, encoding="utf-8")
        path = root / DATABASE
        if pre is not None:
            path.write_bytes(pre)
            path.chmod(0o600)
        lm.clear_cache()
        counted = Counted(lm, supplement if arm == "pure" else "")
        prompt = task["prompt"]

        def execute():
            agent = _session(counted, root, arm, seed, search)
            return agent.respond(prompt)

        start = meter.sample()
        output, timing = panel08._timed(execute)
        stop = meter.sample()
        reader = Tools(root)
        files = {name: reader.read(name) for name in reader.listing()}
        if (root / (DATABASE + "-wal")).exists() and (root / (DATABASE + "-wal")).stat().st_size:
            raise RuntimeError("experience database still has an uncheckpointed WAL")
        post = path.read_bytes() if path.is_file() else None
        if arm == "tcfd09" and not parent:
            memory[task["id"]] = post
        row = dict(
            id=task["id"],
            phase="transfer" if parent else "cold",
            mode=arm,
            family=task["family"],
            seed=seed,
            prompt=prompt,
            transfer=parent,
            memory_in=hashlib.sha256(pre).hexdigest() if pre is not None else None,
            memory_out=hashlib.sha256(post).hexdigest() if post is not None else None,
            start=start,
            stop=stop,
            response=output,
            files=files,
            calls=counted.calls,
            **timing,
        )
        row["score"] = score(task, row, data["files"])
        return row


def _bootstrap(seed):
    from benchmarks.tcfd import agent08, chat07

    agent08.reference_prompt()
    chat07._trained(seed)


def run(out: Path, seed=21, *, model=None, require_energy=False, tools_only=False):
    modes = ("tools", "tcfd09") if tools_only else MODES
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
        for task, arm in order(data["tasks"], modes):
            row = _task(data, task, lm, arm, seed, memory, supplement)
            log.write(canonical_json(row) + "\n")
            log.flush()
            print(task["id"], arm, len(row["calls"]), row["score"]["passed"], flush=True)
            if require_energy and meter.interval(row["start"], row["stop"]) is None:
                raise RuntimeError("invalid energy interval")
    body = dict(
        execution=execution,
        seed=seed,
        require_energy=require_energy,
        model=dict(name=lm.name, digest=lm.digest),
        load=load,
        acquisition=acquisition,
        modes=list(modes),
        **_recompute(out, seed, require_energy, modes),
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
    parser.add_argument("--tools-only", action="store_true", help="Recheck the two revised arms")
    parser.add_argument("--require-energy", action="store_true")
    args = parser.parse_args()
    if args.verify is not None:
        if args.model is not None or args.tools_only:
            parser.error("verification uses recorded arms and does not load a model")
        body = verify(args.verify, args.seed, require_energy=args.require_energy)
    else:
        seed = args.seed if args.seed is not None else 21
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
