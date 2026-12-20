"""One additional post-freeze transfer set. Use checkout sources via PYTHONPATH."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.tcfd import panel11 as p
from benchmarks.tcfd.model08 import load_model

base = Path(__file__).resolve().parent
cases = base / "fresh.json"
old = p._dataset()
cold = [t for t in old["tasks"] if t["phase"] == "cold"]
arms = p._arms("transfer")


def groups():
    assert (
        hashlib.sha256(cases.read_bytes()).hexdigest()
        == "67a0126fccf07804603c743b4fd736c9ab748dc6c5bc75b3fe28a5165e429b0a"
    )
    data = json.loads(cases.read_bytes())
    assert len(data["tasks"]) == 4
    for t in cold:
        for arm in ("tcfd09", "tcfd10", "tcfd11"):
            yield old, t, arm
    for i, task in enumerate(data["tasks"]):
        assert task["phase"] == "transfer" and set(task["parents"]) <= {c["id"] for c in cold}
        for arm in arms[i:] + arms[:i]:
            yield data, task, arm


def execute(out):
    model = load_model(base / "models" if (base / "models").is_dir() else None)
    assert model.digest == p.weights08.SHA256
    p._bootstrap(21)
    memory = {}
    with out.open("x") as f:
        for data, task, arm in groups():
            appendix = "\n其他唯一可用的參考資料如下。你不能實際建立檔案。\n" + json.dumps(
                {k: data[k] for k in ("docs", "files", "web")},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            row = p._task(data, task["phase"], task, model, arm, 21, memory, appendix)
            f.write(p.canonical_json(row) + "\n")
            f.flush()
            print(row["id"], arm, row["score"]["passed"], len(row["calls"]), flush=True)


def summary(out):
    raw = out.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == 65
    db, seen = {}, set()
    for (data, task, arm), row in zip(groups(), rows, strict=True):
        assert (task["id"], task["phase"], task["prompt"], arm) == (
            row["id"],
            row["phase"],
            row["prompt"],
            row["mode"],
        )
        assert row["memory_in"] == p._pre(db, arm)
        assert row["score"] == p.score(task, row, data["files"])
        if task["phase"] == "cold":
            db[arm] = row["memory_out"]
            seen.update(s["signature"] for s in row["response"]["trace"] if s["tool"] == "compose")
    tests = [r for r in rows if r["phase"] == "transfer"]
    return dict(
        model=p.weights08.SHA256,
        seed=21,
        cases_sha256=hashlib.sha256(cases.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(raw).hexdigest(),
        memory=db,
        results={m: p._stats([r for r in tests if r["mode"] == m], seen) for m in arms},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=base)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "fresh-tasks.jsonl"
    info = args.out / "fresh-summary.json"
    if args.verify:
        assert json.loads(info.read_text()) == summary(target)
        print("Verified")
    else:
        execute(target)
        info.write_text(json.dumps(summary(target), ensure_ascii=False, indent=2) + "\n")
