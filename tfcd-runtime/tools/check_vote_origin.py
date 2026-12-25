"""Rebuild local re-encodings from original streams and audit all changes of context."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_capacity import recover
from check_context_lock import as_bits, bank, votes
from check_expiry import Host
from check_surprise import reconstruct, reconstruct_input
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import native

SPEC = "cb96e85ad72d9c9b4f9c8d8fd9843edd25d9f9a167186b8da30ca660b3ea7fb9"
NAMES = ("center", "positive", "negative")


def checked_lib(root, layout, basis, expected):
    # Verify the exact hot-vote delta, leaving the rest of the layout untouched.
    actor, control = sources(layout)
    lines = control.splitlines()
    if basis == "center":
        index = lines.index("        answer")
        lines[index : index + 1] = [
            "        let half = (answer[1] - answer[0]) * 0.5;",
            "        [-half, half]",
        ]
    else:
        index = lines.index("            let e = self.decisions[ix];") + 1
        require("answer[e.unsigned_abs()" in lines[index], "old vote")
        place = "y" if basis == "positive" else "1 - y"
        op = "+" if basis == "positive" else "-"
        lines[index : index + 1] = [
            "            let y = (e.unsigned_abs() as usize - 1) ^ usize::from(e < 0);",
            f"            answer[{place}] {op}= (best - 0.7) / 0.3;",
        ]
    path = root / (layout + basis)
    lib = native(build(path, actor, "\n".join(lines) + "\n"))
    require(
        {part: sha(path / "src" / (part + ".rs")) for part in ("control", "actor")} == expected,
        "isolated version",
    )
    return lib


def gap_info(old, arm):
    def locate(field):
        diffs = np.flatnonzero(np.array(list(old[field])) != np.array(list(arm[field])))
        return int(diffs[0]) if diffs.size else None

    mismatch = (np.array(list(old["local"])) != np.array(list(arm["local"]))).sum()
    return [locate("action"), locate("context")], int(mismatch)


def recount(group, task):
    reports = {}
    for name in ("signed", *NAMES, "knn48", "knn64"):
        hit = []
        times = []
        first = []
        held = success = fail = changes = 0
        for source, controls in group:
            arm = controls[name]
            y = source["truth"]
            a = arm["action"]
            matches = [c == p for c, p in zip(a, y, strict=True)]
            hit.append(matches[60:].count(True))
            held += sum(u == v for u, v in zip(source["target"], arm["hold"], strict=True))
            if "context" in arm:
                z = arm["context"]
                history = [matches[i] for i in range(59, 679) if z[i] != z[i + 1]]
                success += history.count(True)
                fail += history.count(False)
            if name in NAMES:
                order, diff = gap_info(controls["signed"], arm)
                first.append(order)
                changes += diff
            if task == "founders":
                for lo, hi in ((160, 300), (300, 420), (420, 560), (560, 680)):
                    times.append(recover(a[lo:hi], y[lo:hi]))
        report = dict(correct=sum(hit), hold=held, by_founder=hit)
        if name in (*NAMES, "signed"):
            report.update(on_success=success, on_failure=fail)
        if first:
            report.update(first=first, local_changes=changes)
        if times:
            report.update(times=times, met=sum(t is not None and t <= 42 for t in times))
        reports[name] = report
    center = reports["center"]
    d = center["correct"] - reports["signed"]["correct"]
    if task == "founders":
        decision = center["correct"] >= 12152 and center["met"] == 80
    elif task == "margin":
        decision = d >= 0
    else:
        decision = center["correct"] >= max(reports[key]["correct"] for key in ("knn48", "signed"))
    return dict(arms=reports, delta=d, passed=decision and not center["local_changes"])


def verify(har, parent, ledger, summary):
    old = json.loads((ROOT / "research/evidence/surprise.json").read_bytes())
    data = json.loads(summary.read_bytes())
    require(sha(ROOT / "research/VOTE_ORIGIN_PROTOCOL.md") == SPEC == data["protocol"], "plan")
    require(
        sha(har)
        == data["har"]
        == json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["har"],
        "sensor data",
    )
    require(old["ledger"] == data["baseline"] == sha(parent) and data["ledger"] == sha(ledger), "records")
    models, xs, _ = fixture()
    pool = bank(har)
    results = {}
    passed = {}
    with (
        TemporaryDirectory() as tmp,
        gzip.open(parent, "rt", encoding="ascii") as src,
        gzip.open(ledger, "rt", encoding="ascii") as file,
    ):
        for layout in ("native", "dual64"):
            build_ids = data["source"][layout]
            require(set(build_ids) == set(NAMES), "build list")
            libs = {basis: checked_lib(Path(tmp), layout, basis, build_ids[basis]) for basis in NAMES}
            original = native(build(Path(tmp) / layout, *sources(layout)))
            cells = {}
            for task in ("real", "repeat", "third", "margin", "founders"):
                for world in ("reversing", "fixed"):
                    if task == "founders" and world == "fixed":
                        continue
                    group = []
                    for i, model in enumerate(models):
                        row = json.loads(src.readline())
                        item = json.loads(file.readline())
                        require(item["id"] == row["id"] == [layout, task, world, i], "case id")
                        x, y, q, target = reconstruct_input(pool, xs, task, world, i)
                        features = hashlib.sha256(np.vstack((x, q)).astype("<f8").tobytes()).hexdigest()
                        require(
                            features == row["input"]
                            and as_bits(y) == row["truth"]
                            and target == row["target"],
                            "examples",
                        )
                        paths = {
                            k: reconstruct(Host(v, model, x, y), layout, "both", q)
                            for k, v in libs.items()
                        }
                        require(item == dict(id=row["id"], paths=paths), "path")
                        paths["signed"] = reconstruct(Host(original, model, x, y), layout, "both", q)
                        require(paths["signed"] == row["paths"]["both"], "baseline replay")
                        neighbors = votes(x, np.array(y), q, lengths=(48, 64))
                        for size in (48, 64):
                            action, hold = next(neighbors)
                            key = f"knn{size}"
                            paths[key] = dict(action=action, hold=hold)
                            require(paths[key] == row["paths"][key], "neighbors")
                        group.append((row, paths))
                    key = task + "/" + world
                    cells[key] = recount(group, task)
                    require(cells[key] == data["layouts"][layout][key], "measures")
                    print("Checked", layout, key, flush=True)
            results[layout] = cells
            wins = [
                c["delta"] for name, c in cells.items() if name.startswith(("real/", "repeat/", "third/"))
            ]
            passed[layout] = max(wins) > 0 and sum(c["passed"] for c in cells.values()) == 9
        require(not src.read(1) and not file.read(1), "extra rows")
    require(
        set(data["source"]) == set(results)
        and data
        == dict(
            protocol=SPEC,
            source=data["source"],
            baseline=sha(parent),
            har=sha(har),
            ledger=sha(ledger),
            layouts=results,
            passed=passed,
        ),
        "vote origin conclusion",
    )
    print("Rebuilt 1440 paths, votes and all six streams per input", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "parent", "ledger", "summary"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    verify(args.har, args.parent, args.ledger, args.summary)
