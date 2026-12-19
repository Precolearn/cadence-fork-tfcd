"""Small-sample calibration of the frozen chess reader on fresh non-chess tasks.

The calibration target is relative first-action regret. Train one constant for
each cost model and one three-bin lookup table for each domain. No test example
is generated until the training record and policies have been committed.
"""

import argparse
import json
import math
import random
import time
from bisect import bisect_right
from pathlib import Path

from . import budget16, meter15
from . import domain16 as d

TRAIN = 1651
HELD_OUT = (1652, 1653)
N = 64
WIDTHS = tuple(range(2, 9))
ARMS = ("constant", "matched", "raw", "calibrated")
NAMES = ("訓練最佳固定寬度", "等成本固定寬度", "直接移轉", "分組校準")


def _protocol(root):
    return dict(
        frozen={**d._freeze(root), "calibrate16.py": d._digest(Path(__file__).read_bytes())},
        train=TRAIN,
        test=list(HELD_OUT),
        cases_per_domain_seed=N,
        cap=d.CAP,
        widths=list(WIDTHS),
        arms=list(ARMS),
        bins=3,
        target="minimum mean relative regret, then smaller width",
    )


def _cases(seeds):
    for i, kind in enumerate(d.DOMAINS):
        for seed in seeds:
            rng = random.Random(100 * seed + i)
            for index in range(N):
                yield dict(kind=kind, seed=seed, index=index, task=d._case(kind, rng))


def _plan(task, reader, mode, rule=None):
    groups, trace = d._scan(task)
    if mode == "raw":
        return d._finish(task, groups, trace, reader, "transfer", None)
    reads = int(mode != "constant")
    risk = reader.risk(trace, len(groups), d.CAP) if reads else None
    k = rule["widths"][bisect_right(rule["cuts"], risk)] if mode == "calibrated" else rule
    if k not in WIDTHS or k > len(groups):
        raise ValueError("invalid candidate breadth")
    scored = 2 * len(groups)
    remaining = d.CAP - reads - scored
    keep = sorted(range(len(groups)), key=lambda i: d._worst(groups[i]))[:k]
    for j, i in enumerate(keep):
        scored += d._expand(task, groups[i], remaining // k + int(j < remaining % k))
    best = min(keep, key=lambda i: d._worst(groups[i]))
    return dict(
        action=d._actions(task, d._root(task))[best],
        risk=risk,
        breadth=k,
        reads=reads,
        scored=scored,
        work=scored + reads,
    )


def _train_case(row, reader):
    task = row["task"]
    record = dict(key=d._key(row), task_sha256=d._digest(task))
    work = reads = 0
    for mode in ("constant", "matched"):
        choices = []
        for width in WIDTHS:
            p = _plan(task, reader, mode, width)
            work += p["work"]
            reads += p["reads"]
            choices.append(p["action"])
            if mode == "matched":
                record["risk"] = p["risk"]
        record[mode] = choices
    record.update(work=work, reads=reads, truth=d._exact(task))
    return record


def _loss(row, mode, index):
    best = min(row["truth"])
    return (row["truth"][row[mode][index]] - best) / best


def _best(rows, mode):
    averages = [math.fsum(_loss(r, mode, i) for r in rows) / len(rows) for i in range(len(WIDTHS))]
    return WIDTHS[averages.index(min(averages))]


def _fit(rows):
    """Ties stay together. Empty groups fall back to the pooled paid-read constant."""
    scores = sorted(r["risk"] for r in rows)
    cuts = [scores[i * len(rows) // 3] for i in (1, 2)]
    bins = [[r for r in rows if bisect_right(cuts, r["risk"]) == i] for i in range(3)]
    paid = _best(rows, "matched")
    return dict(
        constant=_best(rows, "constant"),
        matched=paid,
        calibrated=dict(
            cuts=cuts,
            support=list(map(len, bins)),
            widths=[_best(group, "matched") if group else paid for group in bins],
        ),
    )


def _train(reader):
    sets = {kind: [] for kind in d.DOMAINS}
    for r in _cases((TRAIN,)):
        sets[r["kind"]].append(_train_case(r, reader))
    return dict(
        records=sets,
        policies={k: _fit(rows) for k, rows in sets.items()},
        work=sum(r["work"] for rows in sets.values() for r in rows),
        reads=sum(r["reads"] for rows in sets.values() for r in rows),
    )


def _predict(reader, policies):
    plans = []
    for i, row in enumerate(_cases(HELD_OUT)):
        offset = i % len(ARMS)
        choices = {}
        for mode in ARMS[offset:] + ARMS[:offset]:
            start = time.process_time()
            choice = _plan(row["task"], reader, mode, policies[row["kind"]].get(mode))
            choice["cpu_s"] = time.process_time() - start
            if choice["work"] != choice["reads"] + choice["scored"] or choice["work"] > d.CAP:
                raise ValueError("invalid work")
            choices[mode] = choice
        plans.append(dict(**row, choices=choices))
    return plans


def _summary(rows, truth):
    result = {}
    for kind in d.DOMAINS:
        group = [row for row in rows if row["kind"] == kind]
        # Reuse the frozen paired scoring routine. Its last arm is the tested policy.
        renamed = [
            dict(r, choices={a: r["choices"][b] for a, b in zip(d.ARMS, ARMS, strict=True)})
            for r in group
        ]

        def scores(subset):
            stats = d._score(subset, truth)
            names = dict(zip(d.ARMS, ARMS, strict=True))
            return {k: {names[n]: v for n, v in values.items()} for k, values in stats.items()}

        result[kind] = dict(
            **scores(renamed),
            seeds={str(s): scores([r for r in renamed if r["seed"] == s]) for s in HELD_OUT},
        )
    return result


def _report(data):
    lines = [
        "# 64 題校準能改善跨領域搜尋嗎？",
        "",
        "每個領域以種子 1651 產生 64 題訓練題。模型權重保持凍結。"
        "按訓練集三分位分組，從 2 至 8 個候選中挑選平均相對後悔值最低的寬度，同分取小值。"
        "同分風險不拆分，空組沿用等成本固定寬度。",
        "",
        "另用種子 1652、1653 各產生 64 題。所有首步封存後才求完整動態規劃解。"
        "對手可選一次延遲，成功指首步達到最壞情境下的最優成本，包含並列。"
        "相對後悔值按題計算成本超額除以最佳成本，越低越好。",
        "",
        "每題預算 96 單位，每評估一個後繼狀態或讀一次神經網路各計一單位。"
        "第一組將全部額度用於搜尋，第二組讀取後捨棄分數，兩組各用相同訓練題挑選各自的固定寬度。"
        "直接移轉採原始分配規則，校準組使用凍結分數查表。",
    ]
    for kind, title in zip(d.DOMAINS, ("四段路網", "雙機排程"), strict=True):
        p = data["training"]["policies"][kind]
        table = p["calibrated"]
        stats = data["summary"][kind]
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f"兩種固定寬度依序為 {p['constant']} 和 {p['matched']}。"
                f"校準組由低至高各有 {table['support']} 題，採用寬度 {table['widths']}。",
                "",
                "| 方法 | 最優首步 | 成功率 | 平均後悔值 | 平均相對後悔值 | 工作量/成功 | CPU 秒 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, label in zip(ARMS, NAMES, strict=True):
            s = stats["arms"][mode]
            cost = f"{s['per_success']:.1f}" if s["per_success"] else "—"
            lines.append(
                f"| {label} | {s['success']}/{s['n']} | {s['success_rate']:.2%} | "
                f"{s['regret']:.2f} | {s['relative_regret']:.2%} | {cost} | "
                f"{s['cpu_s']:.4f} |"
            )
        lines.append("")
        for mode, title in zip(ARMS[:-1], NAMES[:-1], strict=True):
            pair = stats["paired"][mode]
            diff = [
                100
                * (x["arms"]["calibrated"]["relative_regret"] - x["arms"][mode]["relative_regret"])
                for x in stats["seeds"].values()
            ]
            lines.append(
                f"- 對照{title}，校準組成本較低、相同、較高各有 "
                f"{pair['better']}、{pair['tied']}、{pair['worse']} 題。"
                f"兩批相對後悔值差依序為 {diff[0]:+.2f}、{diff[1]:+.2f} 個百分點。"
            )

        def beats(mode, stats=stats):
            return all(
                seed["arms"]["calibrated"]["relative_regret"]
                < seed["arms"][mode]["relative_regret"]
                for seed in stats["seeds"].values()
            )

        conclusion = (
            "在本領域兩批新題中，校準組的平均相對後悔值皆低於另外三組。"
            if all(beats(mode) for mode in ARMS[:-1])
            else "校準組未能在兩批新題中都取得低於另外三組的平均相對後悔值。"
        )
        lines.extend(["", conclusion])
    training = data["training"]
    lines.extend(
        [
            "",
            "## 如何解讀",
            "",
            f"校準階段共用 {training['work']:,} 單位，含 {training['reads']:,} 次神經讀取，"
            "另需訓練題的完整最優解。表中工作量及 CPU 秒只計測試規劃，不含訓練、載入或事後求解。"
            "硬體計數見 calibration.json，缺測保留空值，沒有以時間換算耗能。",
            "",
            "本實驗提供每個領域專屬的模擬器、估價下界及訓練標籤。"
            "三分組樣本少，分數也可能集中。測試只驗證首步，預設後續均能最佳應對。"
            "跨種子的差異是描述性結果，仍不足以推論完整工作流或普遍遷移。",
        ]
    )
    return "\n".join(lines) + "\n"


def _timed(fn, *args):
    start = meter15.sample()
    cpu = time.process_time()
    value = fn(*args)
    cpu = time.process_time() - cpu
    end = meter15.sample()
    return value, dict(start=start, stop=end, interval=meter15.interval(start, end), cpu_s=cpu)


def run(root):
    path = root / "calibration.json"
    report = root / "calibration.md"
    if report.exists() or path.exists() or TRAIN in HELD_OUT:
        raise ValueError("existing output or overlapping seeds")
    data = dict(protocol=_protocol(root), timing={})

    def seal(phase):
        data["phase"] = phase
        if data["protocol"] != _protocol(root):
            raise ValueError("frozen input changed")
        tmp = path.with_suffix(".json.new")
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
        tmp.replace(path)
        return json.loads(path.read_bytes())

    seal("registered")
    reader = budget16.Allocator(root / "arena/model")
    data["training"], data["timing"]["training_with_oracle"] = _timed(_train, reader)
    data["training_sha256"] = d._digest(data["training"])
    fitted = seal("trained")["training"]
    if d._digest(fitted) != data["training_sha256"]:
        raise ValueError("changed training record")
    data["plans"], data["timing"]["test_planning"] = _timed(_predict, reader, fitted["policies"])
    seen = {row["task_sha256"] for rows in fitted["records"].values() for row in rows}
    for row in data["plans"]:
        fingerprint = d._digest(row["task"])
        if fingerprint in seen:
            raise ValueError("duplicate evaluation task")
        seen.add(fingerprint)
    data["plans_sha256"] = d._digest(data["plans"])
    plans = seal("predicted")["plans"]
    if d._digest(plans) != data["plans_sha256"]:
        raise ValueError("changed decisions")
    data["truth"] = {d._key(r): d._exact(r["task"]) for r in plans}
    data["summary"] = _summary(plans, data["truth"])
    seal("scored")
    with report.open("x", encoding="utf-8") as stream:
        stream.write(_report(data))
    return data


def verify(root):
    data = json.loads((root / "calibration.json").read_bytes())
    if data["phase"] != "scored" or data["protocol"] != _protocol(root):
        raise ValueError("unexpected sources")
    reader = budget16.Allocator(root / "arena/model")
    training = _train(reader)
    if training != data["training"] or d._digest(training) != data["training_sha256"]:
        raise ValueError("training replay mismatch")
    rows = _predict(reader, training["policies"])
    for row, old in zip(rows, data["plans"], strict=True):
        for mode in ARMS:
            cpu = old["choices"][mode]["cpu_s"]
            if not math.isfinite(cpu) or cpu < 0:
                raise ValueError("invalid timing")
            row["choices"][mode]["cpu_s"] = cpu
    if d._digest(rows) != data["plans_sha256"] or d._digest(data["plans"]) != data["plans_sha256"]:
        raise ValueError("action replay mismatch")
    truth = {d._key(row): d._exact(row["task"]) for row in rows}
    if truth != data["truth"] or data["summary"] != _summary(rows, truth):
        raise ValueError("score mismatch")
    for record in data["timing"].values():
        if record["interval"] != meter15.interval(record["start"], record["stop"]):
            raise ValueError("meter mismatch")
    if (root / "calibration.md").read_text(encoding="utf-8") != _report(data):
        raise ValueError("report mismatch")
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    opts = p.parse_args(argv)
    data = (verify if opts.verify else run)(opts.dir)
    print(
        json.dumps(
            {
                "policies": data["training"]["policies"],
                "scores": {k: v["arms"] for k, v in data["summary"].items()},
            }
        )
    )


if __name__ == "__main__":
    main()
