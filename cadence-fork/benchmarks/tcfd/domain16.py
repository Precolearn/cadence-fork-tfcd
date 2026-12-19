"""Transfer a frozen search-budget reader to two robust planning problems.

First commit every budgeted action, then open the full dynamic programs. Lower
cost is better. A single disturbance may occur after any decision, including the
first one. The next decision sees whether it was spent.
"""

import argparse
import hashlib
import json
import math
import random
import time
from collections import deque
from functools import cache
from pathlib import Path

from . import budget16, meter15

SEEDS = (1621, 1632)
CASES = 64
CAP = 96
DOMAINS = ("route", "schedule")
ARMS = ("fixed", "matched", "shuffle", "transfer")
NAMES = ("固定 0.5", "等成本固定", "打亂訊號", "棋局移轉")


def _case(kind, rng):
    if kind == "schedule":
        # Processing time and possible extra time per machine, due time, job weight.
        jobs = [
            (
                rng.randint(1, 10),
                rng.randint(1, 10),
                rng.randint(2, 12),
                rng.randint(2, 12),
                rng.randint(5, 25),
                rng.randint(1, 4),
            )
            for _ in range(rng.randint(5, 7))
        ]
        return dict(kind=kind, jobs=jobs)
    # Four eastbound stages. All roads pay a lateral-distance cost, a base fee and a toll.
    heights = (
        [[0]]
        + [[rng.randint(-12, 12) for _ in range(n)] for n in (rng.randint(8, 20), 8, 6)]
        + [[0]]
    )
    edges = []
    for i, layer in enumerate(heights[:-1]):
        next_level = heights[i + 1]
        width = 4 if i in (1, 2) else len(next_level)
        arcs = []
        for y in layer:
            arcs.append(
                [
                    (j, 5 + abs(y - next_level[j]) + rng.randint(0, 12), rng.randint(5, 25))
                    for j in rng.sample(range(len(next_level)), width)
                ]
            )
        edges.append(arcs)
    return dict(kind=kind, heights=heights, edges=edges)


def cases():
    for family, kind in enumerate(DOMAINS):
        for seed in SEEDS:
            rng = random.Random(100 * seed + family)
            for i in range(CASES):
                yield dict(kind=kind, seed=seed, index=i, task=_case(kind, rng))


def _root(task):
    if task["kind"] == "route":
        return (0, 0, True)
    return ((1 << len(task["jobs"])) - 1, 0, 0, True)


def _actions(task, state):
    if task["kind"] == "route":
        stage, position, _ = state
        return range(len(task["edges"][stage][position])) if stage < 4 else ()
    return [2 * j + m for j in range(len(task["jobs"])) if state[0] >> j & 1 for m in (0, 1)]


def _step(task, state, action, fault):
    if task["kind"] == "route":
        stage, position, available = state
        dest, toll, delay = task["edges"][stage][position][action]
        return (stage + 1, dest, available and not fault), toll + (delay if fault else 0)
    mask, left, right, available = state
    j, m = divmod(action, 2)
    job = task["jobs"][j]
    loads = [left, right]
    finish = loads[m] + job[m] + (job[m + 2] if fault else 0)
    loads[m] = finish
    return (mask ^ (1 << j), *loads, available and not fault), job[5] * (
        finish + 2 * max(0, finish - job[4])
    )


def _bound(task, state):
    """Admissible first-look estimate. No future congestion or disruption."""
    if task["kind"] == "route":
        i, j, _ = state
        return 5 * (4 - i) + abs(task["heights"][i][j])
    mask, left, right, _ = state
    lower = 0
    for j, (x, y, _, _, due, weight) in enumerate(task["jobs"]):
        if mask >> j & 1:
            earliest = min(left + x, right + y)
            lower += weight * (earliest + 2 * max(0, earliest - due))
    return lower


class _Node:
    def __init__(self, task, state, action, fault):
        self.state, self.cost = _step(task, state, action, fault)
        self.lower = _bound(task, self.state)
        self.children = []

    def estimate(self):
        return self.cost + min(map(_worst, self.children), default=self.lower)


def _worst(group):
    return max(child.estimate() for child in group)


def _scan(task):
    """One scored successor per action nominally, then one with immediate disturbance."""
    state = _root(task)
    actions = _actions(task, state)
    groups = [[] for _ in actions]
    trace = []
    baseline = _bound(task, state)
    for depth, fault in enumerate((False, True), 1):
        for group, action in zip(groups, actions, strict=True):
            group.append(_Node(task, state, action, fault))
        value, choice = min((_worst(group), i) for i, group in enumerate(groups))
        trace.append([depth, choice, (baseline - value) / baseline, depth * len(actions)])
    return groups, trace


def _expand(task, group, quota):
    """Round-robin expansion. Never score one side of a possible disruption alone."""
    current = deque(group)
    left = quota
    while current and left:
        children = deque()
        active = deque((node, iter(_actions(task, node.state))) for node in current)
        while active and left:
            node, actions = active.popleft()
            a = next(actions, None)
            if a is None or left < 1 + node.state[-1]:
                continue
            options = (False, True) if node.state[-1] else (False,)
            outcomes = [_Node(task, node.state, a, f) for f in options]
            node.children.append(outcomes)
            children.extend(outcomes)
            left -= len(outcomes)
            active.append((node, actions))
        current = children
    return quota - left


def _finish(task, groups, trace, reader, arm, donor):
    width = len(groups)
    reads = int(arm != "fixed")
    risk = 0.5
    if reads:
        source = donor if arm == "shuffle" else trace
        measured = reader.risk(source, source[0][-1], CAP)
        if arm != "matched":
            risk = measured
    used = 2 * width
    remaining = CAP - reads - used
    k = budget16.Allocator.breadth(width, remaining, width, risk)
    ranking = sorted(range(width), key=lambda i: _worst(groups[i]))[:k]
    for n, i in enumerate(ranking):
        used += _expand(task, groups[i], remaining // k + int(n < remaining % k))
    best = min(ranking, key=lambda i: _worst(groups[i]))
    action = _actions(task, _root(task))[best]
    if not 0 <= risk <= 1 or used + reads > CAP:
        raise ValueError("inconsistent risk or budget")
    return dict(action=action, risk=risk, breadth=k, reads=reads, scored=used, work=used + reads)


def _exact(task):
    """Unpruned independent recurrences. Return the robust cost of each first action."""
    if task["kind"] == "route":
        # Separate columns for spent and available disruption, working from the sink.
        dp = [(0, 0)]
        for edges in reversed(task["edges"]):
            costs = [
                [(c + dp[j][0], c + max(dp[j][1], delay + dp[j][0])) for j, c, delay in outgoing]
                for outgoing in edges
            ]
            dp = [(min(a for a, _ in row), min(b for _, b in row)) for row in costs]
        return [b for _, b in costs[0]]

    jobs = task["jobs"]

    def cost(todo, x, y, spare, j, m):
        p, q, u, v, due, weight = jobs[j]
        finish = (y + q) if m else (x + p)
        worst = 0
        for lag in (0, v if m else u) if spare else (0,):
            t = finish + lag
            charge = weight * (t + 2 * max(t - due, 0))
            after = best(todo - (1 << j), x if m else t, t if m else y, spare and lag == 0)
            worst = max(worst, charge + after)
        return worst

    @cache
    def best(todo, x, y, spare):
        if not todo:
            return 0
        return min(
            cost(todo, x, y, spare, j, m)
            for j in range(len(jobs))
            if todo & (1 << j)
            for m in range(2)
        )

    mask = (1 << len(jobs)) - 1
    values = [cost(mask, 0, 0, True, j, m) for j in range(len(jobs)) for m in range(2)]
    best.cache_clear()
    return values


def _digest(obj):
    data = (
        obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    )
    return hashlib.sha256(data).hexdigest()


def _predict(rows, reader):
    """Store provisional scans separately per arm. Shuffle within task and seed only."""
    energy = {}
    for arm in ARMS:
        start = meter15.sample()
        pending = []
        for row in rows:
            t = time.process_time()
            groups, trace = _scan(row["task"])
            used = time.process_time() - t
            row["trace"] = trace
            pending.append((groups, used))
        for i, (row, (groups, used)) in enumerate(zip(rows, pending, strict=True)):
            donor = i - row["index"] + (row["index"] + 1 + row["seed"] % (CASES - 1)) % CASES
            t = time.process_time()
            decision = _finish(row["task"], groups, row["trace"], reader, arm, rows[donor]["trace"])
            decision["cpu_s"] = used + time.process_time() - t
            row.setdefault("choices", {})[arm] = decision
            row["shuffle_index"] = rows[donor]["index"]
        stop = meter15.sample()
        energy[arm] = dict(start=start, stop=stop, interval=meter15.interval(start, stop))
    return energy


def _score(rows, truth):
    scores = {}
    for arm in ARMS:
        moves = [r["choices"][arm] for r in rows]
        opt = [min(truth[_key(r)]) for r in rows]
        costs = [truth[_key(r)][m["action"]] for m, r in zip(moves, rows, strict=True)]
        losses = [c - v for c, v in zip(costs, opt, strict=True)]
        success = losses.count(0)
        work = sum(m["work"] for m in moves)
        scores[arm] = dict(
            n=len(rows),
            success=success,
            success_rate=success / len(rows),
            regret=sum(losses) / len(rows),
            relative_regret=sum(loss / v for loss, v in zip(losses, opt, strict=True)) / len(rows),
            reads=sum(m["reads"] for m in moves),
            work=work,
            per_success=work / success if success else None,
            max_work=max(m["work"] for m in moves),
            cpu_s=math.fsum(m["cpu_s"] for m in moves),
        )
    pairs = {}
    for arm in ARMS[:-1]:
        counts = dict(better=0, tied=0, worse=0, changed_choice=0, changed_breadth=0)
        for row in rows:
            a, b = row["choices"]["transfer"], row["choices"][arm]
            counts["changed_choice"] += a["action"] != b["action"]
            counts["changed_breadth"] += a["breadth"] != b["breadth"]
            v = truth[_key(row)]
            delta = v[a["action"]] - v[b["action"]]
            counts["better" if delta < 0 else "worse" if delta else "tied"] += 1
        pairs[arm] = counts
    return dict(arms=scores, paired=pairs)


def _key(row):
    return f"{row['kind']}-{row['seed']}-{row['index']}"


def _summary(rows, truth):
    return {kind: _score([r for r in rows if r["kind"] == kind], truth) for kind in DOMAINS}


def report(data):
    lines = [
        "# 棋局風險分配器的跨領域測試",
        "",
        "每個領域各 128 題，兩個種子 1621、1632 各 64 題。四組共用相同題目與估價方式。"
        "先封存所有組別的首步，之後才用完整動態規劃評分。每題允許對手選擇任一時點製造一次延遲，後續決策能看見延遲是否已發生。",
        "",
        "路線題在四段單向路網中最小化最壞總通行成本。排程題將 5 至 7 件工作分配到兩台異質機器，"
        "最小化各工作權重乘以「完工時間加兩倍逾期時間」之和的最壞值。評分假設首步以後皆採最佳應對。"
        "成功指首步與最佳值相同，包含並列最優。後悔值為實選首步與最佳首步之間的成本差。",
        "",
        "每題至多 96 單位，每評估一個後繼狀態與每次神經讀取各計一次。"
        "先各評估一次無延遲及立即延遲，之後按風險決定保留幾個候選，剩餘預算均分。"
        "固定組省下一次讀取用於搜尋。等成本固定組讀取後捨棄結果，打亂組取同領域同種子另一題的訊號，移轉組讀取當前題的訊號。",
        "",
    ]
    for kind, name in zip(DOMAINS, ("路線", "排程"), strict=True):
        stats = data["summary"][kind]
        lines.extend(
            [
                f"## {name}",
                "",
                "| 方法 | 最優首步 | 成功率 | 平均後悔值 | 平均相對後悔值 | "
                "總工作量 | 每次成功工作量 | CPU 秒 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, title in zip(ARMS, NAMES, strict=True):
            s = stats["arms"][arm]
            unit = f"{s['per_success']:.2f}" if s["per_success"] else "—"
            lines.append(
                f"| {title} | {s['success']}/{s['n']} | {s['success_rate']:.2%} | "
                f"{s['regret']:.2f} | {s['relative_regret']:.2%} | {s['work']} | {unit} | "
                f"{s['cpu_s']:.4f} |"
            )
        lines.append("")
        for arm, title in zip(ARMS[:-1], NAMES[:-1], strict=True):
            p = stats["paired"][arm]
            lines.append(
                f"- 相較{title}，移轉組有 {p['changed_breadth']} 題改變候選數、"
                f"{p['changed_choice']} 題改變首步。成本較低、相同、較高各為 "
                f"{p['better']}、{p['tied']}、{p['worse']} 題。"
            )
        lines.append("")
    lines.extend(
        [
            "## 證據邊界",
            "",
            "僅重用凍結的棋局風險讀取器，沒有新增訓練。任務表示、合法動作、後繼模擬和估價下界均由程式提供。"
            "兩類合成問題只檢查分配搜尋預算能否改善首步。不能據此推論完整工作流、通用規劃或長期記憶。",
            "",
            "CPU 秒只含規劃，未計入載入與事後最優解計算。工作量採等權計數，沒有換算成焦耳。"
            "原始硬體讀值與感測器缺測狀態記錄於 domain.json 的 energy 欄位。",
        ]
    )
    return "\n".join(lines) + "\n"


def _freeze(root):
    return {
        p.name: _digest(p.read_bytes())
        for p in (Path(__file__), Path(budget16.__file__), root / "arena/model/risk.npz")
    }


def run(root):
    path = root / "domain.json"
    doc = root / "domain.md"
    if path.exists() or doc.exists():
        raise ValueError("outputs already exist")
    frozen = _freeze(root)
    data = dict(
        protocol=dict(
            seeds=SEEDS,
            cases_each=CASES,
            cap=CAP,
            arms=ARMS,
            domains=DOMAINS,
            outcome="minimax-optimal first action",
            frozen=frozen,
        )
    )

    def save(phase):
        data["phase"] = phase
        if _freeze(root) != frozen:
            raise ValueError("frozen sources or model changed")
        tmp = path.with_suffix(".json.new")
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        tmp.replace(path)

    save("registered")
    reader = budget16.Allocator(root / "arena/model")
    rows = list(cases())
    data["energy"] = _predict(rows, reader)
    data["plans"] = rows
    data["plans_sha256"] = _digest(rows)
    save("predicted")
    plans = json.loads(path.read_bytes())["plans"]
    if _digest(plans) != data["plans_sha256"]:
        raise ValueError("prediction seal failed")
    truth = {_key(r): _exact(r["task"]) for r in plans}
    data["truth"] = truth
    data["summary"] = _summary(plans, truth)
    save("scored")
    with doc.open("x", encoding="utf-8") as stream:
        stream.write(report(data))
    return data


def verify(root):
    """Replay decisions, exact counterfactuals and costs without replacing original timings."""
    data = json.loads((root / "domain.json").read_bytes())
    if data["phase"] != "scored" or data["protocol"]["frozen"] != _freeze(root):
        raise ValueError("changed inputs")
    rows = data["plans"]
    if _digest(rows) != data["plans_sha256"]:
        raise ValueError("changed plans")
    replay = list(cases())
    _predict(replay, budget16.Allocator(root / "arena/model"))
    for old, new in zip(rows, replay, strict=True):
        for arm in ARMS:
            cpu = old["choices"][arm]["cpu_s"]
            if not math.isfinite(cpu) or cpu < 0:
                raise ValueError("invalid CPU time")
            new["choices"][arm]["cpu_s"] = cpu
    if _digest(replay) != data["plans_sha256"]:
        raise ValueError("planner replay mismatch")
    truth = {_key(r): _exact(r["task"]) for r in rows}
    if truth != data["truth"] or data["summary"] != _summary(rows, truth):
        raise ValueError("incorrect grade")
    for receipt in data["energy"].values():
        if meter15.interval(receipt["start"], receipt["stop"]) != receipt["interval"]:
            raise ValueError("incorrect energy interval")
    if (root / "domain.md").read_text(encoding="utf-8") != report(data):
        raise ValueError("report mismatch")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    data = verify(args.dir) if args.verify else run(args.dir)
    print(json.dumps(data["summary"]))


if __name__ == "__main__":
    main()
