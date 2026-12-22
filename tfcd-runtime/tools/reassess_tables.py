"""Rebuild the joint review comparison and validate clocks separately from behavior."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import reassess_eval as r
from receiver_tables import table

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

NAMES = dict(
    one="單段", fixed="固定", restart="重來", visible="留視野", turn="保留變化", separate="選線索"
)
FAULTS = dict(
    clean="無",
    run="一段",
    twice="兩段",
    holes="兩段有間斷",
    three="三次分散",
    late="十二回後變向",
    colors="八回後變色",
)
HEADERS = [
    "方法",
    "要求",
    "正確",
    "錯誤",
    "保留",
    "空集",
    "房間",
    "動作",
    "開成",
    "掃視",
    "回報",
    "顛倒",
    "選中／有詞",
    "變後房間有試",
    "相容",
    "支持",
]
COLUMNS = (
    "n",
    "correct",
    "wrong",
    "unknown",
    "empty",
    "rooms",
    "moves",
    "hits",
    "scans",
    "reports",
    "flipped",
)
FIELDS = ("plan", "total")


def clock(doc, raw):
    times = [json.loads(row) for row in raw.read_bytes().splitlines()]
    result = [{m: Counter() for m in r.METHODS} for _ in doc["answers"]]
    for (h, variant, start, link, mode, _, _, c), row in zip(r.series(doc), times, strict=True):
        ensure(
            row[:-2] == [h, *variant, start, link, mode, c["rooms"]]
            and all(type(x) is int for x in row[-2:])
            and 0 < row[-2] < row[-1],
            "invalid clock measurement",
        )
        if variant in r.CORE:
            result[h][mode].update(dict(zip(FIELDS, row[-2:], strict=True)))
    return dict(
        schema="tfcd.reassess.clock.v1",
        development=doc["development"],
        recoded=doc["recoded"],
        trace=digest(raw),
        trial=doc["archive"],
        sessions=doc["sessions"],
        unit="ns",
        core=result,
    )


def verify_clock(doc, timing, raw=None):
    ensure(
        timing["schema"] == "tfcd.reassess.clock.v1"
        and timing["unit"] == "ns"
        and len(timing["trace"]) == 64
        and all(timing[key] == doc[key] for key in ("development", "recoded", "sessions"))
        and timing["trial"] == doc["archive"]
        and len(timing["core"]) == len(doc["archive"]),
        "incorrect time source",
    )
    for row in timing["core"]:
        ensure(
            set(row) == set(r.METHODS)
            and all(
                set(c) == set(FIELDS)
                and all(type(t) is int for t in c.values())
                and 0 < c["plan"] < c["total"]
                for c in row.values()
            ),
            "invalid per-session time",
        )
    if raw is not None:
        ensure(clock(doc, raw) == timing, "measured clock source changed")


def row(mode, c):
    return [
        NAMES[mode],
        *[c[k] for k in COLUMNS],
        f"{c['target']}/{c['choices']}",
        c["switched"],
        c["possible"],
        c["supported"],
    ]


def load(path, name):
    return json.loads((path / (name + ".json")).read_bytes())


def count_deltas(seq):
    return f"{sum(d < 0 for d in seq)}／{seq.count(0)}／{sum(d > 0 for d in seq)}"


def matched(lines, sessions, trials):
    lines += [
        "## 同一套房間逐一比較",
        "",
        "每個方向要求的起點與提案池相同，方法可以選不同的房間。每套包含 64 個適用範圍的要求。每列的差是左減右。分布依序是負、零、正。",
    ]
    pairs = [("turn", "restart"), ("turn", "visible"), ("separate", "turn")]
    rows = []
    for a, b in pairs:
        for key, title in zip(COLUMNS[1:8], HEADERS[2:9], strict=True):

            def delta(groups, a=a, b=b, key=key):
                return [group[a][key] - group[b][key] for group in groups.values()]

            small, big = delta(sessions), delta(trials)
            ensure(sum(small) == sum(big), "different matched effects")
            rows.append(
                [NAMES[a] + "減" + NAMES[b], title, sum(small), count_deltas(small), count_deltas(big)]
            )
    table(lines, ["比較", "項目", "合計差", "按套", "按要求"], rows)
    lines.append("每格依序為答對、答錯、保留、房間、動作、開成。")
    table(
        lines,
        ["套", *[NAMES[m] for m in r.METHODS]],
        [
            [
                h,
                *[
                    "／".join(
                        str(item[m][k]) for k in ("correct", "wrong", "unknown", "rooms", "moves", "hits")
                    )
                    for m in r.METHODS
                ],
            ]
            for h, item in sessions.items()
        ],
    )


def summarize(doc, lines):
    joint = defaultdict(Counter)
    trials = defaultdict(dict)
    sessions = defaultdict(lambda: defaultdict(Counter))
    needed = defaultdict(list)
    for h, v, start, link, m, _, _, c in r.series(doc):
        joint[v, m].update(c)
        if v in r.CORE:
            joint["core", m].update(c)
            key = (h, v, start, link)
            trials[key][m] = c
            sessions[h][m].update(c)
            if c["supported"]:
                needed[m].append(c["dwell"])
        elif v[0]:
            joint[v, m, c["switched"]].update(c)
    table(lines, HEADERS, [row(m, joint["core", m]) for m in r.METHODS])
    if doc["development"]:
        return
    lines += [
        "## 保留到最後的依據",
        "",
        "只數已回答，而且在兩窗和一次變動的模型下仍可推出相同方向的要求。下限為零表示不用再限制哪一回必須停止改變。",
    ]
    table(
        lines,
        ["方法", "支持數", "零", "最短", "中位", "最長", "所有尾長與次數"],
        [
            [
                NAMES[m],
                len(needed[m]),
                needed[m].count(0),
                min(needed[m], default="—"),
                median(needed[m]) if needed[m] else "—",
                max(needed[m], default="—"),
                "、".join(f"{k} 回 × {n}" for k, n in sorted(Counter(needed[m]).items())) or "—",
            ]
            for m in r.METHODS
        ],
    )
    lines += [
        "## 超出假設時",
        "",
        "先列所有要求。第二張表只分析有方向或顏色變動的兩種情境，依是否實際走過改變後的房間分開。恰好在變動回合結束時回答者，依變動後的真值計分，列為未試新房間。",
    ]
    table(
        lines,
        ["條件", *HEADERS],
        [[FAULTS[v[1]], *row(m, joint[v, m])] for v in r.STRESS for m in r.METHODS],
    )
    table(
        lines,
        ["條件", "新房間", *HEADERS],
        [
            [FAULTS[v[1]], ("已試" if seen else "未試"), *row(m, joint[v, m, seen])]
            for v in r.STRESS
            if v[0]
            for seen in (0, 1)
            for m in r.METHODS
        ],
    )
    matched(lines, sessions, trials)
    lines += [
        "## 適用範圍的每種條件",
        "",
        "變動欄為反轉發生在哪一回結束。每列各有 32 套、兩個初始方向和兩個目標連接詞。",
    ]
    table(
        lines,
        ["變動", "錯報", *HEADERS],
        [[v[0] or "固定", FAULTS[v[1]], *row(m, joint[v, m])] for v in r.CORE for m in r.METHODS],
    )


def compose(path):
    lines = [
        "# 複查中方向可能改變時的逐項結果",
        "",
        "[設計](REASSESS_PROTOCOL.md) · [計分](REASSESS_MEASURES.md) · [開發修正](REASSESS_CORRECTION.md) · [說明](REASSESS.md)",
        "",
        "開成是實際達成房間指令的次數。顛倒只計算真正收到的誤報。空集依各方法自身判斷，相容和支持則以兩窗及至多一次變動重算。第二種編碼用於核對，答題數只列一次。",
        "",
        "## 開發組的適用範圍",
    ]
    summarize(load(path, "reassess-dev-1"), lines)
    lines.append("## 正式組的適用範圍")
    summarize(load(path, "reassess-full-1"), lines)
    lines += [
        "## 主機牆鐘",
        "",
        "只統計正式適用範圍。兩次編碼分開列出。外層含內層。逐套計算該法耗時減重來耗時，分布依序是負、零、正。計時範圍與誤差見[計分說明](REASSESS_MEASURES.md)。",
    ]
    times = []
    for k in (1, 2):
        t = load(path, f"reassess-cost-full-{k}")["core"]
        for m in r.METHODS:
            record = [k, NAMES[m]]
            for f in FIELDS:
                record += [
                    f"{sum(s[m][f] for s in t) / 1e9:.6f}",
                    count_deltas([s[m][f] - s["restart"][f] for s in t]),
                ]
            times.append(record)
    table(lines, ["編碼", "方法", "內層秒", "相對重來", "外層秒", "相對重來"], times)
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("--time-logs", type=Path)
    args = p.parse_args()
    if args.time_logs:
        for group in ("dev", "full"):
            for n in (1, 2):
                tag = f"reassess-{group}-{n}"
                path = args.time_logs / (tag + ".times")
                doc = load(args.evidence, tag)
                out = args.evidence / f"reassess-cost-{group}-{n}.json"
                ensure(not out.exists(), "refusing to replace timings")
                item = clock(doc, path)
                verify_clock(doc, item, path)
                write(out, item)
    else:
        print(compose(args.evidence), end="")
