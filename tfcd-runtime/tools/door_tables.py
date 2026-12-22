"""Regenerate the complete enrollment and outcome tables from room receipts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import door_eval as ev

NAMES = dict(
    active="主動觀察",
    literal="照文字先後",
    exact="記整句",
    cold="無經驗",
    survey="總是看完",
    presence="只用在場",
    reward="只用成敗",
)
PLACES = dict(four="四門", two="兩門", strict4="嚴格四門", strict2="嚴格兩門")


def total(group):
    return sum((Counter(x["counts"]) for x in group), Counter())


def table(lines, labels, rows):
    lines.append("")
    lines.append("| " + " | ".join(labels.split()) + " |")
    lines.append("|---|" + "---:|" * (len(labels.split()) - 1))
    for row in rows:
        if len(row) != len(labels.split()):
            raise ValueError("invalid column count")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def ratio(c, key):
    return f"{c[key + '_hit']}/{c[key]}"


def size(values):
    return str(min(values)) if min(values) == max(values) else f"{min(values)}–{max(values)}"


def score(v):
    c = total(v)
    return [
        f"{c['hits']}/{c['episodes']}",
        *(ratio(c, k) for k in ("single", "double", "novel", "contrast", "paired")),
        c["unanswered"],
        c["early"],
        c["ambiguous"],
    ]


def compose(path):
    first, other = [json.loads((path / f"doors-full-{i}.json").read_bytes()) for i in (1, 2)]
    ev.agree(first, other)
    groups = {m: [x for x in first["runs"] if x["method"] == m] for m in ev.METHODS}
    lines = [
        "# 試走、語序和轉用的完整分組",
        "",
        "[實驗說明](DOORS.md) ｜ [方法與欄位](DOORS_PLAN.md) ｜ [正式記錄](evidence/doors-full-1.json) ｜ [全換碼](evidence/doors-full-2.json)",
        "",
        "每種方法分開從零學習。開發、正式和換碼回放不相加。以下只用正式第一次。單、雙指題目要求的操作次數。新句是截至本次快照尚未遇過的完整指令。對照題只計兩個名字相同、文字位置相同且兩種連接詞都出現的題。對照組要求一組中每題都正確。各個子集可重疊。",
        "",
        "「未答」是沒有可執行計畫。「早停」是執行還沒完成時，被嚴格評分環境提前終止。「未定」在最後計畫時沒有唯一解釋支持的操作序列，含無對應記憶而直接按路徑長度試走。這些題均計入總題數。",
        "",
        "## 線上學習，答完才更新",
    ]
    rows = []
    for method, g in groups.items():
        c = total(g)
        rows.append(
            [
                NAMES[method],
                f"{c['hits']}/{c['episodes']}",
                ratio(c, "single"),
                ratio(c, "double"),
                ratio(c, "novel"),
                c["unanswered"],
                c["steps"],
                c["turns"],
                c["scans"],
                c["early_scan"],
            ]
        )
    table(lines, "方法 成功 單次 雙次 新句 未答 動作 轉身 觀察轉身 提早出發", rows)
    lines.append("## 主動觀察的每條歷程")
    rows = []
    for r in groups["active"]:
        c = r["counts"]
        rows.append(
            [
                r["h"],
                f"{c['hits']}/64",
                r["curve"].index(1) + 1 if 1 in r["curve"] else "未收斂",
                *[x["counts"]["hits"] for x in r["stages"]],
            ]
        )
    table(
        lines, "編號 線上 首次剩一解 四門4 四門8 四門16 四門32 兩門32 嚴格四門32 嚴格兩門32 四門64", rows
    )
    lines.extend(
        ["後八欄各有 128 題。四門普通題在不同快照重用。判斷收斂用包含兩個方向在內的完整假說數。", ""]
    )
    for k, x in enumerate(groups["active"][0]["stages"]):
        lines.append(f"## {x['checkpoint']} 次經驗後，{PLACES[x['site']]}")
        result = []
        cost = []
        for m, g in groups.items():
            v = [s["stages"][k] for s in g]
            result.append([NAMES[m], *score(v)])
            c = total(v)
            cost.append(
                [
                    NAMES[m],
                    size([s["size"] for s in v]),
                    c["steps"],
                    c["turns"],
                    c["scans"],
                    c["early_scan"],
                    c["toggles"],
                    f"{c['steps'] / c['episodes']:.3f}",
                ]
            )
        table(lines, "方法 成功 單次 雙次 新句 對照題 對照組 未答 早停 未定", result)
        table(lines, "方法 快照B 動作 轉身 觀察轉身 提早出發 開門 每題動作", cost)
    lines.extend(
        [
            "快照只含學習狀態。另存的分詞表、固定規則、房間、工作記憶、程序與稽核軌跡均不在此欄。觀察轉身是計畫前的原地轉身，已包含於轉身與動作。提早出發指觀察轉身少於三次的回合。",
            "",
            "[產表程式](../tools/door_tables.py) ｜ [開發記錄](evidence/doors-dev-1.json) ｜ [開發換碼](evidence/doors-dev-2.json)",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(compose(p.parse_args().evidence), end="")
