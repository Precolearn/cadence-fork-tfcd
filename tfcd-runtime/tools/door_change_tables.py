"""Show changes, reversals and costs separately from unchanged controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import door_change as change
from door_tables import table

LABELS = dict(fixed="固守", fresh="重學", whole="整組重用", parts="分開重用")


def total(group, select=None):
    return sum(
        (
            Counter(x["counts"])
            for r in group
            for i, x in enumerate(r["stages"])
            if i and (select is None or select(r["route"], i))
        ),
        Counter(),
    )


def selection(doc, method, route=None):
    return [
        v
        for v in doc["runs"]
        if v["method"] == method and (v["route"] == route if route else v["route"] != "AAAAA")
    ]


def compose(folder):
    a, b = (json.loads((folder / f"shift-full-{i}.json").read_bytes()) for i in (1, 2))
    change.agree(a, b)
    out = [
        "# 語義改變、返回及復用的分組",
        "",
        "[結果](DOOR_CHANGE.md) ｜ [預定比較](DOOR_CHANGE_PROTOCOL.md) ｜ [原始代碼](evidence/shift-full-1.json) ｜ [換碼](evidence/shift-full-2.json)",
        "",
        "每格為成功題數。每種變化各有十二條歷程，使用相同的房間與題目。第一段在所有方法、同編號的各種路徑都一樣。總數只計其後四段。首八題也是其後四段各取前八題。動作、矛盾與提早出發均用這四段。位元組欄報最大學習快照大小，不含固定程序、字詞表和觀測記錄。",
        "",
        "A 為原有規則，B 只換顏色，D 只換語序，C 兩種都換。每列最前五個分數的分母分別為 384、204、348、252、384。",
        "",
        "## 各段",
    ]
    rows = []
    for route in change.ROUTES:
        for key, label in LABELS.items():
            g = selection(a, key, route)
            c = total(g)
            hits = [sum(r["stages"][i]["counts"]["hits"] for r in g) for i in range(5)]
            rows.append(
                [
                    route,
                    label,
                    *hits,
                    c["hits"],
                    c["first_eight_hit"],
                    c["conflicts"],
                    c["steps"],
                    c["early_scan"],
                    max(z["peak"] for r in g for z in r["stages"]),
                ]
            )
    table(out, "條件 方法 一 二 三 四 五 合計/1188 首八/384 矛盾 動作 提早出發 位元組", rows)
    out.append("## 有變化的五種歷程")
    rows = []
    for title, fn in [
        ("全部", None),
        ("新規則", lambda r, i: r[i] not in r[:i]),
        ("回到見過的規則", lambda r, i: r[i] in r[:i]),
        ("新組合的子集", lambda r, i: i == 3 and r in ("ADCBA", "ABCDA")),
        ("最後回A", lambda r, i: i == 4),
    ]:
        for key, label in LABELS.items():
            c = total(selection(a, key), fn)
            rows.append(
                [
                    title,
                    label,
                    c["hits"],
                    c["episodes"],
                    f"{100 * c['hits'] / c['episodes']:.2f}%",
                    f"{c['first_eight_hit']}/{c['first_eight']}",
                    c["conflicts"],
                    c["steps"],
                    c["early_scan"],
                    c["unanswered"],
                ]
            )
    table(out, "範圍 方法 成功 題數 比率 首八 矛盾 動作 提早出發 未答", rows)
    out.extend(
        [
            "新組合是 ABCDA 和 ADCBA 的第四段。兩項部分各出現過，合起來仍未見。最後回 A 也已計入回到見過的規則。是否曾見過由題目排程判定，當下未必學會或記得。",
            "",
            "## 每個配對編號的成功題數",
        ]
    )
    rows = []
    for h in range(12):
        values = [total([r for r in selection(a, m) if r["h"] == h])["hits"] for m in LABELS]
        rows.append([h, *values, values[3] - values[1], values[3] - values[2]])
    table(out, "編號 固守 重學 整組 分開 分開減重學 分開減整組", rows)
    out.extend(
        ["每欄每列五條歷程，用同一批 99 個不同房間分別嘗試，共 495 題。", "", "## 優先選擇哪些舊解釋"]
    )
    rows = []
    for key, label in LABELS.items():
        c = total(selection(a, key))
        rows.append(
            [
                label,
                c["current"],
                c["whole"],
                c["both"],
                c["one"],
                c["uncertain"],
                c["full"],
                c["archived"],
            ]
        )
    table(out, "方法 當前證據 原有整組 兩部分重組 其中一部分 嘗試前多解 更新後一解 有存舊解釋", rows)
    out.append(
        "前四欄相加每列 5,940。後三欄可重疊。優先選擇只控制下一步怎麼嘗試，不會把其餘相容解釋丟掉。"
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(compose(p.parse_args().evidence), end="")
