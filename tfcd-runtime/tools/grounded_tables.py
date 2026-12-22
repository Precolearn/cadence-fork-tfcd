"""Reproduce descriptive gSCAN, inquiry and memory tables from the evidence."""

import argparse
import json
from pathlib import Path
from statistics import mean

from receiver_tables import table

TITLES = {"compositional_splits": "組合切分", "target_length_split": "長度切分"}
METHODS = {"compose": "組合", "fixed": "絕對大小", "basic": "去修飾", "table": "查表"}
MODES = {"shuffle": "隨機", "vocabulary": "補詞", "contrast": "消歧"}
DOMAINS = {"motion": "MHEALTH", "pamap": "PAMAP2", "electric": "分電表"}
TRANSFER = {
    "reuse": "沿用",
    "one": "單例",
    "blank": "空白",
    "fixed": "絕對大小",
    "changed": "換碼",
    "retaught": "再教",
}


def load(path, name):
    return json.loads((path / (name + ".json")).read_bytes())


def commas(*values):
    return [f"{v:,}" for v in values]


def grounded(path, lines):
    first = load(path, "grounded-1")
    other = load(path, "grounded-2")
    replay = load(path, "grounded-attributes")
    lines.extend(
        [
            "## 完整訓練和新題",
            "",
            "[原順序](evidence/grounded-1.json)與[逆序換碼](evidence/grounded-2.json)比較每筆回覆。另一次[改用文字欄重建](evidence/grounded-attributes.json)用相同任務檢查詞序和錯配指令。dev 是開發集。重複指整個可見輸入在訓練出現過。新順序只表示從未看過這一整串詞。較長指超過訓練最長動作數。各欄可重疊。",
            "",
        ]
    )
    timing = []
    for key, title in TITLES.items():
        corpus = first["series"][key]
        train = corpus["training"]
        attr = replay["series"][key]["groups"]
        lines.extend(
            [
                "### " + title,
                "",
                f"接收 {train['learned']:,} 筆示範，拒收 {sum(train['rejected'].values())} 筆。共有 {train['sentences']:,} 種句子、{train['tokens']} 個詞、{train['visible']:,} 種輸入。示範最長 {train['max_steps']} 步。模型 {train['model']['bytes']:,} 位元組，另做查表對照用 {train['table_rows']:,} 列、{train['table']['bytes']:,} 位元組。",
            ]
        )
        inputs = []
        by_method = []
        controls = []
        for group, res in corpus["groups"].items():
            c = attr[group]
            inputs.append(
                [
                    group,
                    *commas(
                        res["n"],
                        res["novel"],
                        res["duplicate"],
                        res["unknown"],
                        res["long"],
                        res["max_steps"],
                        res["steps"],
                    ),
                ]
            )
            for name, label in METHODS.items():
                m = res["methods"][name]
                by_method.append(
                    [
                        group,
                        label,
                        *commas(
                            m["exact"],
                            m["right_cell"],
                            m["declined"],
                            m["wrong"],
                            m["novel_exact"],
                            m["long_exact"],
                        ),
                    ]
                )
            lag = c["lag"]
            controls.append(
                [
                    group,
                    *commas(
                        c["n"],
                        c["reordered"],
                        c["identical"],
                        lag["total"],
                        c["lag_different"],
                        lag["cell"],
                        lag["exact"],
                    ),
                ]
            )
        table(lines, ["組別", "筆數", "新順序", "重複", "未知詞", "較長", "最長步數", "合計步數"], inputs)
        lines.append("完整吻合、拒答與錯答之和即為該組筆數。目標正確另計，查表法使用組合法找到的目標。")
        table(
            lines,
            ["組別", "方法", "完整吻合", "目標正確", "拒答", "錯答", "新順序吻合", "較長吻合"],
            by_method,
        )
        lines.append(
            "倒序只改題目的詞序，答案一致要求預測目標和動作均與原來相同。錯配使用同組上一題的指令，略過各組第一筆。只在「指令改變」的筆數內確實換了字串，其餘對照仍是同一句。"
        )
        table(
            lines,
            [
                "組別",
                "筆數",
                "詞序改變",
                "答案一致",
                "錯配分母",
                "指令改變",
                "錯配目標正確",
                "錯配動作吻合",
            ],
            controls,
        )
        for n, report in enumerate((first, other), 1):
            costs = report["timing_ns"][key]
            row = [title, n]
            for field in ("cpu", "wall"):
                row.extend(
                    [
                        f"{costs['train'][field] / 1e9:.3f}",
                        f"{sum(x[field] for group, x in costs.items() if group != 'train') / 1e9:.3f}",
                    ]
                )
            timing.append(row)
    lines.extend(
        [
            "### 建模與預測秒數",
            "",
            "原順序為第 1 輪，逆序換碼為第 2 輪。建模包含生成查表對照和兩種檔案。預測同時計算四法，含開發題及壓縮輸出，不含核分與原始資料轉錄。",
        ]
    )
    table(lines, ["切分", "輪次", "建模 CPU 秒", "預測 CPU 秒", "建模經過秒", "預測經過秒"], timing)


def inquiry(path, lines):
    first = load(path, "scene-1")
    lines.extend(
        [
            "## 每次只向教師索取一個示範",
            "",
            "[第一輪](evidence/scene-1.json)與[重做](evidence/scene-2.json)的非計時內容相同。每格使用 12 個種子，各自評估同一開發集。百分比按種子平均，正確最高、最低是範圍端點。詞數指已觀察的不同詞碼，檔案只算儲存模型。新句欄是各種子新句命中合計除以新句總量，非獨立樣本。時間只取第一輪，每種子平均 CPU 毫秒，備選分析與累計選題分列，不含索取、更新、存讀檔與評分。",
            "",
        ]
    )
    for key, title in TITLES.items():
        group = first["series"][key]
        n = group["count"]
        lines.extend([f"### {title}的開發集", "", f"每次評估 {n:,} 題。"])
        results = []
        costs = []
        pairs = []
        for cut in first["sizes"]:
            bucket = {}
            for method, label in MODES.items():
                cases = [s["methods"][method] for s in group["seeded"]]
                batch = [s["checkpoints"][str(cut)] for s in cases]
                solved = [100 * c["exact"] / n for c in batch]
                bucket[method] = solved
                novel = sum(c["novel"] for c in batch)
                right = sum(c["novel_exact"] for c in batch)
                results.append(
                    [
                        cut,
                        label,
                        f"{mean(solved):.2f}",
                        f"{min(solved):.2f}",
                        f"{max(solved):.2f}",
                        f"{100 * mean(c['cell'] for c in batch) / n:.2f}",
                        f"{100 * mean(c['declined'] for c in batch) / n:.2f}",
                        f"{100 * mean(n - c['exact'] - c['declined'] for c in batch) / n:.2f}",
                        f"{right:,}／{novel:,}",
                    ]
                )
                costs.append(
                    [
                        cut,
                        label,
                        f"{mean(c['accepted'] for c in batch):.2f}",
                        f"{mean(c['tokens'] for c in batch):.2f}",
                        f"{mean(c['size'] for c in batch):.1f}",
                        f"{mean(c['times']['prepare'] for c in cases) / 1e6:.3f}",
                        f"{mean(c['times']['select'][str(cut)] for c in cases) / 1e6:.3f}",
                    ]
                )
            for opponent in ("shuffle", "vocabulary"):
                deltas = [x - y for x, y in zip(bucket["contrast"], bucket[opponent], strict=True)]
                pairs.append(
                    [
                        cut,
                        MODES[opponent],
                        sum(x > 0 for x in deltas),
                        deltas.count(0),
                        sum(x < 0 for x in deltas),
                        f"{mean(deltas):+.2f}",
                        f"{min(deltas):+.2f}",
                        f"{max(deltas):+.2f}",
                    ]
                )
        table(
            lines,
            ["請教", "策略", "正確 %", "最低", "最高", "目標正確 %", "拒答 %", "錯答 %", "新句對／總"],
            results,
        )
        lines.append("逐一對同個候選池計算消歧法減另一策略的正確率，單位為百分點。")
        table(lines, ["請教", "對照", "消歧勝", "平", "消歧敗", "差異平均", "最低", "最高"], pairs)
        table(lines, ["請教", "策略", "接收", "詞數", "位元組", "備選 ms", "選題 ms"], costs)


def transfer(path, lines):
    data = load(path, "memory-scene-1")
    lines.extend(
        [
            "## 從物件名稱到事件查詢",
            "",
            "[原始計數](evidence/memory-scene-1.json)與[重做](evidence/memory-scene-2.json)逐項核對。每盤 38 題，分成空、一項、多項並列與多項且可唯一比較四類。時間不同指極值等級並列中出現不同實際間隔的題數。",
        ]
    )
    counts = []
    cases = []
    ties = []
    for mode, label in DOMAINS.items():
        record = data["results"][mode]
        qty = record["counts"]
        counts.append(
            [
                label,
                *commas(
                    sum(map(len, record["pointers"].values())),
                    qty["boards"],
                    38 * qty["boards"],
                    qty["none"],
                    qty["one"],
                    qty["ties"],
                    qty["separate_times"],
                    qty["unique"],
                ),
            ]
        )
        for method, desc in TRANSFER.items():
            e = record["methods"][method]
            cases.append(
                [
                    label,
                    desc,
                    *commas(
                        qty["unique"],
                        e["right"],
                        e["wrong"],
                        e["declined"],
                        e["unknown"],
                        e["single_right"],
                        e["empty_choice"],
                    ),
                ]
            )
            ties.append(
                [
                    label,
                    desc,
                    *commas(
                        qty["ties"], e["tie_ambiguous"], e["tie_unknown"], e["tie_other"], e["tie_choice"]
                    ),
                ]
            )
    table(lines, ["來源", "指認", "盤", "總題", "空", "一項", "並列", "時間不同", "唯一比較"], counts)
    lines.append(
        "正確、錯答與拒答僅評多項且極值唯一的題。未知詞為拒答的子集。最後兩欄另用單項或空的題數作分母。"
    )
    table(
        lines, ["來源", "方法", "唯一比較", "正確", "錯答", "拒答", "未知詞", "單項正確", "空卻選"], cases
    )
    lines.append("並列時應能指出仍有多個合格項目。缺詞、無其他解或仍然選邊都分開記。")
    table(lines, ["來源", "方法", "並列", "指出歧義", "未知詞", "其他未選", "錯選"], ties)


def compose(path):
    lines = [
        "# 場景學習與轉用到感測記憶的計數",
        "",
        "見[主要結果](GROUNDED.md)、[等額提問](SCENE_INQUIRY.md)、[感測遷移](MEMORY_SCENE.md)與[製表程式](../tools/grounded_tables.py)。",
        "",
    ]
    grounded(path, lines)
    inquiry(path, lines)
    transfer(path, lines)
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    args = p.parse_args()
    print(compose(args.evidence), end="")
