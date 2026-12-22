"""Render scored inquiries, matched sets and separate transfer diagnostics."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import reconfirm_eval as r
import reconfirm_transfer as t
from receiver_tables import table

PROMPT = dict(
    carry="沿用", learn="補學", strict="信回報", first="首題", focus="先看連接詞", split="看成敗"
)
STATE = dict(same="沒變", order="語序", markers="顏色", both="兩者")
FAULT = dict(clean="沒錯", isolated="單錯", run="連錯", twice="兩段連錯", during="中途反轉")
TASK = dict(motion="MHEALTH", pamap="PAMAP2", electric="用電", later="後段用電")
PHASE = {k: FAULT.get(k, "適用範圍") for k in t.BANDS}


def trial_row(m, x):
    return [
        PROMPT[m],
        x["n"],
        x["correct"],
        x["wrong"],
        x["unknown"],
        x["empty"],
        x["rooms"],
        x["moves"],
        x["hits"],
        x["scans"],
        x["reports"],
        x["flipped"],
        f"{x['target']}/{x['choices']}",
        x["switched"],
    ]


HEAD = [
    "方法",
    "要求",
    "正確",
    "錯誤",
    "保留",
    "空集",
    "房間",
    "動作",
    "成功",
    "掃視",
    "回報",
    "反報",
    "選中／有該詞",
    "遇到中途改變",
]


def aggregate(doc, lines):
    valid = defaultdict(Counter)
    all_cases = defaultdict(Counter)
    detail = defaultdict(Counter)
    for h, _, noise, _, mode, _, _, c in r.series(doc):
        band = "valid" if noise in r.VALID else noise
        all_cases[band, mode].update(c)
        if noise in r.VALID:
            valid[h, mode].update(c)
        if c["switched"]:
            detail[mode].update(c)
    lines.append("## 總計與中途改變")
    table(
        lines,
        ["條件", *HEAD],
        [[PHASE[g], *trial_row(m, all_cases[g, m])] for g in t.BANDS for m in r.MODES],
    )
    lines.append("中途反轉組中，以下只數真的走到第五個房間者。早停者仍保留在上表。")
    table(lines, HEAD, [trial_row(m, detail[m]) for m in r.MODES])
    lines.append("## 適用範圍的逐套配對")
    lines.append("")
    lines.append("每套 24 個方向要求。三數依序為答對、房間、動作。差值為同一套的看成敗減首題。")
    rows = []
    for h in range(r.population(False)):

        def show(m, h=h):
            v = valid[h, m]
            return f"{v['correct']}／{v['rooms']}／{v['moves']}"

        rows.append(
            [
                h,
                *[show(m) for m in r.MODES],
                *[valid[h, "split"][k] - valid[h, "first"][k] for k in ("correct", "rooms", "moves")],
            ]
        )
    table(lines, ["套", *[PROMPT[m] for m in r.MODES], "正確差", "房間差", "動作差"], rows)


def transfer(doc, lines):
    lines += [
        "## 把方向用在記憶上",
        "",
        "每組僅用前 32 盤，每盤 38 個單問兩兩組合。各種外部規則與兩個連接詞重用同一批資料。位置由方向以外的學習者決定。單問的間隔補查與兩段回看時取確切時間是不同的操作。",
    ]
    panels = []
    for g, name in enumerate(t.d.NAMES):
        entries = doc["records"][name]
        items = {j["source"] for j in entries}
        if g < 2:
            persons = "、".join(
                ("m" if g == 0 else "p") + str(i + (4 if g == 0 else 1)) for i in sorted(items)
            )
        else:
            persons = "同戶"
        panels.append(
            [
                TASK[name],
                entries[0]["boards"],
                len(entries),
                persons,
                sum(v is not None for j in entries for v in j["positions"]),
                sum(x != y for j in entries for x, y in zip(j["positions"], j["choices"], strict=True)),
                sum(j["duration_reads"] for j in entries),
                sum(j["matrix"]["forward"]["counts"][0]["eligible"] for j in entries),
            ]
        )
    table(
        lines,
        ["資料", "可組盤", "採用盤", "來源", "唯一位置", "位置不符", "補查間隔", "可答組合"],
        panels,
    )
    lines.append(
        "下表的「保留」只算原本能答的題。「誤給」只算不應給出完整答案的題。「取時間」按完整回看逐筆計兩次。不同做法使用同一張盤和同一提問，但停止的時點可能不同。"
    )
    for band in t.BANDS:
        lines.extend(["", "### " + PHASE[band]])
        answers = []
        for name in t.d.NAMES:
            for mode in r.MODES:
                c = doc["totals"][name][band][mode]
                answers.append(
                    [
                        TASK[name],
                        PROMPT[mode],
                        c["n"],
                        c["eligible"],
                        c["correct"],
                        c["wrong"],
                        c["retained"],
                        c["n"] - c["eligible"],
                        c["spurious"],
                        c["reads"],
                    ]
                )
        table(
            lines,
            ["資料", "方法", "合計", "可答", "正確", "錯誤", "保留", "不應答", "誤給", "取時間"],
            answers,
        )


def compose(folder):
    doc = json.loads((folder / "reconfirm-full-1.json").read_bytes())
    extra = json.loads((folder / "reconfirm-transfer-1.json").read_bytes())
    lines = [
        "# 覆核一次先後順序的代價和效果",
        "",
        "[研究結論](RECONFIRM.md) ｜ [事先方案](RECONFIRM_PROTOCOL.md) ｜ [轉用方法](RECONFIRM_TRANSFER.md) ｜ [方向](evidence/reconfirm-full-1.json) ｜ [轉用](evidence/reconfirm-transfer-1.json) ｜ [製表程式](../tools/reconfirm_tables.py)",
        "",
        "只列第一套正式編碼。「空集」是保留中連一種解釋都不符合的次數。「成功」按確實打開房門的結果計。「反報」是試走者實際收到的誤報數。「選中／有該詞」記選中含指定連接詞的題目數與至少有一個提案含該詞的批數。沿用組的 32 個暖身房間不計在額外試走成本。",
        "",
    ]
    aggregate(doc, lines)
    transfer(extra, lines)
    lines.append("## 所有環境與回報組合")
    for g in r.NOISE:
        lines += ["", "### " + FAULT[g]]
        table(
            lines,
            ["改變", *HEAD],
            [[STATE[k], *trial_row(m, doc["totals"][k][g][m])] for k in r.SHIFTS for m in r.MODES],
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(compose(p.parse_args().folder), end="")
