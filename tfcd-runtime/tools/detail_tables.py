"""Rebuild event, calibration and chronology tables for the two layouts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import detail_eval as trial
from receiver_tables import table

NAMES = dict(motion="MHEALTH", pamap="PAMAP2", electric="分電表", later="後續用電")
MODES = dict(
    coarse="只看等級",
    first="任取第一",
    two="最多查二筆",
    adaptive="按需回查",
    all="先看八筆",
    shifted="換碼不校準",
    calibrated="校準再回查",
    literal="照文字順序",
)
METHODS = dict(fixed="原序", skip="略過無效項目", active="主動挑選")


def calibration(doc, lines):
    lines.extend(
        [
            "## 重看同一筆已指認的資料",
            "",
            "第一筆後與第二筆後列可能的重排數。次數分布和還原數均包含所有 144 種排列。成本是每次遇到這種換碼時重新定位的參照數，沒有逐題重複計費。完整路徑見原始 JSON。",
        ]
    )
    cells = []
    for kind, name in (("wear", "穿戴"), ("meter", "分電表")):
        row = doc["calibration"][kind]
        for m in trial.METHODS:
            trials = row["methods"][m]

            def left(t, i):
                return t["choices"][i][1] if len(t["choices"]) > i else t["remaining"]

            def distribution(ns):
                return "、".join(f"{a} × {n}" for a, n in sorted(Counter(ns).items()))

            cells.append(
                [
                    name,
                    METHODS[m],
                    len(row["references"]),
                    distribution(left(t, 0) for t in trials),
                    distribution(left(t, 1) for t in trials),
                    distribution(t["count"] for t in trials),
                    sum(t["anchors"] for t in trials),
                    sum(t["restored"] for t in trials),
                ]
            )
    table(
        lines,
        [
            "訓練來源",
            "選法",
            "可用參照",
            "第一筆後",
            "第二筆後",
            "參照次數 × 排列數",
            "復原參照",
            "復原形色組合",
        ],
        cells,
    )


def layout(doc, name, lines):
    lines.extend(
        [
            f"## {name}",
            "",
            f"位置種子從 {doc['seed']:,} 開始，換碼從第 {doc['start']} 種開始。分電表前段和後續區間分列。每盤各 38 項單問、1,406 項雙問。",
        ]
    )
    basic = []
    scores = []
    usage = []
    ordered = []
    for k in trial.NAMES:
        row = doc["results"][k]
        t = row["totals"]
        basic.append(
            [
                NAMES[k],
                *[
                    f"{t[field]:,}"
                    for field in (
                        "boards",
                        "none",
                        "unique",
                        "tie",
                        "coarse_ties",
                        "split",
                        "resolved",
                        "same_extreme",
                        "changed",
                    )
                ],
            ]
        )
        for m in trial.MODES:
            s = row["scores"][m]
            kind = [NAMES[k], MODES[m]]
            scores.append(
                [
                    *kind,
                    *[
                        f"{s[field]:,}"
                        for field in (
                            "correct",
                            "wrong",
                            "declined",
                            "abstain",
                            "empty_choice",
                            "tied_choice",
                            "saved",
                        )
                    ],
                ]
            )
            usage.append(
                [
                    *kind,
                    *[
                        f"{s[field]:,}"
                        for field in ("reads", "constant", "early", "budget", "tie", "plans", "steps")
                    ],
                ]
            )
        for m in (*trial.MODES, "literal"):
            c = row["pairs"][m]
            total = c["forward"] + c["backward"]
            ordered.append(
                [
                    NAMES[k],
                    MODES[m],
                    f"{total:,}",
                    *[
                        f"{c[field]:,}"
                        for field in ("correct", "wrong", "declined", "spurious", "abstain", "time_reads")
                    ],
                ]
            )
    table(
        lines,
        [
            "來源",
            "盤",
            "無候選",
            "唯一",
            "同長",
            "同級",
            "同級不全同長",
            "同級可解",
            "不同長仍並列",
            "校準後決策不同",
        ],
        basic,
    )
    lines.append(
        "單問以實際間隔為準。前三個數字合計是唯一答案數。正確保留表示無候選或最優者同長時未執行。舊並列轉對是正確數的一部分。"
    )
    table(
        lines,
        ["來源", "做法", "正確", "答錯", "沒答", "正確保留", "空卻選", "同長卻選", "舊並列轉對"],
        scores,
    )
    lines.append(
        "定值指等級只能是二，提早停指至少兩筆已在可行邊界。兩者都可確認無解。額滿代表仍不能確定。查後並列表示讀完該組仍無解。八筆組只列總數，以上原因沒有另計。"
    )
    table(
        lines, ["來源", "做法", "取件", "定值", "提早停", "額滿", "查後並列", "有行走", "動作數"], usage
    )
    lines.append(
        "雙問沿用單問結果。可答須兩者各有唯一答案且指向不同位置。照文字順序採用按需回查的單項結果。每個完整回答另計兩個事件區間的查閱，不含上述單項回查。另保留請求順序、正反方向、同一筆或無解的計數於 JSON。"
    )
    table(
        lines, ["來源", "做法", "可答", "正確", "答錯", "沒答", "無解卻答", "正確保留", "查時間"], ordered
    )


def compose(folder):
    doc, other = (json.loads((folder / f"detail-{i}.json").read_bytes()) for i in (1, 2))
    lines = [
        "# 按需回查、換碼與順序的核對",
        "",
        "[解讀](DETAIL.md) ｜ [事先方案](DETAIL_PROTOCOL.md) ｜ [第一種位置](evidence/detail-1.json) ｜ [再換位置](evidence/detail-2.json) ｜ [製表程式](../tools/detail_tables.py)",
        "",
    ]
    calibration(doc, lines)
    layout(doc, "首次洗牌", lines)
    layout(other, "再次洗牌", lines)
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(compose(p.parse_args().evidence), end="")
