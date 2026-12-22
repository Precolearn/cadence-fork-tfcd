"""Render every original window and decompose reception latency. No filtering."""

import argparse
import json
from pathlib import Path

import brief_energy
import wire_energy


def table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |", "|---|" + "---:|" * (len(columns) - 1)])
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("incorrect reporting fields")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def latency(group, tag, kind, windows):
    rows = []
    for w in windows:
        for index, first, change, frame, delta, finish in w["result"]["history"]:
            if dict(all=True, changes=change, segments=first)[group]:
                source = (25 * index - 1) * wire_energy.D
                due = (frame - 1) * wire_energy.D
                rows.append(
                    (
                        finish - source,
                        (due - source) // 1000000000,
                        delta,
                        finish - due - delta,
                        finish - due,
                    )
                )
    age, wait, offset, calculation, release = zip(*rows, strict=True)

    def late(xs):
        return sum(x > wire_energy.D for x in xs)

    def worst(xs):
        return f"{max(xs) / 1e6:,.3f}"

    return [
        tag,
        kind,
        len(age),
        late(age),
        worst(age),
        sum(x > 0 for x in wait),
        max(wait),
        worst(offset),
        late(offset),
        worst(calculation),
        worst(release),
        late(release),
    ]


def compose(folder, source):
    brief = source == "brief"
    stem = "BRIEF" if brief else "EDGE"
    title = "逐秒摘要" if brief else "分批傳送"
    plans = brief_energy.PLANS if brief else wire_energy.PLANS
    lines = [
        f"# {title}的主機電量與回覆時間",
        "",
        f"見[結論與適用範圍]({stem}_ENERGY.md)、[事先方案]({stem}_ENERGY_PROTOCOL.md)、[電表檢核](PAIRED_CLOCK.md)與[製表程式](../tools/receiver_tables.py)。每個組別各自以 A、B、B、A、B、A、A、B 的順序測八窗，組名附上輪次，點選即可查閱原始摘要。每窗分開列出，所有異常都保留。",
        "",
        "## 電量與時鐘",
        "",
        "CPU 封裝能量單位為焦耳。變化為 B 的總量除以 A 的總量再減一。任一窗不合格就不報該組比率。「外」為 Linux 一般單調時鐘與原始單調時鐘差異超過診斷門檻的窗數，和 Windows 計數器、EMI、原始時鐘的合格判定分開。",
    ]
    bounds = []
    windows = []
    costs = []
    times = {"all": [], "changes": [], "segments": []}
    for mode, kinds in plans.items():
        trials = (1, 2) if not brief and mode in ("frames", "seconds") else (1,)
        for n in trials:
            name = f"{mode}-{n}"
            file = f"{source}-{name}.json"
            d = json.loads((folder / file).read_bytes())
            a = d["analysis"]
            pairs = list(zip(d["windows"], a["windows"], strict=True))
            change = f"{(1 / a['sum_ratio'] - 1) * 100:+.2f}%" if a["valid"] else "不報"
            item = [f"[{name}](evidence/{file})"]
            for letter, kind in zip("AB", kinds, strict=True):
                group = [u for u, v in pairs if u["engine"] == kind]
                energy = [v["joules"] for u, v in pairs if u["engine"] == kind]
                item.extend([f"{sum(energy):,.3f}", f"{min(energy):,.3f}–{max(energy):,.3f}"])
                r = group[0]["result"]
                cpu = sum(u["result"]["cpu_ns"] for u in group) / 4e9
                child = sum(u["result"]["child_ns"] for u in group) / 4e9
                wall = sum(u["guest_ns"] for u in group) / 4e9
                t = r["timing"]
                wake = sum(u["result"]["timing"].get("wakes", 0) for u in group)
                costs.append(
                    [
                        name,
                        letter + " · " + kind,
                        f"{wall:.5f}",
                        f"{cpu:.5f}",
                        f"{child:.5f}",
                        r["count"],
                        r["changes"],
                        r["commits"],
                        r["policy"],
                        t.get("releases", "—"),
                        f"{wake:,}" if t else "—",
                    ]
                )
                if t:
                    for key, rows in times.items():
                        rows.append(latency(key, name, letter, group))
            bounds.append([*item, change, a["adjusted_outside"]])
            for i, (u, v) in enumerate(pairs, 1):
                windows.append(
                    [
                        name,
                        i,
                        "AB"[kinds.index(u["engine"])],
                        f"{v['joules']:,.3f}",
                        f"{u['guest_ns'] / 1e9:.5f}",
                        f"{(v['host_ns'] - u['guest_ns']) / 1e6:+.3f}",
                        f"{(v['meter_ns'] - u['guest_ns']) / 1e6:+.3f}",
                        f"{v['adjusted_delta_ns'] / 1e6:+,.3f}",
                        v["samples"],
                        f"{v['call_max_ns'] / 1e6:.4f}",
                        f"{v['gap_max_ns'] / 1e6:.3f}",
                        ("、".join(v["issues"]) or "通過"),
                    ]
                )
    table(lines, ["組別", "A 總計", "A 範圍", "B 總計", "B 範圍", "B 對 A", "外"], bounds)
    lines += [
        "## 運算和等待成本",
        "",
        "秒數為每窗平均。觀察到取件欄均為單窗數量。控制步是額外模擬練習，取件是排定資料交付數。最後一欄為四窗合計休眠要求，無法據此推算硬體喚醒次數。",
    ]
    table(
        lines,
        [
            "組別",
            "輸入",
            "經過秒",
            "主執行緒秒",
            "轉換子程序秒",
            "觀察",
            "確認",
            "提交",
            "控制步",
            "取件",
            "休眠要求",
        ],
        costs,
    )
    lines += [
        "## 原速一秒一回覆的耗時",
        "",
        "單位為毫秒，逾時採未取整的數值嚴格大於 40 ms。第一對數字從每完整秒最後一筆排定時刻計到回覆。暫存列出等後續資料才發送的秒數與最長等待幾個完整秒。接著從該批排定時刻看取件落差、從取件到回覆的耗時、從該批排定時刻到回覆的整體落差。各欄最大值可來自不同筆。四窗合計，每個完整秒只計一次。確認和段首都是全部回覆的子集。",
        "",
    ]
    for key, label in zip(times, ("全部回覆", "確認變化", "段首"), strict=True):
        lines.append(f"### {label}")
        table(
            lines,
            [
                "組別",
                "端",
                "回覆",
                "逾時",
                "最慢",
                "暫存",
                "最長秒",
                "取件最慢",
                "取件逾時",
                "取後最慢",
                "排定送出至回覆最慢",
                "送出起算逾時",
            ],
            times[key],
        )
    lines += [
        "## 每個窗口",
        "",
        "左起列出 CPU 封裝焦耳與 RAW 經過秒數。Windows 效能計數器、EMI、一般單調時鐘均以各自經過時間減去 RAW，單位為毫秒。讀數為樣本數，呼叫和間隔為讀表最大值，單位為毫秒。",
    ]
    table(
        lines,
        [
            "組別",
            "窗",
            "端",
            "焦耳",
            "RAW 秒",
            "Windows 差",
            "EMI 差",
            "單調差",
            "讀數",
            "呼叫",
            "間隔",
            "品質",
        ],
        windows,
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("source", choices=["wire", "brief"])
    args = parser.parse_args()
    print(compose(args.evidence, args.source), end="")
