"""Report serial interruptions and delays without inventing guest per-frame timing."""

import argparse
import json
from pathlib import Path

from receiver_tables import table

NAMES = {
    "release": "排定到取件",
    "post": "排定到寫入虛擬板的管線",
    "uart": "排定到收到整秒摘要",
    "turnaround": "末筆送入後到收到摘要",
    "send": "摘要轉送給接收器",
    "all": "完整秒回覆",
    "first": "段首回覆",
    "change": "確認變化回覆",
    "transport": "收到摘要到完成回覆",
    "durable": "完成存檔回覆",
    "practice": "模擬練習回覆",
}


def distribution(lines, stats):
    rows = []
    if set(stats) != NAMES.keys():
        raise ValueError("incomplete serial measurement")
    for k, label in NAMES.items():
        m = stats[k]
        if m["n"] == 0:
            rows.append([label, 0, *(["—"] * 8)])
            continue
        rows.append(
            [
                label,
                f"{m['n']:,}",
                f"{m['late']:,}",
                f"{m['longest']:,}",
                *[f"{v / 1e6:,.4f}" for v in [m["total_ns"] / m["n"], *m["p"]]],
            ]
        )
    table(lines, ["項目", "筆數", "超時", "最長連續", "平均", "p50", "p95", "p99", "p99.9", "最大"], rows)


def compose(folder):
    lines = [
        "# 虛擬板串列收發與主機學習的延遲",
        "",
        "[結果及限制](SERIAL.md) ｜ [固定方案](SERIAL_PROTOCOL.md) ｜ [製表程式](../tools/serial_tables.py)",
        "",
        "使用主機的原始單調時鐘計秒。一般單調和 UTC 是各自經過時間減 RAW 的毫秒差值，讀鐘夾幅為兩次外側讀數包夾的額外毫秒。主機送端、QEMU 與主機收端的程序 CPU 秒含開機及收尾，不是板上運算量。休眠請求為主機排定時使用，WFI 是程式在收資料時發出的等待要求，兩者都無法換算成耗電或實際喚醒數。堆疊列出執行後檢查到的覆寫深度，單位為位元組。",
        "",
        "下方時間分布單位為毫秒。依每組未四捨五入的值計算超過 40 ms 的次數和最長連續次數。分位數排序後往上取整，跨人重置連續次數。m 代表 MHEALTH，p 代表 PAMAP2。取樣沒有逐筆的板端應答。前兩列只記錄主機送入，後續以每秒最後一筆取樣為基準。摘要轉送含各段結尾。存檔按每秒第一次收到包含該秒的耐久確認計算。",
        "",
    ]
    for stage, title in (("pilot", "原速短例"), ("full", "全程原速")):
        name = "serial-clock-" + stage + ".json"
        path = folder / name
        if not path.exists():
            continue
        data = json.loads(path.read_bytes())
        lines.extend(["## " + title, "", f"[各段原始計數](evidence/{name})"])
        clocks = []
        guest = []
        for part in data["parts"]:
            e = part["entry"]
            clock = e["clock"]
            t0, t1 = clock["start"], clock["stop"]
            elapsed = e["elapsed_ns"]
            offset = [f"{(t1[i] - t0[i] - elapsed) / 1e6:+,.4f}" for i in (1, 2)]
            clocks.append(
                [
                    e["key"],
                    part["attempt"],
                    e["slots"],
                    e["seconds"],
                    f"{elapsed / 1e9:.5f}",
                    *offset,
                    f"{(t1[3] - t0[0] - elapsed) / 1e6:.4f}",
                ]
            )
            counts = e["device"]
            cpu = [f"{clock[k + '_cpu_ns'] / 1e9:.4f}" for k in ("source", "emulator", "host")]
            guest.append(
                [
                    e["key"],
                    *cpu,
                    f"{e['waits']:,}",
                    f"{counts['requests']:,}",
                    counts["stack"],
                    f"{counts['input']:,}",
                    f"{e['bytes']:,}",
                    e["commits"],
                    e["steps"],
                ]
            )
        table(
            lines,
            ["段", "嘗試", "原始秒", "有效秒", "RAW 秒", "一般單調差", "UTC 差", "讀鐘夾幅"],
            clocks,
        )
        table(
            lines,
            [
                "段",
                "送端秒",
                "模擬器秒",
                "收端秒",
                "休眠請求",
                "WFI",
                "堆疊",
                "輸入 B",
                "摘要 B",
                "提交",
                "練習",
            ],
            guest,
        )
        lines.append("### " + title + "合計")
        distribution(lines, data["summary"])
        for part in data["parts"]:
            e = part["entry"]
            lines.append(f"### {title} {e['key']}")
            distribution(lines, e["latency"])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(compose(p.parse_args().folder), end="")
