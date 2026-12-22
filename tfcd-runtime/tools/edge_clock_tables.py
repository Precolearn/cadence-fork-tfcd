"""Render all per-person latency distributions, keeping planned delays and clock drift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = {
    "release": "排定至取件",
    "frontend": "取件至前端完成",
    "completion": "排定至前端完成",
    "return_time": "排定至返回",
    "send": "管線寫入",
    "all": "所有秒的回覆",
    "durable": "所有秒的存檔回覆",
    "planned": "排定的緩衝",
    "transport": "前端完成至回覆",
    "change": "確認改變",
    "first": "分段首秒",
    "immediate": "沒有暫留",
    "held": "有暫留",
    "batch_processing": "排定發送至批末回覆",
    "practice": "排定發送至練習回覆",
}
STAGES = {"pilot": "短例", "full": "完整原速"}


def distribution(metrics):
    lines = [
        "| 項目 | 筆數 | 超過 40 ms | 最長連續 | 平均 | p50 | p95 | p99 | p99.9 | 最大 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if set(metrics) != LABELS.keys():
        raise ValueError("unexpected observations")
    for k, label in LABELS.items():
        m = metrics[k]
        count = m["n"]
        if not count:
            lines.append(f"| {label} | 0 | — | — | — | — | — | — | — | — |")
            continue
        samples = [m["total_ns"] / count, *m["p"]]
        values = " | ".join(f"{ns / 1e6:,.4f}" for ns in samples)
        lines.append(f"| {label} | {count:,} | {m['late']:,} | {m['longest']:,} | {values} |")
    return lines


def report(data, source):
    stage = data["plan"]["stage"]
    label = STAGES[stage]
    lines = [
        f"## {label}",
        "",
        f"[{label}的稽核記錄](evidence/{source}-clock-{stage}.json)包括各段時間戳、資料摘要和未取整的奈秒數。",
        "",
        "### 各段時鐘與運算量",
        "",
        "| 段 | 嘗試 | 資料秒 | 有效秒 | RAW 秒 | 一般單調差 ms | UTC 差 ms | 讀鐘夾幅 ms | 送端 CPU 秒 | 收端 CPU 秒 | 休眠請求 | 準時取件但完成逾時 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for part in data["parts"]:
        e = part["entry"]
        time = e["clock"]
        a, b = time["start"], time["stop"]
        raw = e["elapsed_ns"]
        if raw != b[0] - a[3]:
            raise ValueError("RAW bracket mismatch")
        adjusted = b[1] - a[1] - raw
        utc = b[2] - a[2] - raw
        uncertainty = (b[3] - b[0]) + (a[3] - a[0])
        q = e["latency"]
        extra = q["completion"]["late"] - q["release"]["late"]
        if extra < 0:
            raise ValueError("invalid clocks")
        lines.append(
            f"| {e['key']} | {part['attempt']} | {e['slots']:,} | {e['seconds']:,} | {raw / 1e9:,.5f} | "
            f"{adjusted / 1e6:+,.4f} | {utc / 1e6:+,.4f} | {uncertainty / 1e6:,.4f} | "
            f"{time['source_cpu_ns'] / 1e9:,.4f} | {time['host_cpu_ns'] / 1e9:,.4f} | {e['waits']:,} | {extra:,} |"
        )
    lines.extend(["", f"### {label}合計", "", *distribution(data["summary"])])
    for part in data["parts"]:
        e = part["entry"]
        lines.extend(
            [
                "",
                f"### {label} {e['key']}",
                "",
                f"{e['frames']:,} 筆觀察、{e['batches']:,} 批、{e['bytes']:,} 位元組、{e['commits']:,} 次提交、{e['steps']:,} 步練習。",
                "",
                *distribution(e["latency"]),
            ]
        )
    return lines


def render(records, source):
    result, plan = (
        ("BRIEF", "BRIEF_PROTOCOL") if source == "brief" else ("EDGE_CLOCK", "EDGE_CLOCK_PROTOCOL")
    )
    lines = [
        "# 逐秒原速送件與回覆時間分表" if source == "brief" else "# 原速送件與回覆時間分表",
        "",
        f"見[結果與限制]({result}.md)、[事先的量測方案]({plan}.md)與[產生此表的程式](../tools/edge_clock_tables.py)。只列有按時等待的完整段。m 代表 MHEALTH，p 代表 PAMAP2。短例不併入完整原速。",
        "",
        "延遲單位為毫秒。逾時採原數值嚴格大於 40 ms。分位數採排序後向上取整的名次。最長連續按該類別內的順序計算，換人重置。改變、段首等分類有重疊，不可相加。批末回覆採有內容批次的最後一筆觀察。前端完成至回覆以實際產生該批次的時刻為起點，包含傳輸、排程、處理與回讀。",
        "",
        "RAW 秒採兩次讀取組的內側差。一般單調與 UTC 欄為各自經過時間減去 RAW 經過時間。讀鐘夾幅是兩組各自最外側 RAW 讀數的寬度總和。兩端程序的 CPU 時間含啟動與收尾。休眠請求不等於處理器實際喚醒次數。各段紀錄沒有計入換人時的離線稽核。",
    ]
    for item in records:
        lines.extend(["", *report(item, source)])
    return "\n".join(lines) + "\n"


def compose(folder, source="edge"):
    if source not in ("edge", "brief"):
        raise ValueError("unknown wire format")
    records = []
    for stage in STAGES:
        path = folder / f"{source}-clock-{stage}.json"
        if path.exists():
            doc = json.loads(path.read_bytes())
            if doc["plan"]["stage"] != stage:
                raise ValueError("wrong schedule")
            records.append(doc)
    if not records:
        raise ValueError("missing clock observations")
    return render(records, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--source", default="edge", choices=("edge", "brief"))
    options = parser.parse_args()
    print(compose(options.evidence, options.source), end="")
