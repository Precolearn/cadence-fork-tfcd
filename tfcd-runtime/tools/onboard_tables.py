"""Rebuild firmware, forecasting and latency tables for a virtual Cortex-M4."""

import argparse
import json
from pathlib import Path

from receiver_tables import table

NAMES = {
    "release": "取件開始",
    "post": "送入管線",
    "completion": "收到裝置回應",
    "silent": "只回零",
    "burst": "裝置傳送區塊",
    "confirmed_local": "確認秒的裝置回應",
    "start_local": "段首秒的裝置回應",
    "ordinary_local": "普通秒的裝置回應",
    "frontend": "取件開始至收到回應",
    "turnaround": "送入管線至收到回應",
    "return_time": "完成轉送或收到零",
    "send": "檢查與轉送區塊",
    "all": "主機逐秒回覆",
    "first": "段首回覆",
    "change": "確認回覆",
    "immediate": "當秒送出的回覆",
    "held": "其餘延後的回覆",
    "planned": "計畫等候",
    "publish_cost": "到發送點後收到區塊",
    "transport": "收到區塊至主機回覆",
    "batch_processing": "每批最後一秒的處理",
    "durable": "完成存檔回覆",
    "practice": "模擬練習回覆",
}


def distribution(lines, stats):
    rows = []
    if set(stats) != NAMES.keys():
        raise ValueError("incomplete onboard measurement")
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


def prediction_tables(lines, folder):
    def read(tag):
        return json.loads((folder / (tag + ".json")).read_bytes())

    quiet = read("onboard-quiet")
    quick = read("onboard-clock-quick")
    lines.extend(
        [
            "## 同一份資料只計一次",
            "",
            "[一般版](evidence/onboard-quiet.json)與[量測版](evidence/onboard-clock-quick.json)先以相同 19 份資料不等待重播。此段使用前者。各份資料會重開裝置，前端的進度繼續，裝置內的預測器從空白開始。一段有確認的紀錄會有一個無法核對的末次預測。沒有確認的段不另外扣分母。間隔與狀態用同一批後繼計分。",
        ]
    )
    rows = []
    effects = []
    wire = []
    for p, q in zip(quiet["parts"], quick["parts"], strict=True):
        k = p["key"]
        e = q["entry"]
        c = p["score"]
        if k != e["key"] or c != e["score"] or p["normal_hash"] != e["normal_hash"]:
            raise ValueError("different probe predictions")
        wire.append(
            [
                k,
                p["frames"] * 28 + 8,
                e["bytes"],
                p["wire_bytes"],
                e["extra"],
                p["bursts"],
                p["device"]["stack"],
                e["device"]["stack"],
            ]
        )
        rows.append(
            [
                k,
                p["seconds"],
                e["segments"],
                c["events"],
                c["scored"],
                c["common"],
                c["parent"],
                c["chosen"],
                c["chosen"] - c["parent"],
                c["short"],
                c["overall_band"],
                c["correct_band"],
            ]
        )
        effects.append(
            [
                k,
                c["active"],
                c["switched"],
                c["gain"],
                c["loss"],
                c["added"],
                c["replaced"],
                c["enabled"],
                c["disabled"],
                c["removed"],
                c["peak"],
            ]
        )

    def summarize(records, keep=0):
        for prefix, label in (("m", "穿戴一"), ("p", "穿戴二"), ("", "合計")):
            subset = [row for row in records if row[0][:1] in ("m", "p") and row[0].startswith(prefix)]
            records.append(
                [
                    label,
                    *[
                        (max if i >= len(records[0]) - keep else sum)(row[i] for row in subset)
                        for i in range(1, len(records[0]))
                    ],
                ]
            )

    summarize(rows)
    summarize(effects, 1)
    summarize(wire, 2)
    table(
        lines,
        [
            "段",
            "秒",
            "分段",
            "確認",
            "可評",
            "全體",
            "單步",
            "分支法",
            "差",
            "猜兩秒",
            "全體間隔",
            "單步間隔",
        ],
        rows,
    )
    lines.append(
        "採用計入與單步預測相同的選擇。換答只計兩者不同。改對和改錯分別計一方答對的次數。若兩者都錯，仍計一次換答。其餘各欄統計全部確認引起的分支調整，包含之後沒有可評後繼的時刻。峰值只取最大。"
    )
    table(
        lines,
        ["段", "採用", "換答", "改對", "改錯", "新增", "替換", "啟用", "暫停", "移除", "峰值"],
        effects,
    )
    lines.append(
        "原始、逐秒、一般三欄以位元組計，均含各自的表頭和協定結尾。零為額外的取樣回覆數，亦為額外位元組數。不含模擬器外層命令或診斷。區塊數含結尾。兩版堆疊為這一輪覆寫深度的最大值。"
    )
    table(lines, ["段", "原始", "逐秒", "一般", "零", "區塊", "一般堆疊", "量測堆疊"], wire)
    lines.extend(
        [
            "## 測試資料與人工反例",
            "",
            "這組的 1,024 秒穿戴紀錄和上面的第一人有重疊。其餘多為人工輸入。狀態和等待的比較以可核對的後繼為分母。空白代表該項不適用。量測版的零回覆另計。",
        ]
    )
    a = read("onboard-normal-1")["checks"]
    b = read("onboard-probe-1")["checks"]
    rows = []
    for k, t in a.items():
        if t["status"]:
            continue
        c = t["score"]
        rows.append(
            [
                k,
                t["frames"],
                t["seconds"],
                t["transmitted"],
                b[k]["extra"],
                c["scored"],
                c["parent"],
                c["chosen"],
                c["correct_band"],
                t["stack"],
                b[k]["stack"],
            ]
        )
    table(
        lines,
        ["輸入", "取樣", "秒", "一般 B", "零", "可評", "單步", "分支法", "間隔", "一般堆疊", "量測堆疊"],
        rows,
    )


def compose(folder):
    lines = [
        "# 感測端學習、通訊與回覆時間",
        "",
        "[結果及限制](ONBOARD.md) ｜ [固定方案](ONBOARD_PROTOCOL.md) ｜ [製表程式](../tools/onboard_tables.py)",
        "",
        "使用主機的原始單調時鐘計秒。一般單調和 UTC 是各自經過時間減 RAW 的毫秒差值，讀鐘夾幅為兩次外側讀數包夾的額外毫秒。主機送端、QEMU 與主機收端的程序 CPU 秒含開機及收尾，不是板上運算量。休眠請求為主機排定時使用，WFI 是程式在收資料時發出的等待要求，兩者都無法換算成耗電或實際喚醒數。堆疊列出執行後檢查到的覆寫深度，單位為位元組。",
        "",
        "下方時間分布單位為毫秒。依每組未四捨五入的值計算超過 40 ms 的次數和最長連續次數。分位數排序後往上取整，跨人重置連續次數。m 代表 MHEALTH，p 代表 PAMAP2。裝置時間由主機測量，含作業系統、管線與模擬器。每筆取樣先等待一個零或一個完整區塊。結尾只計入檢查轉送和有尾批的相關回覆。完整秒的排定點取最後一筆取樣。存檔按第一次收到包含該秒的確認計算。分組最長連續次數限於該組內相鄰的觀察。",
        "",
        "對每個有效秒，主機回覆時間等於計畫等候、從排定發送點到收到區塊、收到區塊至主機回覆三者之和。傳送一批時其中各秒共用前端回應，逐秒計入。每批最後一秒的處理從排定發送點開始算。各列的統計量取自不同分布，不能直接加總分位數。",
        "",
    ]
    prediction_tables(lines, folder)
    for stage, title in (("pilot", "原速短例"), ("full", "全程原速")):
        name = "onboard-clock-" + stage + ".json"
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
                    f"{e['wire_bytes']:,}",
                    f"{e['extra']:,}",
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
                "一般 B",
                "零 B",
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
