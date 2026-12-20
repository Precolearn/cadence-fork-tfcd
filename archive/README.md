# TCFD 01–16 歷史研究

[返回 TFCD 首頁](../README.md) · [舊版 ZIP 下載清單](downloads.md) · [離線回放與驗證](verification.md)

**找目前的 TFCD 0.3.1？** 請看[現行安裝指南](../docs/quickstart.md)。此頁保留較早的 TCFD 研究，舊版編號與現行軟體版本分開計算。

想先看最後一期，直接讀 [第 16 版摘要](original/TCFD-16/report.md) 或 [六頁 PDF](original/TCFD-16/report.pdf)。要了解早期中文對話實驗，從[第 8 版](original/TCFD-8/README.md)開始。以下的「報告」都能在 GitHub 閱讀。

## 01–07　學習與記憶

| 版本 | 報告 | 程式入口 | 數據範例 |
|---|---|---|---|
| 01 | [終身拓樸學習](original/TCFD/README.md) | [life.py](original/cadence-fork/benchmarks/tcfd/life.py) | [confirm.json](original/TCFD/confirm.json) |
| 02 | [TinyLM 對照](original/TCFD-2/README.md) | [tiny_lm.py](original/cadence-fork/benchmarks/tcfd/tiny_lm.py) | [comparison.csv](original/TCFD-2/comparison.csv) |
| 03 | [長上下文與代理評估](original/TCFD-3/README.md) | [planner.py](original/cadence-fork/benchmarks/tcfd/planner.py) | [context.json](original/TCFD-3/results/context.json) |
| 04 | [唯讀推演與局部修正](original/TCFD-4/README.md) | [selective.py](original/cadence-fork/benchmarks/tcfd/selective.py) | [reversal.json](original/TCFD-4/reversal.json) |
| 05 | [能力驗收與回退](original/TCFD-5/README.md) | [guarded.py](original/cadence-fork/benchmarks/tcfd/guarded.py) | [seed21.json](original/TCFD-5/seed21.json) |
| 06 | [動態門檻與目標記憶](original/TCFD-6/README.md) | [adaptive.py](original/cadence-fork/benchmarks/tcfd/adaptive.py) | [learning.json](original/TCFD-6/learning.json) |
| 07 | [延遲驗收與記憶鞏固](original/TCFD-7/README.md) | [consolidated.py](original/cadence-fork/benchmarks/tcfd/consolidated.py) | [retention.csv](original/TCFD-7/retention.csv) |

## 08–12　對話與工具

| 版本 | 報告 | 程式入口 | 數據範例 |
|---|---|---|---|
| 08 | [中文對話與工具](original/TCFD-8/README.md) | [agent08.py](original/cadence-fork/benchmarks/tcfd/agent08.py) | [turns.csv](original/TCFD-8/turns.csv) |
| 09 | [跨會話經驗與重規劃](original/TCFD-9/README.md) | [agent09.py](original/cadence-fork/benchmarks/tcfd/agent09.py) | [answers.csv](original/TCFD-9/answers.csv) |
| 10 | [技能形成與遺忘](original/TCFD-10/README.md) | [agent10.py](original/cadence-fork/benchmarks/tcfd/agent10.py) | [answers.csv](original/TCFD-10/answers.csv) |
| 11 | [技能組合與自我監督](original/TCFD-11/README.md) | [agent11.py](original/cadence-fork/benchmarks/tcfd/agent11.py) | [answers.csv](original/TCFD-11/answers.csv) |
| 12 | [原生語意與能源量測](original/TCFD-12/README.md) | [agent12.py](original/cadence-fork/benchmarks/tcfd/agent12.py) | [answers.csv](original/TCFD-12/answers.csv) |

## 13–16　棋局與策略

| 版本 | 報告 | 程式入口 | 數據範例 |
|---|---|---|---|
| 13 | [敗局策略學習](original/TCFD-13/report.md) | [strategy13.py](original/cadence-fork/benchmarks/tcfd/strategy13.py) | [comparison.json](original/TCFD-13/comparison.json) |
| 14 | [有限預算與深度盲測](original/TCFD-14/report.md) | [strategy14.py](original/cadence-fork/benchmarks/tcfd/strategy14.py) | [review.json](original/TCFD-14/review.json) |
| 15 | [成功路徑與半額推演](original/TCFD-15/report.md) | [strategy15.py](original/cadence-fork/benchmarks/tcfd/strategy15.py) | [review.json](original/TCFD-15/review.json) |
| 16 | [不確定性與跨域移轉](original/TCFD-16/report.md) | [strategy16.py](original/cadence-fork/benchmarks/tcfd/strategy16.py) | [metrics.json](original/TCFD-16/metrics.json) |

## 補充資料

- [第 12 版西洋棋觀戰室](original/TCFD-Arena/README.md) · [自動對弈](original/TCFD-Live/README.md) · [第 16 版運作紀錄](original/TCFD-16-live/mission.csv)
- [離線開啟 31 局回放、還原模型與驗證檔案](verification.md)
- [原始封存說明與權重對照表](original/README.md) · [原始倉庫快照](https://github.com/Precolearn/cadence-fork-tfcd/tree/af9f2dac9c95f5f4ccf44f1db25d4fbe1ac48f74)

`original/` 保留舊版目錄結構，供離線報告按原相對路徑載入資料。一般閱讀可從本頁直接進入各期，不必在原始目錄中尋找版號。
