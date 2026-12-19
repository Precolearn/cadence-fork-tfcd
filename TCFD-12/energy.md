# TCFD 12 實際耗能與主機檢查

**本次每成功任務焦耳數缺測。** 雲端主機未提供可讀取的 CPU 封裝能量計數器。模型呼叫次數、CPU 時間和控制器迭代量都可直接記錄，無法由這些指標換算實際用電量，也不足以判定節能。

## 本次主機結果

[檢查原始紀錄](meter.json) 以 2026-12-19 11:59:42 UTC 的雲端系統時間為準。處理器回報 AMD EPYC 9V74，Linux 核心 6.18.64，CPU 資訊帶有虛擬化標記。作業系統揭露的硬體介面才決定本次計量可行性。

在兩次取樣之間，執行從 0 到 5,999,999 的整數平方和，程序 CPU 時間 0.337 秒，實際經過 0.349 秒。此工作負載用來檢查能量計數器是否有前進，和任務評分分開。

| 檢查 | 實際觀察 |
|---|---|
| Linux powercap | 主機沒有 `/sys/class/powercap` 和 `/sys/devices/virtual/powercap`。前、後能量讀值及計數器上限皆為空值。 |
| perf RAPL | 核心僅列出 breakpoint、msr、software。未暴露 `power/energy-pkg/` 事件，也沒有 `perf` 執行檔，故未呼叫該工具。 |
| hwmon 與電池 | 沒有 `/sys/class/hwmon` 或 `/sys/class/power_supply`，未發現可用的累積能量讀值。 |

以上結果只反映此主機當下能讀取的資料。`null` 表示缺測，不能填成零。單獨安裝 perf 也無法讓目前未暴露的核心事件出現。

## 在其他主機重現

使用具讀取權限的 Linux 主機，從包含 `benchmarks` 的程式根目錄執行。下例假設已完成相依套件及 GGUF 設定。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fresh=$(mktemp -d)
.venv/bin/python -m benchmarks.tcfd.meter12 --out "$fresh/before.json"
cat "$fresh/before.json"
```

先查看 `before.json` 最外層的 `joules` 是否為正數，並檢查 `start`、`stop` 兩次取樣是否包含相同的 CPU 封裝與上限。預檢通過只代表此短區間有讀值，不能保證更短的工作區間也有有效資料。

- 若能讀取 perf 的封裝事件及執行檔，額外使用 `perf stat -a` 對另一段 CPU 負載採樣。僅接受成功退出、唯一封裝事件總量、單位為焦耳且有效執行比例 100% 的正值，保留命令與輸出供查核。
- 若系統電池明確標示正在放電、未接通外部電源，且兩側的 `energy_now` 數值均下降，獨立記錄電池淨放電量。每微瓦時等於 0.0036 焦耳。短區間可能因更新頻率太低而無有效差值。
- perf、電池及 powercap 的觀察時段或計量範圍不同。預檢不加總這些值，也不用它們回填任務測量。

確認封裝介面可讀後，在相同硬體與模型設定下進行嚴格評測。若模型不在預設搜尋位置，在執行評測時加上 `--model /path/to/weights.gguf`。

```sh
.venv/bin/python -m benchmarks.tcfd.panel12 --out "$fresh/panel" --require-energy
.venv/bin/python -m benchmarks.tcfd.panel12 --verify "$fresh/panel" --require-energy
.venv/bin/python -m benchmarks.tcfd.meter12 --out "$fresh/after.json"
```

## 如何判讀任務耗能

對每一組，先加總評測邊界內全部嘗試的封裝焦耳，再除以成功任務數。失敗、重試與驗證成本不可只因未成功就剔除。沒有成功任務時，分母為零，保留缺測。取樣缺失、計數器停滯、封裝對應變更或可見回繞皆不可當作有效的零耗能。區間須短於計數器的完整週期，兩個端點本身不足以排除多次回繞。

CPU 封裝讀值包含同一封裝上其他程序的活動。建議在獨占主機、相同背景負載和相同模型下重複量測，並獨立列出冷啟動、模型載入與實際任務區間。若需要整機或插座用電，須另外接入可校驗、能與任務時間同步的電表，標記量測範圍後分開報告。
