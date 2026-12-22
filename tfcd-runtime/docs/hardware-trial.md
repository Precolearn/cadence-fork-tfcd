# 專用硬體時限測試

[部署說明](deployment.md) · [0.5-B 規則](../research/INTERFERENCE_PROTOCOL.md) · [WSL2 結果](../research/STRESS_RESULTS.md)

**狀態：尚未執行，目前沒有任何實機證據。** WSL2 上不開壓縮也會逾時，再多跑幾窗也證明不了零逾時。時限結論只看這裡的實機結果，WSL2 只用來檢查程式。

## 需要的機器

直接安裝 Linux 的 x86_64 實體機，不能是 WSL2、虛擬機或容器。程式會檢查核心種類、隔離、權限、PMU 與能量計，缺一項就停。`nohz_full`、`rcu_nocbs`、固定頻率、深睡與電源**不會檢查**，須自行確認並記錄。

| 條件 | 做法 |
|---|---|
| PREEMPT_RT 核心 | Debian 可裝 `linux-image-rt-amd64` |
| 四顆實體核心與其 SMT 同胞全部隔離 | 開機參數，例如 `isolcpus=2-9 nohz_full=2-9 rcu_nocbs=2-9` |
| 另留至少一顆一般核心 | 監測與 I/O |
| FIFO 90 與鎖頁權限 | `/etc/security/limits.conf` 設 `rtprio 90`、`memlock unlimited` |
| 排程統計 | `sysctl kernel.sched_schedstats=1` |
| 使用者態 PMU、可讀的 RAPL `energy_uj` | 依發行版設定 `perf_event_paranoid` 與讀取權限 |
| 固定頻率、停用省電深睡、接電源 | BIOS 或 `cpupower` |

編號依實際拓撲調整，先用 `lscpu -e` 核對。能量計必須剛好只有一個 `package-0`；有些 Intel 機器可能同時列出兩個，程式會停下，不會誤判合格，屆時須先決定採用哪一個。有大小核的處理器，四顆都選同一種核心。筆電可以試，但散熱降頻可能使結果不合格。

## 執行

先依[部署說明](deployment.md)建置並通過 `tools/check.sh`，再依序執行。每階段都用新的輸出資料夾，前一階段不合格就不做下一階段。

```bash
bash tools/hardware_trial.sh check trial-check
bash tools/hardware_trial.sh short trial-short har.zip
bash tools/hardware_trial.sh day trial-day
```

預設用邏輯處理器 2、4、6、8，可用 `TFCD_CORES="2 4 6 8"` 改。`har.zip` 是 UCI HAR 原始壓縮檔，程式會核對雜湊。腳本會自行綁定這四顆核心和一顆一般核心，不必另外執行 `taskset`。0.5-B 有逾時或無法判定時，`short` 會回報 `FAILED` 並以非零結束。

排程底噪（0.4-A）需要管理者權限，另外執行 24 小時：

```bash
sudo rtla timerlat hist -c 2,4 -p 1000 -d 24h
```

## 合格條件

| 項目 | 條件 | 時間 |
|---|---|---|
| 0.4-B | 四窗各 136,000 筆，1 ms 期限零違約，得到 `PASS_TIMING` 且 `G3b=true` | 約 10 分鐘 |
| 0.5-B | 完整功能組與長窗都零逾時，陽性對照有效，且完整 − 無 的 95% 上界不超過每萬次 1 次 | 約 40 分鐘 |
| 0.4-E | 86,400,000 步連續完成且 `qualified=true` | 24 小時 |

- 三項分開判定，不能互相代替。0.5-B 的計時程式固定使用普通排程，只證明隔離核心上的干擾，不等於 FIFO 下的期限。
- 任何一窗不合格都要保留，不得重抽。修改設定後要整個階段重做，並記錄改了什麼。
- 結果只適用於那台機器與那組設定。
