# 部署與實機驗收

## 建議首發條件

選擇獨占實體 CPU 核心的 Linux x86_64 裸機、PREEMPT_RT、單一實體處理器電力域與 Intel RAPL。將 S1 與 S2 分別放在該處理器上的兩顆不同實體核心，再留一顆一般核心給監測與 I/O。建議停用測量核心的 SMT 同胞或將其一併隔離並保持閒置。預設每 1 ms 釋放一次，期限 1 ms，快照時限 8 ms。這些是首發驗收設定，沒有實測功耗上限，4096 W 僅為保守回捲計算假設。機型與功耗上限由實測決定。

| 項目 | 預設 | 調整 |
|---|---|---|
| 非即時 I/O | JSON Lines 標準輸入輸出 | `--socket /run/tfcd/control.sock` 限本機 |
| 即時資料 | 原生 C ABI，事先配置並鎖頁 | 需另做實機感測與驅動橋接的端到端量測 |
| 平台 | Linux x86_64 | ARM64 需 LSE、NEON、PREEMPT_RT、可讀 PMU 及同範圍能源計，重新編譯 |
| 核心 | 自動尋找隔離且分離的核心 | `--core 2 --background 3` 為範例 |
| 釋放與期限 | 1000 / 1000 µs | `--period-us 5000 --deadline-us 5000` 或 20000 / 20000 |
| 年齡上限 | max(8000 µs, 三倍週期) | `--max-age-us` 須超過兩個週期，與實際部署的 `tau_us` 同步 |
| 電量 | 同一 CPU package 的 `energy_uj` | `--external /sys/class/hwmon/hwmonX/energy1_input --modulus-uj M` |
| FIFO | 前景 80 | `--priority` 可選 1–90。後台限另外一顆核心 |
| 次序 | 平靜、滿載、滿載、平靜 | `--pairs 1` 僅作初步兩窗配對 |
| 物理控制 | 全部關閉 | 影子審核可改 `[shadow]`，無 arm 開關 |

5 ms 及 20 ms 時，來源回饋本身至少已經過兩個週期。此時要維持原始年齡嚴格低於 10 ms，應使用獨立更快的感測與學習時鐘，改大 τ 不會改善新鮮度。

## 本機安裝

Linux wheel 為本機架構建置，無跨版本 manylinux 承諾。不同 glibc 或目標 ISA 請由原始碼重新編譯，Rust 與 GCC 在目標主機上執行。從解開的原始碼目錄執行以下命令，其中前綴必須尚不存在，且父目錄已獲寫入授權。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'
bash tools/check.sh
bash tools/stage.sh /opt/tfcd
```

可在 `tools/stage.sh` 最後附本機 wheel 的絕對路徑。此命令僅建立虛擬環境、範例配置及 systemd 範本。若需註冊服務，由主機管理人員在實體機先核對輸入資料、執行帳號與目錄權限，再操作下列步驟。預設範本禁用實體裝置、網路及即時排程，只服務私有 Unix socket。`DynamicUser` 下僅服務帳號或有權限的本機管理員可連線。部署位置各層需允許服務帳號搜尋目錄和讀取程式。

```bash
systemd-analyze verify /opt/tfcd/tfcd.service
install -m 0644 /opt/tfcd/tfcd.service /etc/systemd/system/tfcd.service
systemctl daemon-reload
systemctl enable --now tfcd.service
systemctl status tfcd.service
```

要退出服務，用 `systemctl disable --now tfcd.service`。升級時保留上一版前綴及其雜湊，以相同程序建立另一個新前綴，在影子檢查通過後才替換單元檔。回退時還原舊單元與設定，重新載入單元後重啟。風險配額或凍結資料驗證失敗就保持停用。

## G3a 軟體量測

`tfcd_sw_certify` 執行一次固定序列的 20 × 680 × 10 筆觀測，10 μs 釋放間距，滿載正例重播。保留每次釋放、進入、封存、提交及 S2 版本與全部更新。此間距用來施加壓力，程式同時報告趕不上來源時鐘的次數。牆鐘最近秩 p50 <6 μs、p99.9 <60 μs，配置、釋放、pthread 互斥鎖呼叫、前景缺頁、混版、漏取已完成版本及超齡使用均為零，S2 有實際重播且 CPU 使用率至少 90%。另列年齡與每步耗時。完整 48,853 筆的原平衡對照、交錯壓測及形式化契約見研究證據包。不同主機需重測。

## G3b 實機量測

事先使用發行版的 RT 核心與 `isolcpus` 配置。確認 `/sys/kernel/realtime` 或版本含 PREEMPT_RT、`/sys/devices/system/cpu/isolated`、CPU 拓撲、`/proc/interrupts`、`/proc/softirqs`、`/proc/stat` 和 `sched_schedstats` 可用。將可移動 IRQ 與一般行程移出兩顆測量核心。啟用所需的即時優先權與鎖頁額度、PMU 權限以及指定 energy 檔的讀權。驗收器不會修改核心、權限、開機選項或 IRQ 親和性。請從獨立的受控帳號執行，勿以提高整個 Python 安裝的能力代替主機設定。

```bash
tfcd_hw_certify --preflight --core 2 --background 3 --priority 90 --output receipts/check-01
tfcd_hw_certify --run --core 2 --background 3 --priority 90 --period-us 1000 --deadline-us 1000 --pairs 2 --output receipts/hardware-01
```

核心 2 和 3 只是範例。必須位於同一封裝的不同實體核，確認隔離與同胞核負載。避免 `idle=poll`。預檢回傳 `READY_FOR_MEASUREMENT` 只表示可嘗試。`BLOCKED` 為環境資格不符，`FAILED` 表示測量或驗證失敗。兩者皆退出 2。每次使用新目錄。研究分支的 `tfcd.hw.v2` 只有在量測模式下得到 `PASS_TIMING` 與 `G3b=true` 才能作為該機該組設定的短窗時序證據。其他週期、優先權或單一對照只能產生診斷結果。

- 配對等長，每窗 136,000 筆。背景滿載主動使用空檔蒸餾。絕對釋放至記憶體內命令提交全數不得超過 deadline。第一筆逾期、非安全過期使用或受攔截配置與鎖即撤回，保存部分軌跡。缺頁依整窗 rusage 檢查。任何窗不合格不會再開下一窗。
- 完整收據核對每列與獨立重播，列出釋放至進入、進入至提交、執行緒 CPU 及非 CPU 時間估計。排程佇列為該執行緒整窗 schedstat 差分。硬 IRQ 與軟 IRQ 為主機監測窗包絡內的每核次數及 CPU tick，無法只靠這些資料把某次延遲歸因至某一中斷。
- 要求使用者態 cycles 和 instructions 計數器可用、沒有多工縮時、覆蓋執行緒用時。硬體電量以單一封裝或經校準的外部累計讀值計算，保留主機基礎功耗。兩者都不以 FLOPs、TDP、牆鐘或 PMU 指令數代替焦耳。實驗不含外部感測器或致動器的硬體延遲。具體載體需另驗 I/O 與負載。
- 電量讀值約每 20 ms 一次。檢查單調時戳、範圍、跨回捲的模差與最大功率可行性。每段可行上界必須小於回捲週期。外部計量器須提供實際累計 μJ 與真實 modulus。`--max-watts`、`--lag-us`、`--quantum-uj` 為經確認的最大功率、回報時間誤差與量化誤差上界。預設為 4096、10000、1000。不可任意縮小來取得通過。若量測中重置與單次回捲不可區分，須由外部紀錄排除重置。
- 對每窗用明確在窗內的最長間距當下界，涵蓋全窗的最短間距當上界，並向外加上量化與回捲容差。滿載最小下界嚴格大於平靜最大上界才有 `positive_saving`。比值達 10 時 `energy_passed` 僅表示算術門檻達標。強制重播缺少等效任務對照，`tenfold_claim` 仍為假。宿主和工具雜湊變化、IRQ 計數倒退、疑似多次回捲、卡住的電量、重播不符均拒絕。
- CPU 隔離、虛擬化提示及計量器身分只能提供主機觀察證據。操作者仍須確認獨占實體核心、外部儀表通道、讀值域與校準資料。有限長測不構成所有未來時刻的最壞執行時間證明。

## 雙倉庫

現有 `work` 分支、遠端和可見度不變。建議把 `mochi0950504/cadence-fork` 當作乾淨同步鏡像，核對上游來源後僅以 fast-forward 更新，記錄完整 commit。`mochi0950504/cadence-fork-tfcd` 的 `tfcd-runtime/` 獨立建置與版本標記，短期採私有交付、變更分支加審查。禁止把新產物寫入 `TCFD-16`、舊版驗證清單或改寫上游證書。需對外散布時先完成來源、授權及資料權利審查。
