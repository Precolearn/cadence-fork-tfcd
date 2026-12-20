# 安裝與第一個範例

[首頁](../README.md) / [文件目錄](README.md) / TFCD 0.3.1

建議從 Linux x86_64、Python 3.12、Rust 1.95.0 開始。來源編譯需要 Cargo、Bash、GCC、binutils、glibc 靜態開發檔。開發檢查另需 rustfmt 與 Clippy。兩個 Rust 核心均為 `no_std`，沒有第三方 Cargo 依賴。Python 主機使用 NumPy。

## 跑第一個範例

從倉庫根目錄開始，在同一個 Bash 工作階段執行以下 TFCD 指令。

```bash
cd tfcd-runtime
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'
tfcd-runtime self-test
tfcd-runtime stream --mode motion < config/motion.jsonl
tfcd-runtime stream --mode motor < config/motor.jsonl
tfcd-runtime stream --mode imu < config/imu.jsonl
```

自檢應顯示 `status=OK`、`founders=20` 和 `physical_authority=false`。隨附運動範例的兩步預報約為 `[0.254738, -0.117483]`。二元記憶範例可查閱 `action`、`local` 與 `version`。IMU 範例僅兩筆，預期尚未確認。

```bash
python -m examples.s2_revisit --isolate --seed 200 < examples/observations.jsonl
bash tools/check.sh tests examples
```

`--isolate` 示範如何在證據撤銷後分開舊庫和新庫。隨附 32 筆觀測是固定回放，不會因新鍵而改變，只能驗證介面。若要跨批續跑，參閱[介入序號管理](../tfcd-runtime/examples/README.md)。

## 選配的效能與實機驗收

**量測需使用全新的輸出目錄。** 軟體測程需要兩顆可用邏輯 CPU。預檢不會調整系統權限。`BLOCKED` 或 `FAILED` 均回傳 2，原因寫入收據。

```bash
tfcd_sw_certify --output receipts/software-01
tfcd_hw_certify --preflight --output receipts/host-01
```

實機候選配置為裸機 x86_64 Linux、PREEMPT_RT、同封裝的兩顆隔離實體核心、另留監測核心、FIFO 80、鎖頁、PMU 及 RAPL 或已校準的外部電量計。只有在完成[實機準備](../tfcd-runtime/docs/deployment.md)的專用主機上才執行下列量測。

```bash
tfcd_hw_certify --run --period-us 1000 --deadline-us 1000 --output receipts/hardware-01
```

預檢通過只代表可開始量測。驗收器量到記憶體內命令提交為止，實際感測和致動鏈仍需另外驗證。改為 5 ms 或 20 ms 週期時，兩個週期的回饋延遲已達 10 ms 或 40 ms。若要維持嚴格小於 10 ms 的原始年齡，需另外安排更快的取樣或學習時鐘。

非即時 I/O 可用標準輸入輸出的 JSON Lines 或受限本機 Unix socket，原生路徑使用 [C ABI](../tfcd-runtime/native/tfcd.h)。影子安全預設頻率、速度、力矩與阻尼皆為零，心跳 20 ms。修改限制只影響審核。詳見[執行套件](../tfcd-runtime/README.md)、[安全與資料介面](../tfcd-runtime/docs/interfaces.md)及[授權聲明](../tfcd-runtime/licenses/NOTICE.txt)。套件採 [GPL-3.0-only](../tfcd-runtime/LICENSE)，第三方資料與程式仍依各自條款使用。

---

[← 模型介紹與比較](overview.md)　·　[文件目錄](README.md)　·　[S1、S2 與模型演算法 →](architecture.md)
