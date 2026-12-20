# TFCD Runtime 0.3.1

本機研究與影子部署套件。原版 Cadence 與 TCFD-16 封存各自保持獨立。所有命令只在記憶體或本機檔案輸出，未提供實體致動器寫入路徑。此版的硬即時與焦耳資格仍待目標機驗證。

## 起步

使用 Linux x86_64、Python 3.11 以上與 NumPy。從來源編譯另需 Rust 1.95 以上、Cargo、Bash、GCC、binutils 和 glibc 靜態開發檔。此工作區以 Rust 1.95.0 與 Python 3.12 驗證。AArch64 需 LSE 與 Advanced SIMD，應在該機編譯及重新做全部資格測試。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
tfcd-runtime self-test
tfcd-runtime stream --mode motion < config/motion.jsonl
tfcd-runtime stream --mode motor < config/motor.jsonl
tfcd-runtime stream --mode imu < config/imu.jsonl
```

每個連線只有一個擁有者和一條時間線。第一筆不合法輸入即停止該串流。JSON Lines 介面僅供離線測試、影子管線和診斷。原生固定緩衝區與計時程式使用 `native/tfcd.h` 和 `agency/tfcd_ans.h`。兩個 Rust crate 均以 `no_std` 建置，無第三方 Cargo 依賴。

## 模型與切換

| 需求 | 預設路徑 | 切換 |
|---|---|---|
| 二元記憶選擇 | 4 個活躍輸入、64 聯想、2 運動電位、20 個已驗創始模型 | `--mode motor`，`seed=200` 至 `219` |
| S1 與 S2 | 三槽 SPSC、來源時間、8 ms 切斷、24 槽本地回想 | `tau_us` 控制影子會話，`replay_steps` 控制單次課後重播 0–256 |
| 平面運動 | 位置、速度、前一命令、目前命令的仿射預報 | `--mode motion`，一或兩步計畫 |
| 無動作 IMU | 12 樣本短窗及 12 樣本延遲確認 | `--mode imu`，`max_gap_us=150000` |
| 因果好奇心 | 隔離迷宮模擬、按需新抽鍵與雙步回訪確認 | `--mode simulator`，`spent_pairs` 延續已花證據額度 |
| 離散語義 | 僅開放已驗 WordNet is-a 任務，預設不載入 | `--mode isa --atlas DIR` |
| 情節 | 容量對照使用 `RevisitMemory`，選配公開 L256 唯讀查詢 | `--mode vault --atlas DIR` |
| 影子安全 | 頻率、力矩、速度全為 0，無實體權限 | `--mode shadow --config config/default.toml` |

`motor` 重播前一筆獎勵，時鐘由測試輸入提供。每次 S1 決策後按序跑一次 S2 更新以供核對。原生 `tfcd-probe` 在另一行程執行微步。`simulator` 的持續喚醒是可供主機排程的請求，沒有接到實體裝置。滿載壓測會明確強制重播。各個感測模式有不同觀測型別，不在運動資料上執行語言投射。對外部任務的泛化需另做對照。

## 驗收

```bash
tfcd_sw_certify --output receipts/software
tfcd_hw_certify --preflight --output receipts/host
tfcd_hw_certify --run --period-us 1000 --deadline-us 1000 --output receipts/qualification
```

每次輸出需使用新目錄。原始碼目錄可直接執行 `./tfcd_sw_certify` 或 `./tfcd_hw_certify`。軟體量測需要兩個可用 CPU。`--preflight` 只做檢查，唯有符合實體條件且明確傳入 `--run` 才會啟動硬體負載。若缺少必要權限或計數器，回傳 2 並留下拒絕原因。不得以虛擬機的吞吐量推算實體焦耳或硬期限。

- [資料介面與安全邊界](docs/interfaces.md)
- [部署、實機驗收與倉庫治理](docs/deployment.md)
- [數學契約與測量範圍](docs/contracts.md)
- [授權與資料來源](licenses/NOTICE.txt)

## 開發驗證

```bash
python -m pip install '.[dev]'
bash tools/check.sh
```

`tools/cloud-dev.sh` 專供本專案的 Linux x86_64 雲端開發環境。它在 `/workspace/.cadence-envs/tfcd-runtime` 建立獨立 Python 環境，保留兩個舊版環境。`tools/stage.sh` 安裝至全新本機前綴，會產生 systemd 範本，不會啟動或安裝服務。
