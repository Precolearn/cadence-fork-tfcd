# TFCD 研究套件與實驗封存

本次備份對應 [4d2c966 的研究分支](https://github.com/Precolearn/cadence-fork-tfcd/tree/4d2c9664ad08345e9039c1f192b38d1f819b5c67)。[研究總表](../../tfcd-runtime/research/RESULTS.md)、[385 份證據索引](../../tfcd-runtime/research/EVIDENCE.sha256)、[干擾測試](../../tfcd-runtime/research/STRESS_RESULTS.md)、[較難的基準測試](../../tfcd-runtime/research/HARD_RESULTS.md)、[可信抽查](../../tfcd-runtime/research/AUDIT_RESULTS.md) 沿用該版。

| 下載 | 內容 |
| --- | --- |
| [Linux x86-64 離線安裝包](tfcd-linux-x86_64.zip) | 既有 `0.3.1+research.1` 的 TFCD 與 NumPy wheel、原始碼發行包、操作說明、原機啟動檔及驗證腳本。 |
| [原始修改檔](tfcd-source-patch.zip) | 以 [a61e875](https://github.com/Precolearn/cadence-fork-tfcd/commit/a61e875f35d2e649850faba6fb0151ac7da72137) 為起點的原始補丁。已含修改的分支無需再套用。 |
| [補充實驗紀錄](tfcd-experiments.zip) | 進階複查的兩套編碼、逐次決策、計時、核對紀錄及表格。另含 25 Hz 收件前後段的回覆、計時、狀態與稽核摘要。 |

**版本差異**　離線安裝包保留原始位元組，建立時間早於進階複查及後續壓力測試。這一包的離線回歸紀錄為 954 項測試、373 份索引。要使用較新的功能請依[分支原始碼說明](../../tfcd-runtime/README.md)建置。Windows 啟動檔依賴原機 WSL 目錄，其他機器請使用下列安裝方式。

## 核對及試用

在 Linux x86-64 上將三個 ZIP、[雜湊清單](SHA256SUMS.txt) 和 [核對腳本](verify.sh) 放在同一個資料夾。執行 `bash verify.sh`，需要 CPython 3.12 及 venv。腳本在新的暫存資料夾解開封存、核對兩層雜湊，離線安裝後執行自測，結束時印出可接續使用的環境位置。只要查看結果可直接解開補充實驗紀錄。

## 補充數據的範圍

這些紀錄另外封存，未併入上述 385 份正式索引。以下是本次重算的觀察結果，尚未完成獨立雙重審查。

- `reassess/REASSESS_TABLES.md` 依[預定條件](../../tfcd-runtime/research/REASSESS_PROTOCOL.md)和[開發修正](../../tfcd-runtime/research/REASSESS_CORRECTION.md)列出六種做法。正式組每種編碼有 14,592 次要求，換碼重跑只計一次。適用條件下，主方法答對 2,048／2,048，使用 28,992 個房間。重來組答對 2,044 題、保留 4 題，使用 38,504 個房間。三次分散誤報時主方法答錯 43／128，顏色更換時有 124／128 題保留。結果受模擬規則限制。
- `listen/listen-rest.json` 和 `listen/listen-delays-rest.json` 為後段接收及延遲重算。前段 206,950 筆中有 147 筆超過 40 毫秒，後段 929,650 筆中有 3,298 筆超過。這是 WSL2 的公開資料重播，未證明實機能耗或硬即時合格。
- 未附完整第三方資料集、私人記憶、模型權重或未完成的實驗。重新取得輸入及環境需求見[重現說明](../../tfcd-runtime/research/REPRODUCE.md)。
