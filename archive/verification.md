# 離線回放、還原與驗證

[歷史研究索引](README.md) · [ZIP 下載](downloads.md) · [現行 TFCD 文件](../docs/README.md)

## 讀報告或回放 31 局

取得完整倉庫後，在電腦的瀏覽器中開啟 `archive/original/index.html`，可切換歷史報告、31 局回放和推理深度圖。GitHub 上的 HTML 檔案頁顯示原始碼。只讀文字請直接用[分組報告](README.md)。回放不需要啟動聊天或外部工具服務。

## 核對完整封存

本目錄下的 [`original/`](original/) 完整保留 [af9f2da](https://github.com/Precolearn/cadence-fork-tfcd/tree/af9f2dac9c95f5f4ccf44f1db25d4fbe1ac48f74) 的檔案樹，包含當年的 README、20 個 ZIP 及未修改的雜湊清單。舊文件中提到的「根目錄」指 `archive/original/`。過去從倉庫根目錄執行的還原與驗證指令，現在都要先切換到這個目錄。

從目前倉庫根目錄執行下列命令。使用 Python 3.11 以上及 GNU sha256sum。先將分段模型還原到本機，核對 10,545 筆 SHA-256，再檢查各容器及資料格式。雜湊檢查成功時使用 `--quiet` 不會逐筆印出檔名。

```bash
cd archive/original
python3 restore.py
sha256sum --quiet --strict -c SHA256SUMS.txt
python3 -B verify_archive.py
```

第 16 版評分另需 [Cadence 環境](original/cadence-fork/README.md)與 [TCFD-16 設計說明](original/cadence-fork/benchmarks/tcfd/STRATEGY16.md)中的依賴。進入 `archive/original/cadence-fork/` 後，資料根目錄為 `../TCFD-16`。原評分使用 Stockfish 17.1，重算特定評分前需核對執行檔指紋。結構驗證不包含全版本重訓。

## 如何解讀舊結果

第 16 版每手評分上限為 1,619，對子代理十戰全勝。原定 113 個局面的品質驗收未通過，另有 994 局面的複核通過。仍無實體節電或穩定跨域改善的證據。第 17 版暫停。

03–07 未找到逐版訓練權重，08–12 共用早期的 Qwen3 GGUF。08–12 任務在當時環境重啟後中斷，狀態檔中的 running 是歷史值。16 報告引用第 434 分鐘，`TCFD-16-live` 為第 454 分鐘保存的紀錄，不能視為 24 小時連續驗證。詳見[原始索引](original/README.md)和[舊版檢查報告](original/audit.json)。
