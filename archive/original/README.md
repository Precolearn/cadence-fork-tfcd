# TCFD 01–16 繁體中文研究索引

解壓後用瀏覽器開啟 [index.html](index.html)，可離線讀取各版報告原文、回放 31 局及切換推理深度圖。完整互動報告請點表中版本號。歷史聊天與外部工具需另啟服務。封存檔不含登入資料設定、Python 環境或系統執行檔。

## 結論與缺口

第 16 版每手評分上限降為 1,619。對子代理十戰全勝，但預定 113 個局面的品質驗收未通過。994 個局面的複核通過。尚無實體節電或穩定跨域改善的證據。[六頁報告](TCFD-16/report.pdf) 收錄成本及限制。第 17 版暫停。

已保留工作區 TCFD 系列成品資料夾、20 份原 ZIP、Cadence 工作樹與測試，排除 Git 歷史、執行快取、寫入鎖和暫存開發試作。基底為 3f7f7c8 加本地變更。各版程式欄列出目前實作入口，舊版原始碼快照以原 ZIP 或 checkout 為準。沒有涵蓋所有版本的原始清單，無法認定每次實驗的所有中間權重都在。

03～07 有程式及結果，未找到逐版訓練權重。place.npz 是 Cadence 模組資源。08～12 共用 TCFD-8/models 的 Qwen3-0.6B-Q4_K_M.gguf，已對照原始來源 SHA-256。13～14 使用 JSON 策略狀態，14 的檔案在 cadence-fork/benchmarks/tcfd。15 與 16 保留原生路徑模型，16 另有風險模型。

08～12 的 mission/status.json 分別只到 858、519、497、476、454 分鐘。環境重啟後沒有原程序。原始 running 欄位是當時狀態。16 報告引用第 434 分鐘，TCFD-16-live 是最後保存的第 454 分鐘。這些紀錄不構成完整 24 小時驗證。

## 版本對照

|版本|研究報告|程式入口|數據範例|模型或狀態|
|---|---|---|---|---|
|[01](TCFD/TCFD.html)|[終身拓樸學習](TCFD/README.md)|[life.py](cadence-fork/benchmarks/tcfd/life.py)|[confirm.json](TCFD/confirm.json)|raw-0-cycle4.npz|
|[02](TCFD-2/comparison.html)|[TinyLM 對照](TCFD-2/README.md)|[tiny_lm.py](cadence-fork/benchmarks/tcfd/tiny_lm.py)|[comparison.csv](TCFD-2/comparison.csv)|reuse-7/brain.npz、lm-7/lm.pt|
|[03](TCFD-3/index.html)|[長上下文與代理評估](TCFD-3/README.md)|[planner.py](cadence-fork/benchmarks/tcfd/planner.py)|[context.json](TCFD-3/results/context.json)|未見獨立權重|
|[04](TCFD-4/index.html)|[唯讀推演與局部修正](TCFD-4/README.md)|[selective.py](cadence-fork/benchmarks/tcfd/selective.py)|[reversal.json](TCFD-4/reversal.json)|未見獨立權重|
|[05](TCFD-5/index.html)|[能力驗收與回退](TCFD-5/README.md)|[guarded.py](cadence-fork/benchmarks/tcfd/guarded.py)|[seed21.json](TCFD-5/seed21.json)|未見獨立權重|
|[06](TCFD-6/index.html)|[動態門檻與目標記憶](TCFD-6/README.md)|[adaptive.py](cadence-fork/benchmarks/tcfd/adaptive.py)|[learning.json](TCFD-6/learning.json)|未見獨立權重|
|[07](TCFD-7/index.html)|[延遲驗收與記憶鞏固](TCFD-7/README.md)|[consolidated.py](cadence-fork/benchmarks/tcfd/consolidated.py)|[retention.csv](TCFD-7/retention.csv)|未見獨立權重|
|[08](TCFD-8/index.html)|[中文對話與工具](TCFD-8/README.md)|[agent08.py](cadence-fork/benchmarks/tcfd/agent08.py)|[turns.csv](TCFD-8/turns.csv)|共用 08 GGUF|
|[09](TCFD-9/index.html)|[跨會話經驗與重規劃](TCFD-9/README.md)|[agent09.py](cadence-fork/benchmarks/tcfd/agent09.py)|[answers.csv](TCFD-9/answers.csv)|共用 08 GGUF|
|[10](TCFD-10/index.html)|[技能形成與遺忘](TCFD-10/README.md)|[agent10.py](cadence-fork/benchmarks/tcfd/agent10.py)|[answers.csv](TCFD-10/answers.csv)|共用 08 GGUF|
|[11](TCFD-11/index.html)|[技能組合與自我監督](TCFD-11/README.md)|[agent11.py](cadence-fork/benchmarks/tcfd/agent11.py)|[answers.csv](TCFD-11/answers.csv)|共用 08 GGUF|
|[12](TCFD-12/index.html)|[原生語意與能源量測](TCFD-12/README.md)|[agent12.py](cadence-fork/benchmarks/tcfd/agent12.py)|[answers.csv](TCFD-12/answers.csv)|共用 08 GGUF|
|[13](TCFD-13/index.html)|[敗局策略學習](TCFD-13/report.md)|[strategy13.py](cadence-fork/benchmarks/tcfd/strategy13.py)|[comparison.json](TCFD-13/comparison.json)|memory1～3.json|
|[14](TCFD-14/index.html)|[有限預算與深度盲測](TCFD-14/report.md)|[strategy14.py](cadence-fork/benchmarks/tcfd/strategy14.py)|[review.json](TCFD-14/review.json)|retained14.json、influence14.json|
|[15](TCFD-15/index.html)|[成功路徑與半額推演](TCFD-15/report.md)|[strategy15.py](cadence-fork/benchmarks/tcfd/strategy15.py)|[review.json](TCFD-15/review.json)|arena/model/path.npz|
|[16](TCFD-16/index.html)|[不確定性與跨域移轉](TCFD-16/report.md)|[strategy16.py](cadence-fork/benchmarks/tcfd/strategy16.py)|[metrics.json](TCFD-16/metrics.json)|arena/model/path.npz、risk.npz|

## 驗證與重現

[audit.json](audit.json) 提供 Python 語法、JSON 與逐行 JSON 解析、ZIP 與 NPZ 及 PT 容器 CRC、SQLite 完整性與 GGUF 來源雜湊檢查結果。舊 ZIP 有根目錄 SHA256SUMS.txt 時也核對內容。這些是結構檢查，沒有重訓全部版本。

完整版 ZIP 已含 GGUF。從 Git 取得的副本請先執行 `python3 restore.py` 還原分段模型，再從根目錄執行 `sha256sum -c SHA256SUMS.txt`。依 [Cadence 說明](cadence-fork/README.md) 安裝環境，進入 cadence-fork 按 [16 版設計](cadence-fork/benchmarks/tcfd/STRATEGY16.md) 重驗，資料根目錄以 ../TCFD-16 取代原說明中的 ..。評分環境需 Stockfish 17.1。原始資料可能含本機路徑，建議保存在私人空間。
