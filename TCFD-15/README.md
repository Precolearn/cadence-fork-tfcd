# TCFD 15

解壓後開啟 [report.html](report.html) 或 [六頁報告](report.pdf)。[index.html](index.html) 可選局、逐步播放並下載 PGN。[depth.html](depth.html) 可選題組、步數與首著，並播放合法的最佳防守示例。兩者不必連網。

- [設計與重現](checkout/benchmarks/tcfd/STRATEGY15.md)　[預設門檻](protocol.md)　[追加測試](secondary.md)　[鞏固驗收](continuation.md)
- [正規賽](review.json)　[逐手數據](decisions.csv)　[盲測及補測](puzzles.csv)　[配對抽樣](transfer.csv)　[全場配對](coverage.csv)
- [主機取樣](resources.csv)　[任務快照](status.json)　[24 小時任務口徑](mission/README.md)
- [原始權重訓練收據](arena/model/training.json)　[重新訓練核對](retraining.json)　[賽後候選驗收](consolidation.json)

本包是 6 小時時點的快照。主機監測較晚才啟動。正式模型在 arena/model，candidate 為未通過驗收的候選。完整封存校驗從本目錄執行 `sha256sum -c SHA256SUMS.txt`。frozen.txt 保留實驗當時的相對路徑，僅供核對賽前凍結的個別檔案。
