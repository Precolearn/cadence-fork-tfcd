# TCFD 16　對局與研究資料

先看 [六頁實驗報告](report.pdf) 或 [網頁版](report.html)。網頁連結與影片請在解壓後開啟。全包包含程式、凍結權重、資料、測試及查核紀錄。

- [31 局觀戰台](index.html) 可切換棋局、回到起點、逐手播放，檢閱搜尋預算與路徑。這是本次比賽完成後的離線快照。
- [深度盲測](depth.html) 可切換兩組測試。[24 小時追蹤](timeline.html) 可拖曳查看每分鐘的指標。完整一天尚未到期，圖表停在封存時。
- [短局](game17.mp4)、[漏看將死後獲勝](game29.mp4)、[子代理重賽勝](game31.mp4) 由觀戰台按原始著法重播錄製。每手一秒，和實際運算時間不同。
- [設計及重現](checkout/benchmarks/tcfd/STRATEGY16.md)、[事前約定](protocol.md)、[種子註記](protocol-note.md)、[實際分母](metrics.json)、[24 小時任務說明](mission/README.md)。
- 資料表含 [實戰](decisions.csv)、[配對](positions.csv)、[盲題](puzzles.csv)、[任務](mission.csv) 與 [主機](resources.csv)。棋局 PGN、原始回條、逐手計量及賽後棋評位於 arena/game*/。失敗、和棋、強制著、缺測均有保留。

圖表的深度指解題必要半回合。實戰各版使用不同搜尋策略，名義深度不可當作全寬搜尋深度，子代理內部工作量與耗電未知。主驗收未通過，完整樣本複核通過。賽後補測不改變這項判定。

在解壓後的目錄執行 `sha256sum -c SHA256SUMS.txt` 可逐檔比對。frozen.txt 保留開賽前檔名，當時程式目錄與 TCFD-16 資料目錄並列。
