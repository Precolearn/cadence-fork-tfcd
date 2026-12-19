# TCFD 15　用成功路徑安排半額推演

本實驗把 Cadence 當作可保存、可繼續學習的候選排序器。既有棋規、棋盤觀察、手工估值、14 的搜尋器和 13 的失子權重仍然參與決策。沒有更改函式庫的預設行為。正式測試數據與解讀見 [本輪報告](RESULTS15.md)。

## 由輸入到輸出

1. `learn15` 讀入上輪的起始局面與已結束的實戰。14 重新推演，當它能證明所有合法防守都輸，沿證明樹取回每個進攻節點並重放每條防守到將死。另取過往勝局裡本方的選擇。訓練不用題目答案、棋評分數或棋局查詢表。包含認輸終局的上輪勝局只提供弱監督，不能保證路徑中每一步都好。
2. 以相對行棋方、棋子類別和棋盤八種幾何對稱排除重複與保留題。防洩漏會讀保留題的局面清單，只做排除。每步以示範後局面為正例，與同一局面抽出的其他合法著配對。反例表示未被這條路徑採用，其他著也可能贏棋。29 個通道描述子力、接觸、控制區、活動範圍及相對距離，不包含局面碼、格位 ID、對手身份、開局名稱和局號。固定種子 1521，48 個內部單元，兩個運動輸出，21 輪習得權重。構圖由 Brain.compose 指定，學習調整連接權重，未展示長出新節點或自主發現棋規。
3. `strategy15.Player` 逐一產生合法選擇，先做與 14 相同的立即將死檢查及先驗評分。第二個 Cadence 讀取器對所有後繼狀態做一次唯讀 imagine，要求全部通過數值資格，以兩個運動輸出之差排序。排序影響證明搜尋的先後及一般搜尋根部至多 ±3 的偏好。不能覆蓋已驗證的強制終局。每次決策重新初始化置換、反例及歷史快取。測試期間共用凍結權重，沒有跨棋桌寫入。
4. 15 沿用 14 的迭代加深、靜態估值及低分支時的全防守證明。證明配額從 85% 調到 99%。若沒有兵、易位權或吃過路兵目標，合法幾何保持對稱，便在單次搜尋中共用對稱位置最後一步的失敗結果。沒有開局腳本、特定棋局規則、外部引擎提示或殘局表。當代價已用盡，僅輸出最後完整深度或先驗決策。預算內沒有證明不代表不存在強制勝法。
5. 每著評分上限由 3,239 取半向下為 1,619。兩個讀取器各按候選數扣額，另計靜態估值與末層探測。沿用 14 的立即將死檢查免計評分規則。搜尋節點另計，未涵蓋每次棋規查詢。CPU 秒與焦耳分開計算。成本分母只算成功選擇，分子包括失敗與強制著，排除校準、訓練、對手等待及裁判。14 半額對照保留舊邏輯。15 關閉讀取器保留新搜尋，並把空出的候選額度留給搜尋。
6. `arena15` 從五種固定開局兩色配對，匿名向外部對手送出局面，接受逐局 UCI 回條。每次回答綁定局面和輪次，拒絕非法著與認輸，支持中斷續局。自動記錄真實和局並以另一開局同色重賽。每版與對手 5 比 5 再加賽。所有著法受標準棋規約束。若每輪始終和棋，不能數學上保證有限步內結束。勝率、加賽勝負、同局面抽樣均分列。
7. `consolidate15` 僅在整個系列結束後從 15 自己的勝局收集示範，對同一個保存的 Brain 執行一次 lesson，另存候選。保護題、未用來學習的開局組與工作量共同決定下一輪選用路徑。驗收不合格時自動選回原模型，不覆寫比賽檔案。

## 感測與驗證

Linux 主機使用量取 MemTotal 減 MemAvailable。RSS 是行程常駐量，兩者不能相加。CPU 封裝與 DRAM 由 Linux powercap 分區取得，NVIDIA GPU 由 NVML 累加能量計取差，並記錄利用率與 VRAM。有多卡時能量與顯存分別加總，利用率取平均。感測域可能重疊，也包含共用主機其他工作。差值缺漏、歸零或不連續即保留空值。無法由記憶體容量推算焦耳。每手前後採樣與每 60 秒長任務採樣獨立。長任務觀察的是持續運作的 Agent12，並非以加速對局換算的 24 小時。

## 重現

下載實驗包並解壓。從 checkout 執行。使用專案依賴、python-chess、Stockfish 17.1，並讓 stockfish 位於 PATH。原子代理是外部參賽者，回條可稽核，重新叫用模型不能保證相同答案。不同主機的時間、能耗及數值結果也可能不同。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
python -m benchmarks.tcfd.depth15 --dir .. --verify
python -m benchmarks.tcfd.arena15 --dir ../arena --verify
python -m benchmarks.tcfd.watch15 --dir ../arena --mission ../status.json --meter ../monitor.jsonl --port 8774
```

若要重做權重習得，可直接使用已封存的成功路徑。重新建立原始路徑則需另備第 14 輪資料，提供 `--source` 和全新 `--paths` 檔名。驗證模型應比對還原後的網路陣列與行為，容器封裝的位元雜湊也可能受實作版本影響。

```bash
python -m benchmarks.tcfd.learn15 --paths ../paths.json --exclude ../ladder/positions.json ../ladder2/positions.json ../dev-excluded.json --model ../new-arena/model
python -m benchmarks.tcfd.arena15 --dir ../new-arena --prepare
python -m benchmarks.tcfd.arena15 --dir ../new-arena --play
```

預設在另一個終端使用 `--turn` 接收外部玩家的回合，以 `--round N --reply '1=UCI 2=UCI ...'` 提交。可在 play 中斷後再次執行。要重新評分，另選空白輸出路徑。每場結束才交給 Stockfish。實驗包內的 SHA256SUMS.txt 可由包根目錄驗證。

```bash
python -m benchmarks.tcfd.review15 --dir ../arena --out ../new-review.json
python -m benchmarks.tcfd.transfer15 --dir ../arena --out ../new-transfer.json
python -m benchmarks.tcfd.meter15 --probe
python -m pytest -q tests/test_tcfd_*15.py
```
