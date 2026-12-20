# TCFD 14 · 跨局面候選搜尋與推理深度圖

第 13 版曾在收到失敗回饋後改掉一個送后決策，卻也因只加深兩個候選而遺漏安全退路。本次保留棋規、Cadence 自我對弈模型、種子 21 及通過驗收的六類失子計數。在固定的評分次數上限下，測試擴大候選範圍與檢查防守分支能否改進選擇。這是應用層搜尋實驗，沒有修改 Cadence 預設值。表現來自組合控制器，需與移除個別模組的結果一起解讀。

## 取得、選擇、回饋

1. `chess12._acquire` 保留舊模型訓練。從第 13 版保存最後驗收的 `retained14.json`。額外校準用種子 14 進行 384 局合法行棋，每八個半回合量測棋子在盤上的實際活動與無障礙觸及範圍。`influence14.json` 由這些統計量產生，沒有使用引擎、實戰與測驗標籤。350 局達到步數上限，這是影響力估計，無法解讀為勝率模型。
2. 枚舉合法首著。立即將死直接返回。否則用凍結的 Cadence 唯讀推演加上歷史失子增量排首著，對近似選擇施加根節點分數偏好。若搜尋發現強制終局，勝負優先。其餘靜態估值用校準的活動價值、空間、相互保護、王周圍安全格與兵的推進。這些是手工設計的通用西洋棋特徵。新增的評分器與搜尋屬顯式演算法，沒有特定開局、格位、已知題目或對手走法規則。
3. 一般局面用迭代加深的 negamax 與 alpha-beta 剪枝，依前輪排序、同局置換、吃子、截斷紀錄調整分支。到達邊界時延伸交換與應將。沒有完整完成的新一輪不會取代上一輪決策。最高搜尋層、完成深度與棋題的最短強制將死距離是三種不同指標。
4. 若所有候選的對手回覆數至多為八，且和棋時鐘保留足夠餘量，先以有限額度搜尋 3、5、7 個半回合的強制將死。進攻方須有一著可行，守方每個合法應對都必須失敗。最後一步依王格與逃逸格的必要覆蓋條件過濾候選，再以棋規確認將死。此通用方法適用於不同子力組合，不查殘局資料庫。安全條件不成立或額度耗盡時退回一般搜尋。較長對局的重複、和棋主張與置換歷史會限制預測，實戰終局由保留完整歷史的裁判決定。
5. 每次決策最多 3,239 次評分，取自第 13 版實戰平均 142,535 / 44 向下取整。計入首層 Cadence 的候選、靜態估值、強制搜尋的末層測試。立即將死檢查不呼叫評分器。另有總節點上限，約為評分限額的 12 倍。搜尋節點不含每一個棋規合法性查詢。不能將評分次數直接換成時間或焦耳。決策消耗包含錯誤著法與強制著，排除初始化、對手等待、裁判、校準、離線測驗及賽後學習。
6. 對戰期間策略與記憶固定，避免同輪相互污染。賽後 `credit14` 對奇數組開局的敗局，尋找對手吃子後下一次選擇仍未收回的相對存量損失，依 1、1/2、1/4 回看最近三次選擇。每局每通道最多增加一次。以加權損失高點與前一次選擇做重測，比較修正前後在對方最不利回應及我方立即補救下的三步風險。偶數組開局的第六次決策作為獨立保護局面。要求總風險下降、無新增一步被將死、保護局面逐一不退步。缺乏失敗證據則沿用原記憶。這是時間上的貢獻分配假設，不能直接證明每步的因果關係。未將新候選回寫已完成的正式測試。

## 深度圖與盲測

初始測試與確認測試分別使用種子 1421、1432。開發集單獨使用種子 14 並排除兩組位置。三組同屬王后對王殘局。生成器以合法棋步建圖，從已將死狀態逆推，守方能吃后或逼和的分支不可誤判為必勝。對稱等價位置去重，每題只有一著能最快強制將死。雙方只收到局面。子代理收到簡寫棋子座標，TCFD 收到等價 FEN。答對首著就得分，非法著記為失敗，沒有要求對手列出所有路線。測試深度指最佳防守下最短將死的半回合數。互動圖中的最佳續著獨立重建，不能據此推斷子代理內部推理。

實驗包的 `protocol.md` 記載事先固定的門檻。合併兩組較深題時在每組每個深度內保持配對，抽樣 20,000 次，報告單側第 5 百分位。這個區間只考慮抽題變化，未估算模型、速度、批次策略與題型的變異。另設單題上限為 13 實際評分次數與 3,239 較小者的對照。13 不用評分就找到一步將死時，14 也直接返回零評分。事後額外消融只用於辨別各模組對選著的影響。

## 重現

使用本專案的 Python 環境及 `chess==1.11.2`。實驗包從 checkout 目錄執行，上一層為資料目錄。一般重算與觀戰不需要引擎。實戰覆盤與候選評分使用 Stockfish 17.1，在 PATH 提供 `stockfish`，以棋評所載的程式摘要為準。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.tcfd.depth14 --dir .. --verify
python -m benchmarks.tcfd.arena14 --dir ../arena --verify
python -m benchmarks.tcfd.watch14 --dir ../arena --mission ../mission/status.json --export ../another-view.html
python -m benchmarks.tcfd.mission12 --out ../mission --verify
python -m pytest -q tests/test_tcfd_*14.py
```

在全新目錄生成測驗時，先執行下列命令。每組只給獨立答題者 `positions.json`，將每行一題的題號和 UCI 以空格分隔放在各組的 `agent.txt`。不要將 `truth.json` 或其他作答暴露給參與者。實驗包已收錄原始回答。

```sh
python -m benchmarks.tcfd.ladder14 --dir ../trial/ladder
python -m benchmarks.tcfd.ladder14 --dir ../trial/ladder2 --seed 1432 --exclude ../trial/ladder/positions.json
python -m benchmarks.tcfd.depth14 --dir ../trial --predict
python -m benchmarks.tcfd.depth14 --dir ../trial --score
python -m benchmarks.tcfd.depthview14 --dir ../trial
python -m benchmarks.tcfd.ablate14 --dir ../trial --out ../trial/ablation.json
```

準備 10 組雙色對戰，每局從指定 4 或 6 個半回合之後開始。黑白由棋手各執一次。固定開局不算自主決策。啟動唯讀觀戰與控制器後，對手用 `--turn` 查看各局 FEN 與最近四手，每輪自行提交 `--round N --reply '1=uci 2=uci ...'`。回覆依局號和輪次綁定，非法著需重選，投降須明確提交 `resign`。只有對手介面有投降功能。腳本不提供 LLM 玩家，無人提交時雙方保持等待。觀戰埠預設 8774，與舊場相同。

```sh
python -m benchmarks.tcfd.arena14 --dir ../trial/arena --prepare
python -m benchmarks.tcfd.watch14 --dir ../trial/arena
# 另一個終端機
python -m benchmarks.tcfd.arena14 --dir ../trial/arena --play
# 對手端
python -m benchmarks.tcfd.arena14 --dir ../trial/arena --turn
```

賽後可對獨立已完成的各局產生棋評。`--partial` 只處理已終局的檔案。對手在同一批次處理多局，有上下文和時間負擔。補充測試在比賽進行中決定抽取對手第 6、12、18、24 批次中有兩個以上合法選擇的位置，對比同題品質，不能視為預註冊主測。每份評分按 3,000 節點選另一合法著，再各用 3,000 節點比較兩條路線。相較第 13 版四局實驗，對手工作量、開局、棋色、認輸及評分預算均變動。

```sh
python -m benchmarks.tcfd.review14 --dir ../trial/arena --out ../trial/review.json
python -m benchmarks.tcfd.resign14 --dir ../trial/arena --out ../trial/concessions.json
python -m benchmarks.tcfd.transfer14 --dir ../trial/arena --out ../trial/transfer.json
python -m benchmarks.tcfd.credit14 --dir ../trial/arena --out ../trial/credit.json
# 僅作事後診斷，交換學習與保護組別，兩份結果各自保留。
python -m benchmarks.tcfd.credit14 --dir ../trial/arena --reverse --out ../trial/credit-reverse.json
```
