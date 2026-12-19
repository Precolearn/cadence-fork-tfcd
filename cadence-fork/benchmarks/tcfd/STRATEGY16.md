# TCFD 16　從成功與失敗中分配固定搜尋預算

這項實驗以 14 每著 3,239 次評分的下半整數 1,619 為上限。問題是能否預先判斷哪些分支值得再多看一步，並把這項判斷帶到另一個領域。[本輪結果](RESULTS16.md)列出預先指定的主要檢驗、全場複核及換領域的結果。

## 一次決策如何形成

1. **從歷史學習**　沿用 15 的成功路徑排序器。另由 `learn16` 讀取第 15 輪二十局中 14、15 的迭代軌跡與舊裁判記錄。若暫定首選與最終決定不同，或該決定相對另一合法著損失超過 50 cp，標成高風險。其餘為穩定且達標。這裡的失敗以選擇為單位，贏棋途中也會發生。使用舊裁判作離線監督，實戰不呼叫裁判。
2. **輸入與權重**　`budget16.signals` 把候選寬度、進度、工作量、首選變動與相對效用等變成 12 個數值。不使用棋局編號、格位或開局名稱。以固定種子 1621 平衡抽樣，使用 Cadence Brain.compose 的 48 個內部單元與兩個輸出，48 輪更新連接。這是預先指定拓樸上的權重學習。凍結後用 imagine 唯讀推演，以開發期固定的縮放係數 6,500 轉換兩個輸出的差。風險分數只用來決定分支寬度，尚未校準為機率。
3. **棋局輸入**　`strategy16.Player` 從合法局面及歷史建立觀察。保留 13 的失子修正、14 的先驗與估值、15 的低分支全防守證明和路徑排序。一般搜尋恢復 14 的先驗，去除 15 的額外排序加分。每手重設快取，純局面靜態估值可在同手內重用。沒有加入指定開局的回應、棋局查表或新棋型規則。
4. **分配與輸出**　一般搜尋完成兩層後，每次加深前讀取風險。風險偏高時，保留更多完整深度候選。剩餘預算相對上一層成本過低時縮窄。後段候選先少算一層，若可能超越領先者則按完整深度重查。內層也使用選擇性搜尋。耗盡時取最後完整一輪結果或先驗首選，交由裁判程序檢查合法性。記錄的迭代深度不代表每條路徑都搜尋到同一層。
5. **成本**　兩組候選的神經評分按候選數扣額，每次風險讀取、靜態估值與末層探測也扣額。繼承 14 的立即將死檢查口徑。上限只約束每手評分數。搜尋節點、規則操作、CPU 秒與焦耳必須分開解讀。`ablate16` 同樣付出風險讀取成本，將輸出改成常數 0.5，隔離訊號本身的影響。
6. **換領域**　`domain16` 在路網與雙機排程使用同一組凍結權重及寬度函式。程式提供各領域的狀態、可選行動、模擬器與估價。封存決定後才以完整動態規劃評最優首步。`calibrate16` 另用獨立訓練題分組校準寬度，單獨報告。

## 實戰與監測

五個新開局各讓三版執黑白。原子代理透過匿名棋局、自主提交 UCI 回條，不准認輸。和局保留紀錄，同色另換開局重賽，系列平分另打決勝局。若一直和棋，規則無法保證有限步內結束。每局完成才使用 Stockfish 17.1 評分，結果不回饋選手。各版本凍結並行，不能從跨桌一致性推論線上學習。

`transfer16` 依代理每手原始棋譜前綴讓三版選擇，比較同一局面。主樣本取每局代理的第 6、12、18、24 次決策，遇強制著直接略過，不補取。全體非強制著另列。`evidence16` 整局配對重抽，檢查兩個預告種子並匯出分母。部署前應同時看信賴界線、實戰失誤、等成本消融和換領域結果。

Linux 的 powercap 及 NVML 累積計數器各自取差。共用裝置包含其他工作，平行重算不分攤焦耳。DRAM 用量取 MemTotal 減 MemAvailable，另附行程 RSS、GPU 利用率與顯存。缺測時保留空值。獨立的 24 小時任務由 mission12 依真實分鐘執行，不能當成棋局或第 16 版的穩定度。

## 重驗與重做

從實驗包根目錄驗證雜湊後進入 checkout。實驗使用 Python 3.12、NumPy 2.5.5、chess 1.11.2、專案依賴與可從 PATH 叫用的 Stockfish 17.1。硬體讀值與外部參賽者無法保證重現，原回條及每著搜尋可重播查核。

```bash
sha256sum -c SHA256SUMS.txt
cd checkout
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD"
python -m pytest -q tests/test_tcfd_*16.py
python -m benchmarks.tcfd.depth16 --dir .. --verify
python -m benchmarks.tcfd.domain16 --dir .. --verify
python -m benchmarks.tcfd.calibrate16 --dir .. --verify
python -m benchmarks.tcfd.arena16 --dir ../arena --verify
python -m benchmarks.tcfd.watch16 --dir ../arena --mission ../status.json --meter ../monitor.jsonl --port 8774
```

可用已封存的訓練軌跡重建讀取器。若另備 15 的完整檔案，可略過複製軌跡，改給 learn16 加上 `--source` 與舊資料夾路徑。為保護原始紀錄，重新執行請用新資料夾。

```bash
mkdir -p ../rerun/arena/model
cp ../arena/model/path.npz ../arena/model/training.json ../rerun/arena/model/
cp ../trajectories.json ../rerun/
python -m benchmarks.tcfd.learn16 --dir ../rerun
python -m benchmarks.tcfd.arena16 --dir ../rerun/arena --prepare
python -m benchmarks.tcfd.arena16 --dir ../rerun/arena --play
```

對手在另一終端使用同一目錄的 `--turn` 取回合，並用 `--round N --reply '1=UCI 2=UCI ...'` 送回下一批著法。play 中斷可續跑。重評已封存的比賽可在 checkout 使用下列指令。

```bash
python -m benchmarks.tcfd.review16 --dir ../arena --out ../new-review.json
python -m benchmarks.tcfd.transfer16 --dir ../arena --out ../new-transfer.json
python -m benchmarks.tcfd.meter15 --probe
```

補充分析使用完成的 `transfer.json` 及同一引擎。`sensitivity16 --dir ..` 在原抽樣上提高十倍裁判節點。`retest16 --dir .. --show` 從 `neutral.json` 取相同的 60 個局面，重答用 `--reply`，封存的回條用 `--score` 搭配原始結果計分。每個版本的重答比較對象是自己當時的選擇。重測記憶達標指原本合格且沿用同一手，或原本不合格而改成合格著法。重測無回饋，不會更新權重。重跑需另用不含相應輸出檔案的資料副本。
