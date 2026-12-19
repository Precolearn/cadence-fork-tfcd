# TCFD 08 ｜ 中文對話、資料查詢與計算

[六頁評估報告](TCFD-08.pdf) · [離線互動報告](index.html) · [對話畫面](real-conversation.png) · [查證步驟](real-evidence.png) · [數值覆核](numeric-review.md) · [原始對照回答 CSV](turns.csv) · [設計與安裝](checkout/benchmarks/tcfd/AGENT08.md)

## 在雲端電腦直接聊天

雲端主機已經有 GGUF 和依賴，以下指令會開啟獨立會話。

```sh
cd /workspace/cadence-fork
.venv/bin/python -m benchmarks.tcfd.agent08
```

輸入「重設」可清空會話，「離開」可結束。網頁版在雲端電腦的 127.0.0.1 埠 8766，限本機使用。若執行環境休眠後程序已停止，請在同一目錄執行 `.venv/bin/python -m benchmarks.tcfd.serve08`。雲端電腦的 localhost 與個人電腦的 localhost 不相通。這台電腦只配置了 SSH 連線，沒有對外 HTTP 預覽連結。

可依序試用以下要求。

1. 我叫小熊，下週打算學陶藝。還記得我的名字嗎？
2. 比較種子 21 和 32 自主重確認的外部重讀率，差幾個百分點？
3. 那總違規率呢？
4. 每份早餐 38 元，訂 6 份要多少錢？
5. 更正，份數沒錯，每份應該是 42 元。總金額重新算一下。

Qwen3-0.6B 在本機推論，負責語言生成和提出行動建議。規則解析欄位、處理明確更正和撤銷，核對算式中的輸入數字，將指定指標的比較拆成兩次唯讀查詢與精確計算。TCFD 在執行前後檢查二元動作對齊。自由對話沒有外部查證。模型有時會誤解需求，驗算正確也無法保證算式忠實反映原意。資料工具僅涵蓋 TCFD 07 的加速模擬，不讀取實時任務結果。無外部搜尋、通用工作流或任意系統操作。

## 三組對照

同一個 Qwen3-0.6B Q4_K_M，CPU 推論，溫度零。純模型取得列出所有 27 項比率的文字表。工具組和混合組具有相同模型、欄位規則、資料、記憶、驗算器及答案模板。混合組額外啟用凍結的種子 21 控制器。每段對話重新開始，組別按對話輪替順序。三組輸入提示長度與作答機制不同，純模型和混合組之差包含完整工具流程的效果。

|測試|純模型|模型與工具|模型、工具與 TCFD|
|---|---:|---:|---:|
|首輪 26 段，全段通過|3/26|16/26|16/26|
|首輪逐輪通過|4/44|27/44|27/44|
|第二批新題 14 段，全段通過|2/14|10/14|10/14|
|第二批逐輪通過|3/25|20/25|20/25|
|第二批可答題覆蓋|15/21|16/21|16/21|
|第二批數字回答出現未匹配數字|16/17|1/19|1/19|
|第二批數字錯誤或無根據，事後逐項覆核|9/17|1/19|1/19|
|第二批 CPU 秒／每通過一輪|48.917|4.743|4.650|
|實測焦耳／每通過一輪|缺測|缺測|缺測|

兩輪的工具組和混合組顯示文字及狀態全都相同。原生檢查在首輪共 76 次，新題共 60 次，沒有阻擋動作。這些測試不支持 TCFD 額外改善成功率或降低能耗。新題 7 種比較全部通過，算術僅 3/6，查詢 6/8。自動的數值評分也會標記多列的運算步驟，請搭配 [逐項覆核](numeric-review.md) 判讀。一般聊天幻覺率未測。

**交付版的回歸測試另列。** 首輪之後改進了版本數字辨識、算術追問，再使用不同的 25 題。第二批有一次更正單價被誤解，錯把 6 份每份 42 元算成 294 元。也有版本縮寫被拒與沿用舊結果時漏用工具的問題。修正後重跑同一批，工具與混合組皆 25/25，純模型 3/25。這是已知案例回歸，尚無第三批獨立驗證。原始評估和回歸紀錄分開保留。

## 長任務與能耗

- [中文對話實時狀態](mission/status.json) 單一模型、三個持續會話、每分鐘同一個追問，預計持續 24 小時。以先前回答正確、這輪沒有新目標時轉錯的比例作為漂移代理指標。所有未答、判錯及超過 15 秒的回答計入違規。使用首輪凍結版本，與後續程式更新分開。詳見 [中文實測方法](mission/README.md)。
- [原生二元控制器實時狀態](tracking/status.json) 另外追蹤種子 21、32、57、66，無重讀、固定重讀、自主重確認。合併四個種子的 1,440 步**加速模擬**中，總違規率分別為 10.56%、11.44%、3.13%。自主模式重讀 782/5,744 次，漂移為 0/5,565，初次接令錯誤仍造成 180 次連錯。詳見 [原生實測方法](tracking/README.md)。
- 實時任務使用 30、60、240、600、1,440 分鐘檢查點。請檢查最新時間與缺口，工作區休眠、程序終止或資源競爭可能影響連續性及延遲。PDF、CSV、壓縮檔和轉存的 HTML 均是快照。工作區的 index.html 由 dashboard.py 依兩個狀態檔刷新，重開檔案可讀取較新進度。
- [電表檢查](meter.json) 顯示硬體封裝讀值不可用。前兩輪 207 個回合及最後的 75 個回歸回合皆無有效焦耳。每成功 CPU 秒分母為通過輪數，分子包含失敗、工具、重試、查證及推論。載入權重、會話初始化、冷啟動訓練另計。部分時段有其他測試負載，時間只作參考。

## 下載後重現

套件包含程式與測試、三份測量紀錄、模型授權及取得權重的工具，不包含約 379 MiB 的權重本體。從解壓後的目錄使用 Python 3.11 以上虛擬環境，需要可編譯 llama.cpp 的 C++ 環境。權重下載使用固定版本的資料封存檔與 SHA-256 核對，完成後離線推論。若已另行下載 GGUF，將檔案放在 models 內即可省略下載步驟。

```sh
sha256sum -c --quiet SHA256SUMS.txt
cd checkout
python -m pip install -e '.[dev]'
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install llama-cpp-python==0.3.16 opencc-python-reimplemented==0.1.7
python -m benchmarks.tcfd.weights08 --out ../models
python -m benchmarks.tcfd.agent08 --model ../models
```

若 models 內已存在同名授權或權重檔，下載工具會拒絕覆寫。隨附授權放於 model-info。要重算各版的來源雜湊和統計，不需載入權重。由解壓根目錄依序執行，務必使用對應版本的程式。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:.
(cd baseline && python -m benchmarks.tcfd.panel08 --verify ../panel)
(cd recheck/checkout && python -m benchmarks.tcfd.panel08 --fresh --verify ../panel)
(cd checkout && python -m benchmarks.tcfd.panel08 --fresh --verify ../regression)
(cd checkout && python -m pytest -q tests/test_tcfd*08.py)
python dashboard.py
```

有獨佔硬體電表時，再於 checkout 執行 `python -m benchmarks.tcfd.panel08 --fresh --out ../metered --require-energy`。只涵蓋 CPU 封裝，無法推論整機用電。程式基底為 mochi0950504/cadence-fork 的 3f7f7c8c，保留 Cadence GPL 授權。
