# TCFD 09 ｜ 中文對話、工具整合與跨會話經驗

[五頁首測報告](TCFD-09.pdf) · [互動比較](index.html) · [架構、工具權限與安裝](checkout/benchmarks/tcfd/AGENT09.md) · [實際對話](chat-tools.png) · [新會話重用](chat-memory.png) · [逐題覆核](review.md) · [題庫設計](holdout.md) · [原始答覆 CSV](answers.csv)

## 直接試用

目前雲端工作區已經安裝本機語言模型。執行以下命令即可聊天。若不需要 GitHub 搜尋，省略 `--online`。

```sh
cd /workspace/cadence-fork
.venv/bin/python -m benchmarks.tcfd.agent09 --online
```

可以依序要求「依文件『青禾筆記本』，買 4 本共多少元？存成 report.txt」、「那 3 本呢？」及「讀取 report.txt」。重設後換成「依文件『山嵐鉛筆』，買 6 支共多少元？存成 pencils.txt」。已存在的檔案不會覆寫。可另試「GitHub 搜尋『transformers』」。即時查詢的搜尋詞會送到 GitHub，請勿輸入秘密或個資。此處的外部搜尋限定公開儲存庫。

網頁服務限雲端主機本機 8769 埠，沒有對外網址。可用 `.venv/bin/python -m benchmarks.tcfd.serve09 --online` 啟動。此雲端工作區使用 `/workspace/TCFD-9/work/docs/` 放文件，`work/files/` 放使用者要求新增的文字檔。下載的程式預設使用私人家目錄內的 `.tcfd09`。同一工作目錄共享工具經驗，對話本身沒有永久保存。輸入「重設」重開對話，「清除經驗」會另清空流程表。網頁版與命令列均使用相同代理。

## 實驗結論

首次任務以同一版 Qwen3-0.6B Q4_K_M 在 CPU 推論。參考主結果為逐答事後覆核。自動評分提供可重算的第二組讀數。

| 方法 | 首次任務通過 | 自動評分 | 出錯／有可查陳述 | 模型呼叫 | 零呼叫任務 | 每次成功的實際焦耳 |
|---|---:|---:|---:|---:|---:|---:|
| 純 LLM | 8/20 | 8/20 | 3/12 | 20 | 0 | 缺測 |
| LLM＋工具 | 15/20 | 16/20 | 1/17 | 19 | 3 | 缺測 |
| TCFD 08 | 7/20 | 5/20 | 7/12 | 36 | 0 | 缺測 |
| TCFD 09 | 15/20 | 16/20 | 1/17 | 14 | 8 | 缺測 |

同工具條件下，首批 09 少呼叫 5 次，差幅約 26.3%。兩組成功率及有根據程度相同。09 包含明確規則、流程記憶與原生控制器，無法將差異單獨歸因於拓樸學習。08 僅有舊工具。純模型另附同批固定文件、檔案內容、搜尋回放與 07 參考表，無法寫檔。生成文字、工具執行與輸入長度不一致。

首次遷移使用 6 題變更參數的相近新任務。09 有記憶與空白記憶均通過 4/6，分別呼叫模型 1 次及 2 次。小樣本不足以主張普遍優勢。兩批共有 110 則輸出。出題助理在凍結評分準則後逐一審閱，沒有外部專家仲裁。錯誤率只涉及這些可核對陳述，無法推論自由聊天的幻覺率。

- 首次任務及遷移紀錄在 `panel/`，對應 `frozen/`。一題先扣除再均分的語意排錯，兩個算術求值器仍一致。缺少站點時，籠統拒答也曾被自動評分當成通過。
- 後續增加授權與單位檢查、重讀時偵測矛盾、改進中文語序與文句解析。在同題重播的 `recheck/` 搭配 `revision/`，兩個修訂組各通過 19/20 和 6/6。補上中文主體與欄位間的「的」字分詞後，交付版 `release/` 搭配 `checkout/`，兩組各通過 20/20 和 6/6。後兩次都是已知題自動回歸，純 LLM 與 08 沒有重跑。交付版遷移 6 題，09 有記憶呼叫 0 次、空白記憶呼叫 3 次、工具組呼叫 6 次。這與陌生需求泛化分開判讀。
- 本機無 RAPL 封裝電表或其他支援的硬體讀值。三次正式記錄共 226 個任務區間皆缺測。每成功任務耗能需把完整有效的封裝焦耳相加，再除以成功數。硬體測試可在獨佔且有電表的 Linux 主機上加 `--require-energy`。運算時間受同機其他程序影響。互動報告的每成功 CPU 秒隨所選評分分母改變。PDF 的這項值使用自動評分分母。見 [電表探測](meter.json)。
- [即時搜尋與工具範例](demo.json) 與 [GitHub 連線紀錄](web-probe.json) 是獨立連線實測。比較實驗使用凍結的兩組 GitHub 回放，避免結果隨時間排序。文件、算式和檔案仍實際操作。
- [09 連續追問](mission/status.json) 以首測版每分鐘實際執行一次，詳見 [排程與評分](mission/README.md)。[08 連續追問快照](history08.json) 的 4 小時檢查點，混合組漂移 0/238、違規 0/240、重讀 240/240。長任務是明確範圍的 07 模擬結果追問，計時是真實經過時間。要看完整 24 小時請以 `complete`、`minutes`、`gaps` 和 `strict_horizons` 為準。工作區持續運作才會繼續採樣。PDF、下載的網頁與 ZIP 均為當時的快照。

## 從下載套件重現

解壓縮後，使用 Linux Python 3.11 以上的虛擬環境，另備可編譯 llama.cpp 的 C++ 工具。套件不包含約 379 MiB 的 GGUF。授權與來源在 model-info。可另將權重放在 models，或使用下列下載工具取得並核對固定版本。已放好 GGUF 時跳過下載。

```sh
sha256sum -c --quiet SHA256SUMS.txt
cd checkout
python -m pip install -e '.[dev]'
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install llama-cpp-python==0.3.16 opencc-python-reimplemented==0.1.7
python -m benchmarks.tcfd.weights08 --out ../models
python -m benchmarks.tcfd.agent09 --model ../models --online
```

從解壓後的根目錄離線驗證各批數據。各批程式碼的雜湊不同，請使用對應目錄。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:.
(cd frozen && python -m benchmarks.tcfd.panel09 --verify ../panel)
(cd frozen && python -m benchmarks.tcfd.mission09 --verify --out ../mission)
(cd revision && python -m benchmarks.tcfd.panel09 --verify ../recheck)
(cd checkout && python -m benchmarks.tcfd.panel09 --verify ../release)
(cd checkout && python -m pytest -q tests/test_tcfd*09.py)
python dashboard.py
```

離線閱讀直接開啟 index.html。重建網頁後應以原始 ZIP 驗證雜湊。工作目錄中的私人檔案、流程資料庫與模型權重均不會打包。
