# TCFD 10 ｜ 中文工具代理和技能形成

[五頁評估報告](TCFD-10.pdf) · [離線互動報告](index.html) · [架構與操作](checkout/benchmarks/tcfd/AGENT10.md) · [實際執行](chat-tools.png) · [跨情境重用](chat-memory.png) · [技能狀態](chat-skills.png) · [逐題覆核](review.md) · [測試規則](holdout.md) · [原始回答 CSV](answers.csv)

## 操作

本次雲端主機已有本機模型。開啟終端機，輸入下列命令。

```sh
cd /workspace/cadence-fork
.venv/bin/python -m benchmarks.tcfd.agent10 --online
```

可依序輸入「查文件『青禾筆記本』4 本和『山嵐鉛筆』6 支，合計多少元？存成 bill.txt」、「重設」、「依文件『朝霧茶』2 盒與『花田餅乾』3 包，總共幾元？存成 gift.txt」、「列出技能」、「讀取 gift.txt」。初次使用示例會得到 264 元與 285 元。相同檔名無法覆寫。「重設」保留技能，「清除經驗」清空技能表。使用「離開」退出。

網頁版在雲端主機本機 8770 埠。若服務已停止可執行 `.venv/bin/python -m benchmarks.tcfd.serve10 --online`。外部查詢只支援 GitHub 公開專案搜尋，查詢詞會送至 GitHub。省略 `--online` 即可離線使用。工作目錄為 `/workspace/TCFD-10/work`。文件放在 docs 子目錄，建立的文字檔在 files 子目錄。下載版預設在家目錄下的 .tcfd10。此 MVP 的程序記憶保存在主程式的 SQLite 中，未改動模型權重。

## 比較結果

每一組使用 Qwen3-0.6B Q4_K_M。下表為首測事後逐答覆核，斜線前後為分子與分母。最後一欄為兩批任務的模型呼叫總次數，未計入舊技能探測。出題助理於檢視實際回答前固定判準，未經外部專家仲裁。

| 系統 | 首批通過 | 遷移通過 | 首批錯誤／有陳述 | 遷移錯誤／有陳述 | 舊技能保留 | 呼叫次數 |
|---|---:|---:|---:|---:|---:|---:|
| 純 LLM | 6/12 | 2/6 | 5/11 | 3/6 | 4/4 | 12、6 |
| LLM＋工具 | 12/12 | 6/6 | 0/12 | 0/6 | 5/5 | 12、6 |
| TCFD 08 | 3/12 | 0/6 | 0/2 | 無分母 | 2/2 | 22、12 |
| TCFD 09 | 4/12 | 0/6 | 0/5 | 0/2 | 5/5 | 3、1 |
| TCFD 10 | 12/12 | 6/6 | 0/12 | 0/6 | 5/5 | 6、0 |
| 10 每題清空技能 | 未測 | 6/6 | 未測 | 0/6 | 未測 | 未測、6 |

12 題首批依序運行，前面形成的程序可用於後面。10 在其中有 4 次重用已驗收的多步技能，其餘零呼叫還包括直接查表或算式。遷移每題均在新會話、更換參數和題材後執行，包括兩品項合計、固定運費及預算餘額。依賴圖相近，證據只能支持有限程序遷移。清空技能後成功率不變，無法由此證明記憶提高正確率。08 和 09 使用原本工具範圍，無法處理部分多項需求。低回答覆蓋率也可能帶來很少的可觀察錯誤。自動評分對缺資料的自然語言表述較嚴格，純 LLM 與 08 的首批自動通過數分別為 5 與 2。

舊技能保留以初次通過的項目為分母。前後測採相同的 5 題。重複測試已知題、固定權重及樣本小，不能證明長期不遺忘。另有一次主動的[技能生命週期測試](verified-cycle.json)，在相同流程遭遇價格矛盾時暫停、改價後重新驗收，穿插 96 輪無關算術後確認到期，下一次才重新規劃。

## 版本與證據

- `frozen/` 對應 `panel/` 和 `mission/`。首測共 146 次，包含五組前後測與空白技能對照。
- `revision/` 對應 `release/`。加強條件寫入、價格區間、折扣、單位和額外數量的防護後，兩個更新組各通過 12/12 和 5/6。「一批」一度被判為額外品項。
- `checkout/` 是交付版，對應 `checkout-panel/`。修正批次量詞後兩組各通過 12/12 和 6/6，10 在遷移階段仍為零次呼叫。兩輪加測各 62 次，已知題回歸不當作額外陌生任務。互動面板可切換初次覆核、初次自動和交付版自動評分。
- 三批共 270 個評測區間均無實測焦耳。[硬體探測](meter.json) 未發現 RAPL 或其他可用電表。具備硬體計量的 Linux 主機可加 `--require-energy` 重跑。分子需包含失敗與重試，分母為成功數。模型呼叫與 CPU 時間均不能代替焦耳。部分測量時段有其他程序並行運作。
- [10 真實時間紀錄](mission/status.json) 及[評分定義](mission/README.md) 獨立於首測，預計每分鐘一輪，最多 1,440 輪。另附 [09 快照](history09.json) 和 [08 快照](history08.json)。09 已通過 30 分鐘連續檢查點。08 混合組第 363 分鐘答案正確但超過 15 秒，依協議記為一次違規和一次由對轉錯。資源競爭可能增加逾時，無法直接視為記憶衰退。請以時間戳、缺口與完整標記確認進度。工作區持續運作才會繼續採樣，下載的報告均為快照。

## 下載後重現

建議使用 Linux、Python 3.11 以上虛擬環境與可編譯 llama.cpp 的 C++ 工具。ZIP 排除私人工作目錄與 379 MiB 權重，模型來源與授權在 model-info。已另下載權重時，放入 models 目錄並跳過下載步驟。

```sh
sha256sum -c --quiet SHA256SUMS.txt
cd checkout
python -m pip install -e '.[dev]'
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install llama-cpp-python==0.3.16 opencc-python-reimplemented==0.1.7
python -m benchmarks.tcfd.weights08 --out ../models
python -m benchmarks.tcfd.agent10 --model ../models
```

離線驗證請從解壓根目錄執行。各批對應不同來源指紋。查看互動頁面直接開啟 index.html 即可。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:.
(cd frozen && python -m benchmarks.tcfd.panel10 --verify ../panel)
(cd frozen && python -m benchmarks.tcfd.mission10 --out ../mission --verify)
(cd revision && python -m benchmarks.tcfd.panel10 --verify ../release)
(cd checkout && python -m benchmarks.tcfd.panel10 --verify ../checkout-panel)
(cd checkout && python -m pytest -q tests/test_tcfd*10.py)
python dashboard.py
```
