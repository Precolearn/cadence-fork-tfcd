# TCFD 11 ｜ 用學過的步驟完成新組合

[整體報告](TCFD-11.pdf) · [離線互動報告](index.html) · [架構與操作](checkout/benchmarks/tcfd/AGENT11.md) · [組合實例](chat-compose.png) · [逐題回答與判讀 CSV](answers.csv) · [長測狀態](mission/status.json)

可以開始試用限定工作範圍的中文代理。它能組合查文件、計算、比較、讀檔和寫檔，並在來源矛盾或已知授權疑義時停止。中文語意、工具規格和驗收條件仍依賴主程式與小型語言模型。Cadence 接管二元技能重用決策及工具類別控制。未驗證無限制開放任務、跨日記憶、通用推理或低耗能。

## 在雲端主機上試用

```sh
cd /workspace/cadence-fork
.venv/bin/python -m benchmarks.tcfd.agent11 --trace
```

或使用主機本機的 8771 埠。若網頁服務已停止，可執行 `.venv/bin/python -m benchmarks.tcfd.serve11 --online`。查 GitHub 公開專案會傳送明確指定的搜尋詞，離線時請省略 `--online`。私人工作目錄為 `/workspace/TCFD-11/work`。檔案不覆寫，這個版本僅建議用於無敏感資料的獨立測試目錄。

1. 查文件『青禾筆記本』4 本及『山嵐鉛筆』6 支，總共多少元？
2. 查文件『朝霧茶』2 盒加運費 30 元，總共多少元？
3. 查文件『花田餅乾』6 包，平均分給 3 人，每人幾元？
4. 重設
5. 依文件『青禾筆記本』4 本和『山嵐鉛筆』6 支，加運費 36 元，平分給 3 人，每人多少元？
6. 查文件『白鷺計畫』，再計算 84 / 7，最後把以上結果存成 report.txt。

第 5 步應得到每人 100 元，第 6 步會建立並回讀 report.txt。可輸入「列出技能」、「讀取 report.txt」、「清除經驗」。技能存於 SQLite，重設對話會保留技能，清除經驗才會移除。中文授權判讀為規則式，不能用來執行敏感操作。

## 各批測量請分開解讀

| 系統 | 首批任務 | 首次新組合 | 舊技能保留 | 交付版另出四題 | 另出四題生成次數 |
|---|---:|---:|---:|---:|---:|
| 純 LLM | 6/11 | 0/6 | 3/3 | 0/4 | 4 |
| LLM＋工具 | 11/11 | 2/6 | 5/5 | 4/4 | 4 |
| TCFD 08 | 1/11 | 0/6 | 2/2 | 0/4 | 8 |
| TCFD 09 | 5/11 | 0/6 | 4/4 | 0/4 | 0 |
| TCFD 10 | 8/11 | 1/6 | 5/5 | 0/4 | 0 |
| TCFD 11 | 11/11 | 2/6 | 5/5 | 4/4 | 0 |
| 11 清空經驗 | — | 2/6 | — | 4/4 | 4 |
| 11 固定路由 | — | 2/6 | — | 4/4 | 0 |

- [凍結首測](review.md)與[事前判準](holdout.md)對應 `frozen/` 和 `panel/`，共 174 筆。第一版在「折後」與「一次運費」上停止，六題新組合有四題未完成。首測程式只供重現，曾在延後同意的語句中提前執行。請使用交付版。
- [交付版回歸](checkout-review.md)對應 `checkout/` 和 `checkout-panel/`，66 筆。加強授權、計價和範圍核對，另加入多分支彙整。工具組與 11 原題均為 6/6。已知題回歸與新題測量分列。
- [交付版新題](fresh-review.md)在程式固定後再出四道新技能組合，32 筆。09、10、11 另重播首批 11 題重建記憶，三者資料庫指紋均與各自當初最終副本一致。33 筆重播不計入新題評分。每次測試獨立取用記憶副本。四題中 11 重組成功且沒有喚醒語言模型，固定路由也辦到。沒有證據支持原生路由優於簡單規則。純 LLM 在兩題要求存檔時沒有實際工具，舊版的工具覆蓋也有差異。
- 各批採同一款 Qwen3-0.6B Q4_K_M。出題助理依可見主張、文件與實際檔案效果覆核，未經外部專家仲裁。錯誤率僅以含可核對陳述的答覆為分母，詳見各批表格。另有[五項本機工作](extra-cases.json)及[驗收結果](extra-results.json)，共通過 5/5。
- [電表探測](meter.json)沒有可用讀數，全部 305 筆計時試驗均缺實測焦耳。每成功任務耗能應包含失敗與重試。若有獨佔且能讀取 RAPL 的 Linux 主機，使用 `panel11 --require-energy`。模型呼叫和 CPU 秒數無法換算出實際焦耳。
- [四種子診斷](native-proof.json)採用人工控制的重複操作和干擾。重讀減少都來自種子 21。沿用接令時的動作有時與當下神經動作不一致，初始錯誤也可能延續。這種快取效果不能證明已學會長期自主目標維持。
- [即時任務](mission/README.md)使用凍結版，每分鐘進行四次中文追問，每種策略一次。雲端工作區持續運作才可累積 24 小時，缺口不補樣。下載檔為快照，請按各自的時間戳判讀。另有 [08](history08.json)、[09](history09.json)、[10](history10.json) 的進度快照。

## 下載後重現

ZIP 不含模型權重、私人對話和 SQLite。模型出處和授權在 model-info。建議 Linux、Python 3.11 以上虛擬環境與可編譯 llama.cpp 的 C++ 工具。若已有權重，放入 models 目錄後略過下載。

```sh
sha256sum -c --quiet SHA256SUMS.txt
cd checkout
python -m pip install -e '.[dev]'
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install llama-cpp-python==0.3.16 opencc-python-reimplemented==0.1.7
python -m benchmarks.tcfd.weights08 --out ../models
python -m benchmarks.tcfd.agent11 --model ../models
```

離線重算從解壓根目錄執行。使用與紀錄相符的原始碼指紋。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:.
(cd frozen && python -m benchmarks.tcfd.panel11 --verify ../panel)
(cd frozen && python -m benchmarks.tcfd.mission11 --out ../mission --verify)
(cd checkout && python -m benchmarks.tcfd.panel11 --verify ../checkout-panel)
(cd checkout && python ../fresh11.py --verify)
(cd checkout && python -m pytest -q tests/test_tcfd*11.py)
python dashboard.py
```

需要另外執行四題模型重測時，從 checkout 執行 `PYTHONPATH=src:. python ../fresh11.py --out ../fresh-repeat`。互動頁直接開啟 index.html 即可使用。
