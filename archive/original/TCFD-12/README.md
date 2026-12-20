# TCFD 12 ｜ 中文語意、任務組合與西洋棋

[六頁評估報告](TCFD-12.pdf) · [逐題互動分析](index.html) · [開局與離線棋局回放](game.html) · [中文代理使用說明](checkout/benchmarks/tcfd/AGENT12.md) · [棋手與 Grok 操作說明](checkout/benchmarks/tcfd/CHESS12.md)

## 先讓 TCFD 下棋

TCFD 執白，第一步已下 **1.e3**。實際 Grok 尚未回應。雲端瀏覽器安全政策未授權繼續操作，本機也未設定 xAI 金鑰。沒有發出付費請求。若要手動轉交，複製 [首次局面](grok-start.txt) 給 Grok，請它只回覆一步合法 UCI。回到本機棋盤，輸入對方的回覆即可驗證並由 TCFD 應手。後續請使用棋盤的最新提示。手動轉交無法驗證對手身分。

雲端主機已安裝棋規庫。本機西洋棋服務使用 8772 埠，中文工作室使用 8773 埠。若要重新啟動其中一項，可從儲存庫根目錄執行對應命令。

```sh
.venv/bin/python -m benchmarks.tcfd.board12
.venv/bin/python -m benchmarks.tcfd.serve12
```

也可使用終端機直接從 [1.e3 的開局棋譜](opening.pgn) 繼續。下列命令在雲端專案根目錄執行，輸出檔名必須尚未使用。

```sh
.venv/bin/python -m benchmarks.tcfd.chess12 --opponent relay --resume ../TCFD-12/opening.pgn --out my-match.pgn
```

[本機棋盤畫面](board.png)是第一步後的畫面。網頁回放檔可離線查看，繼續運算要啟動本機服務或終端機。白方對隨機黑方的 [85 手完整棋譜](local.pgn) 和 [逐步紀錄](local.json) 是單獨驗收，白方在 43.Rf8# 將死。白方使用從隨機自我對局結果訓練的 Cadence 局面評分、兩層搜尋及 python-chess 棋規庫。這場不能推論對 Grok 的勝率。棋手和語意代理使用不同的 Cadence 模型。

## 五組比較

原生語意分支從 144 句單步示例訓練，不再增加測試題、領域詞或商品的運算規則。輸入仍有明確限制，引號綁定欄位，分號分隔二元運算，後段沿用前段結果。首批 10 題中包含兩題資料問題。每個系統各有 5 題前測及 5 題後測，6 道跨領域組合題每題獨立從首批結束時的記憶副本出發。試驗使用本機 Qwen3-0.6B Q4_K_M。

| 系統 | 陌生通過 | 組合通過 | 陌生錯誤／有主張 | 組合錯誤／有主張 | 保留 | 模型生成次數（陌生、組合） |
|---|---:|---:|---:|---:|---:|---:|
| 純 LLM | 5/10 | 0/6 | 1/5 | 4/5 | 3/3 | 10、6 |
| LLM＋工具 | 3/10 | 0/6 | 3/5 | 這批無主張 | 5/5 | 11、11 |
| 固定規則 | 2/10 | 0/6 | 8/9 | 5/5 | 5/5 | 19、12 |
| TCFD 11 | 2/10 | 0/6 | 8/9 | 5/5 | 5/5 | 19、12 |
| TCFD 12 | 9/10 | 1/6 | 1/9 | 2/3 | 5/5 | 3、6 |

TCFD 12 原生動作在八道單步數量題答對七題，在六道組合題中完整通過一題，三題停下澄清，兩題選錯運算。少量測試無法證明一般推理能力。錯誤率以有可檢核主張的回答為分母。由出題助理按事先凍結的判準覆核，未經外部專家仲裁。原始資料見 [判準](holdout.md)、[覆核](review.md)、[逐題 CSV](answers.csv)、[模型輸出](panel/tasks.jsonl)及[語意對照](semantic-proof.json)。

[電表檢查](meter.json)未發現硬體封裝能量計數器，每成功任務實體耗能缺測。請參閱[實機量測方法](energy.md)。[24 小時實時狀態](mission/status.json)和[指標定義](mission/README.md)獨立於上表。主機運作期間每分鐘採樣，保留缺口，不補算。下載資料及 PDF 均為快照。

## 從下載包重現

ZIP 排除私人工作區和模型檔。開局、回放及西洋棋代理無需 Qwen。建議 Linux、Python 3.11 以上虛擬環境，解壓後從根目錄執行。

```sh
sha256sum -c --quiet SHA256SUMS.txt
cd checkout
python -m pip install -e '.[dev]' chess==1.11.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:.
python -m benchmarks.tcfd.panel12 --verify ../panel
python -m benchmarks.tcfd.mission12 --verify --out ../mission
python -m pytest -q tests/test_tcfd*12.py
python -m benchmarks.tcfd.board12
```

中文模型與新一輪評估使用下列額外命令。GGUF 的來源與授權見 model-info。請在新輸出目錄重測，若需所有任務均有電表讀值，另加 `--require-energy`。

```sh
CMAKE_BUILD_PARALLEL_LEVEL=3 python -m pip install llama-cpp-python==0.3.16 opencc-python-reimplemented==0.1.7
python -m benchmarks.tcfd.weights08 --out ../models
python -m benchmarks.tcfd.panel12 --model ../models --out ../panel-new
python -m benchmarks.tcfd.serve12 --model ../models
```
