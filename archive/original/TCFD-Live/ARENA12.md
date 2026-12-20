# TCFD 12 自動對弈與觀戰

白方沿用種子 21 的 TCFD 12 棋手。黑方可以是由 xAI 文字 API 回覆的 Grok，或種子 32 的 TCFD 12。開局採標準棋位。雙方在首次可依規則主張和局時結束。使用獨立的 [Stockfish 賽後評估](JUDGE12.md)，不讓棋手取得引擎建議。

## 在這個雲端環境開始

1. 在 [xAI Console](https://console.x.ai/) 建立有文字模型權限和可用額度的 API 金鑰。先在供應商端設定合適的用量限制。網頁版 Grok 登入狀態不會自動授權 API。
2. 在「編輯環境」填入個人密鑰 `XAI_API_KEY`，限定 HTTPS 目的地 `api.x.ai`，確認網路允許該網域。若要在自己的裝置開啟個人預覽，加入 HTTP Previews 埠 `8774`，選「套用至此聊天」。若要重用設定，儲存並發布。不要把密鑰貼入聊天、棋盤、程式碼或命令列參數。
3. 在這個聊天指定 Grok 文字模型與本局請求上限，也可以直接在終端機完成以下步驟。預設從可用清單選模型，然後輸入整局請求次數。啟動後不需轉貼走法。

雲端已有觀戰服務時，只啟動下棋程序。以下命令會使用計費 API，請先確認模型及費率。

```sh
cd /workspace/cadence-fork
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.tcfd.arena12 --grok --opening ../TCFD-12/opening.pgn --dir ../TCFD-Arena/match
```

若模型不支援列舉，使用 `--model` 指定帳號可用且支援 Chat Completions 的 Grok 模型 ID。可用 `--max-requests` 指定整局上限，兩項齊備時會直接開始。金鑰全程只在後端。每次要求只送出要贏棋的指示、完整公開 UCI 棋譜、目前 FEN、合法著法和必要時的格式更正提示，最多生成 1,024 個 token。每次都是新請求，棋譜由系統重送，無法證明 Grok 有跨請求內部記憶。白方沿用凍結的局面評分與兩層搜尋，無棋局中更新權重機制。

### 觀戰與續局

服務已在執行時無需重啟。雲端環境若重啟，可另開終端機執行以下唯讀服務。缺少歷史實驗目錄時，可省略對應的 `--demo` 或 `--mission`。服務只提供棋盤與公開觀測資料，沒有可觸發收費的 HTTP 操作。只有在受控的雲端預覽網路使用全介面監聽。

```sh
cd /workspace/cadence-fork
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.tcfd.watch12 --host 0.0.0.0 --port 8774 --dir ../TCFD-Arena/match --demo ../TCFD-Arena/demo --mission ../TCFD-12/mission/status.json
```

點「Grok 實戰」或「本機回放」切換棋譜。最新一手會隨棋局前進。往回選棋步可以暫離實況，按最右一手回到最新局面。金色是實際著法，綠色是引擎選出的替代著，紅色標示被將軍的王。下方中文任務是獨立實驗，每分鐘採樣，追蹤滿 1,440 分鐘前都屬暫時結果。

每局目錄中的 `match.json` 記錄每次請求與合法走步，`game.pgn` 供回放，`judge.json` 為終局覆盤。每次派送前先寫入額度，避免重啟重置。非法回答或短期限流每手最多重試兩次，重試同樣占用額度。授權失敗、服務錯誤、斷線、逾時、額度用完或達安全手數會暫停。逾時亦可能計費。絕不以隨機著代走，不判模型落敗。整局可設 1–200 次走棋請求，上限不是金額，也不保證一定能走完。模型清單查詢是另外的 GET。程序需維持運作。按 Ctrl+C 中止後，使用相同目錄和原模型續局。請保留原存檔，勿手動改寫。

```sh
python -m benchmarks.tcfd.arena12 --grok --dir ../TCFD-Arena/match --resume
```

## 下載後在自己的電腦執行

使用 Python 3.11 以上。在壓縮包解開的程式目錄（含 pyproject.toml）執行。Windows 可將 `. .venv/bin/activate` 換成 `.venv\Scripts\Activate.ps1`。請從可信來源安裝 Stockfish，加入 PATH 或在啟動時傳入 `--engine` 加執行檔路徑。缺少引擎仍可下棋並保存 PGN。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e . chess==1.11.2
python -m benchmarks.tcfd.arena12 --grok --show
```

若未設定金鑰，程式會在互動終端機隱藏輸入。選好模型與預算後，本機會啟動唯讀棋盤。桌面瀏覽器若未自動開啟，可使用終端機顯示的本機位址。續局沿用上述命令並加入 `--resume`。若只想驗證棋手和觀戰頁，以下命令完全離線，請在未使用的目錄執行。

```sh
python -m benchmarks.tcfd.arena12 --self-play --dir trial --show
python -m benchmarks.tcfd.watch12 --dir trial --export trial.html
```

第二行可在對局結束後另開終端機執行。HTML 是獨立快照。若使用雲端的 24 小時追蹤紀錄，請依 [TCFD 12](AGENT12.md) 另行驗證。短暫測試不代表已完成 24 小時。

## 讓獨立 Codex 子代理執黑

這個模式沒有 xAI 請求。先從儲存庫根目錄準備一局，使用一個全新目錄。若 8774 已服務其他棋局，可選另一個可用埠。觀戰服務只讀取棋局。若需同步顯示獨立的中文任務監測，加上 `--mission` 和該實驗的 status.json 路徑。

```sh
python -m benchmarks.tcfd.duel12 --dir live --prepare
python -m benchmarks.tcfd.watch12 --dir live --port 8774
```

另一個終端執行以下命令啟動白方。按 Ctrl+C 可暫停，同一命令可續局。種子 21 的 TCFD 12 依自己評分選棋，為方便觀看，每次白棋落子前另等待 2.8 秒。紀錄中的白方耗時計算選棋時間，黑方耗時包含取得棋盤、模型作答、工具和傳遞時間。

```sh
python -m benchmarks.tcfd.duel12 --dir live --play
```

執黑需要一位已啟動、可以執行命令的獨立子代理。此模組不會自行建立或購買模型。安排該子代理只使用以下介面，不查閱既往棋局、程式、引擎或其他棋手建議。第一行取得棋位及合法著法。從輸出讀取目前的半回合數 PLY 與 UCI 合法著法，第二行由子代理替換兩個變數並送出選擇，會等待白方回應，再回傳新棋位。循環直到 over。逾時可用第一行重新讀取。人類觀戰者無須逐步傳話。

```sh
python -m benchmarks.tcfd.duel12 --dir live --turn
python -m benchmarks.tcfd.duel12 --dir live --reply "$PLY" "$UCI"
```

賽後執行驗證與覆盤。第一行逐手重算白棋並核對黑棋採用的 UCI 檔、完整 PGN 和結果。紀錄無法單獨認證執棋者身分。第二行只在安裝 Stockfish 時執行，若 judge.json 已存在，可改用新檔名。觀戰頁只載入與完整棋譜指紋相符的 judge.json。

```sh
python -m benchmarks.tcfd.duel12 --dir live --verify
python -m benchmarks.tcfd.judge12 live/game.pgn --out live/judge.json
python -m benchmarks.tcfd.watch12 --dir live --export replay.html
```
