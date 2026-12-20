# TCFD 12 西洋棋觀戰室

[開啟棋盤](index.html) · [54 秒對弈影片](TCFD-12-selfplay.mp4) · [Grok 設定與續局](checkout/benchmarks/tcfd/ARENA12.md) · [評估定義](checkout/benchmarks/tcfd/JUDGE12.md)

本地種子 21 和種子 32 下完 45 手，依雙方可主張和局便結束的規則，於 23.Kg1 三次重複和棋。[Grok 開局](opening.pgn) 目前只有白方 1.e3，尚無黑方回覆，未發出付費請求。

直接開啟 index.html，可在第 3 回合按「引擎替代著」比較 3.Qxg7 和 3.Qa4。前者實際遭 3...Bxg7 吃掉白后。播放影片時，金色標示錄下的棋步，綠色為賽後引擎替代著。左側棋盤可退回開局或拖動到任一手。上方分頁可切換兩個獨立棋局。

## 本機自我對弈

| 外顯棋步達標次數／機會 | 白方 TCFD 12 種子 21 | 黑方 TCFD 12 種子 32 |
|---|---:|---:|
| 長期規劃 | 0/15 | 9/19 |
| 策略記憶 | 0/1 | 0/1 |
| 反事實推演 | 7/18 | 13/22 |
| 失敗復原 | 3/5 | 1/4 |

[棋譜](demo/game.pgn) · [每手耗時與搜尋紀錄](demo/match.json) · [Stockfish 17.1 的實際與替代著主變例](demo/judge.json)

白方失后之後的兩次自主選擇品質達標，子力損失仍在。黑方 20...Ng3+ 與 22...Ng3+ 兩次錯過引擎預測可三手將死的 Qf2。白方 20.Kh1 與 22.Kh1 也錯過 Bxe2。每方各只有一次局面重現的機會。外顯選擇和有限引擎搜尋都不能證明模型的內在思考，也無法據此推估對 Grok 的勝率。

## 自動對局

在下載包的 checkout 目錄，依[操作說明](checkout/benchmarks/tcfd/ARENA12.md)安裝 Python 依賴後執行下列指令。第二行可在中斷時另行執行。啟動將向 xAI 傳送公開棋局資料並可能產生費用。要自動產生雙方評估，另需安裝可信的 Stockfish，放入 PATH 或提供執行檔位置。下載包未附帶該引擎及任何金鑰。

```sh
python -m benchmarks.tcfd.arena12 --grok --show --opening ../opening.pgn
python -m benchmarks.tcfd.arena12 --grok --show --resume
```

[24 小時中文任務狀態](mission/status.json)和[評量說明](mission/README.md)為獨立實驗的封存快照。下載包專供下棋，未附語言模型。即時監測服務依賴原雲端主機持續運作。互動頁顯示匯出當下的數值。
