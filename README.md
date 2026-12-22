# TFCD 0.3.1 · 持續學習研究分支

> **最終目標**
>
> TFCD 的最終目標是打造一個能以極低能耗即時感知世界、主動探索、持續學習與自主演化，並從經驗中形成記憶、語言、推理及跨領域理解能力的通用人工智慧生命體。
  智能是否能夠透過持續與世界互動、形成記憶、建立概念及修正自身模型，逐漸產生語言與推理能力，而不必完全依賴大規模 Transformer 預訓練？

TFCD 是一套研究即時決策與持續學習的控制器。前景 S1 負責當下的選擇，背景 S2 從已發生的回饋更新模型。背景資料超過 8 ms 時，S1 會改用本地記憶。

**想試用這個分支，請看 [互動實驗室](docs/lab.md)。** 先讓它觀察人體動作、挑選片段詢問名稱，再示範同名路徑，讓它依新訊號在不同模擬環境選鍵。也可以用筆畫指稱走過的路徑、用兩句示範教出新語序，或試試不給座標的裝置盲測。版本為 `0.3.1+research.1`，仍有誤判，尚未通過實機驗收。

也可以從「[自主棲地](tfcd-runtime/research/HABITAT.md)」開始，讓它挑訊號、學路、到站取補給。暫停後改變補給條件，回看它如何修正先前的解釋。

[實驗結果與檢核表對照](tfcd-runtime/research/RESULTS.md) · [重現與驗證](tfcd-runtime/research/REPRODUCE.md) · [研究報告的 69 個連結](tfcd-runtime/research/SOURCES.md)

既有 [模型介紹與能力範圍](docs/overview.md)、[安裝與第一個範例](docs/quickstart.md) 和下列數據說明記錄 0.3.1 基準。這兩條路都不需要下載歷史 ZIP。

| 我想做什麼 | 從這裡開始 |
|---|---|
| 看 TFCD、LLM 和 Cadence 有何不同，能不能對話 | [模型介紹與比較](docs/overview.md) |
| 看 S1、S2 和好奇心如何運作 | [架構圖與決策流程](docs/architecture.md) |
| 了解記憶存放位置、容量及重啟後保留的資料 | [記憶配置](docs/memory.md) |
| 用自己的資料訓練，或調整重播次數 | [訓練與更新](docs/training.md) |
| 查看正確率、延遲、實機限制和下一步 | [實測結果](docs/results.md) · [研究方向](docs/roadmap.md) |
| 找原始碼、設定檔或部署指令 | [執行套件](tfcd-runtime/) · [預設設定](tfcd-runtime/config/default.toml) · [部署指南](tfcd-runtime/docs/deployment.md) |

目前僅供離線研究與影子試用，實體致動固定關閉。硬即時期限與節能倍率仍待實機驗證。

## 其他入口

- [全部文件](docs/README.md) · [發行原始碼](https://github.com/Precolearn/cadence-fork-tfcd/commit/7a160e04008525ac6ddac37d845adebdfdea988c) · [授權](tfcd-runtime/LICENSE)
- **舊版 TCFD 01–16** 是另一個歷史研究系列。找舊報告、棋局或模型請看[分組索引](archive/README.md)，需要原始壓縮檔再看 [ZIP 清單](archive/downloads.md)。
