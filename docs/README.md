# TFCD 0.3.1 文件

[返回首頁](../README.md)

研究分支新增 [互動實驗室](lab.md)、[結果與限制](../tfcd-runtime/research/RESULTS.md) 及 [重現指令](../tfcd-runtime/research/REPRODUCE.md)。下方 01–07 文件保留基準版本的歷史範圍。

先了解模型可以讀 [介紹與比較](overview.md)。已經想動手試跑，直接開啟 [安裝指南](quickstart.md)。

| 文件 | 內容 |
|---|---|
| [01　模型介紹與比較](overview.md) | 能做什麼、七種輸入模式、語言能力與架構差異 |
| [02　安裝與第一個範例](quickstart.md) | 安裝、命令列、測試與實機驗收 |
| [03　S1、S2 與模型演算法](architecture.md) | 前景決策、背景更新、因果檢驗、兩維求解器與幾何表徵 |
| [04　記憶配置](memory.md) | 各層資料的容量、讀寫位置、生命週期與復原限制 |
| [05　訓練與更新](training.md) | 從回饋學習、平面運動擬合範例、語義資料與對照組 |
| [06　實測結果](results.md) | 規則反轉、英文配對、誤喚醒、延遲與能源驗收 |
| [07　核心困難與發展方向](roadmap.md) | 尚未解決的問題、可驗證的里程碑與對話介面構想 |

## 開發者參考

- [程式碼與建置](../tfcd-runtime/README.md) · [設定檔](../tfcd-runtime/config/default.toml) · [回訪記憶範例](../tfcd-runtime/examples/README.md)
- [輸入輸出與原生 ABI](../tfcd-runtime/docs/interfaces.md) · [數學與同步契約](../tfcd-runtime/docs/contracts.md) · [部署與實機驗收](../tfcd-runtime/docs/deployment.md) · [專用硬體時限測試](../tfcd-runtime/docs/hardware-trial.md)
- [第三方授權](../tfcd-runtime/licenses/NOTICE.txt) · [舊 TCFD 研究與下載](../archive/README.md)
