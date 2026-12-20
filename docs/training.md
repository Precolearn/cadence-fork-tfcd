# 訓練與更新

[首頁](../README.md) / [文件目錄](README.md) / TFCD 0.3.1

執行下方 Python 範例前，先依[安裝指南](quickstart.md)建立並啟用虛擬環境。

本版按任務分開學習。可以用隨附模型做逐步適應，也可以從自己的平面軌跡擬合速度模型。目前沒有一條能從原始語料訓練通用對話與控制系統的命令。

## 1. 讓二元控制器從回饋學習

先選一個已驗證的創始模型。準備按時間排序的 JSON Lines，每行包含 `x`、`last_reward`、`release_ns`、`entered_ns`、`stamp_ns`。後三個值共用單調時鐘，依序為釋放、進入和提交時間。參考[六筆輸入](../tfcd-runtime/config/motor.jsonl)。

- **收集回饋。** 第一步沒有上一個動作，填 `null`。此後填上一個實際動作得到的布林結果。若換了策略，應重新向環境取得回饋，不能把舊策略的獎勵當成新動作的正解。
- **更新近期記憶。** 答對和答錯都會影響本地投票。回饋與高信心預測衝突時，先尋找可重用的情境，再考慮新建情境。
- **更新 S2。** 只對正例做局部對比更新，利用聯想表示與原型的相似度調整感測權重，同時向原權重衰減。新樣本學習率 0.035，重播為 0.002。失敗不會被自動標成另一個動作的成功樣本。係數超界時拒絕提案。
- **調節重播。** [`config/default.toml`](../tfcd-runtime/config/default.toml) 中 `replay_steps` 預設 0，可在 0–256 間調整。64 是記憶容量，256 是每次課後可執行的重播步數上限。增加重播需同時觀察舊規則保留與快照延遲。

## 2. 用自己的軌跡擬合運動器

`AffineMotion.fit` 接收同長的 xy 位置與指令陣列，另用 `lengths` 區分各段軌跡。每段首筆的歷史歸零，最後一筆不會和下一段起點組成訓練對。以下可直接執行，資料為合成示範。實際評估應按完整軌跡切分訓練集與保留集。

```python
import numpy as np
from tfcd.kinematics import AffineMotion

rng = np.random.default_rng(200)
u = rng.normal(0, 0.01, size=(100, 2))
p = np.zeros_like(u)
v = np.zeros(2)
for t in range(99):
    v = 0.6 * v + 0.4 * u[t]
    p[t + 1] = p[t] + v

model = AffineMotion.fit(p[:80], u[:80], [80])
pred = model.predict(p[80:81], p[80:81] - p[79:80], u[79:80], [u[80:81], u[81:82]])
print("兩步位置誤差", np.linalg.norm(pred[0] - p[82]))
```

此範例只在記憶體建立模型。換感測器、時間間隔或物理單位時，重新擬合後再與無歷史、反序命令及球面基準比較。不要直接覆蓋套件內已固定指紋的係數。

## 3. 訓練語義表示與測試持續適應

語義實驗以 [Platonic Manifolds](https://github.com/project-89/platonic-manifolds) 公開演算法，從 FineWeb-Edu、OpenWebMath、Foundation 的 Lean 文字與 PG-19 共 **20,119,025 詞元**重建共現統計與 Coherence Capital 圖譜。校準與測試概念分開，保留 896 個校準概念，英文詞表含 17,843 個詞。對照組保留詞元身分與詞頻處理，替換為獨立隨機單位向量，以檢查語料結構是否真的有用。

倉庫提供[推論與資料檢查](../tfcd-runtime/src/tfcd/discrete.py)。完整語料、選配詞表、全部盲測題目及圖譜重建工具另行管理。本地重建與作者的 `atlas_v2_local_smoke_20m` 二進位不可互換，亦未使用私有 `FoldCoreArchive`。

驗證持續適應時，要在時間順序中插入規則反轉、舊規則回訪、白雜訊、不可控影片和單鍵回顯。分別記錄恢復步數、舊記憶命中率、短暫探測費用及持續喚醒比例。固定隨機序列可重現歷史，新的因果檢驗必須重新抽鍵。

---

[← 記憶配置](memory.md)　·　[文件目錄](README.md)　·　[實測結果 →](results.md)
