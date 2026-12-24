# TFCD 基準審計與分岔原型

基準倉庫 `cadence-fork` 停在 `37cad258`。`src/cadence` 與上游 `3f7f7c8`（1.0.0rc1）相同。部署設定見 `DEPLOY.md` 與 `config.json`。

重跑：

```sh
python tfcd/run_tfcd_audit.py all
```

## 已測到的事實

聯想區盲區成立。8 個種子在線索改變後，聯想區 surprise 最大值都是 0.0，感覺區最大值都是 2.996。見 `receipts/residual.json`。

`memory_choice` 在規則反轉上鎖住。20 個種子裡，預設 `live` 的反轉尾段正確率平均 0.978，20/20 達到 80%。`memory_choice=True` 平均 0.515，只有 2/20 達到 80%。見 `receipts/reversal20.json`。

學習會轉座標。160 步 `live` 之後，同一線索的聯想激活平均餘弦 0.394，Procrustes 對齊後餘弦 0.989。見 `receipts/drift.json`。

本機暖機後 `live` 的 p50 是 2.38 ms，p99.9 是 9.15 ms。200 步裡有 149 步超過 1 ms。沒有能量計。見 `receipts/realtime.json`。

## 分岔

A. 建議 A2。A1 重解 bath 後錨點漂移中位數 0.344。A2 插入 FrozenBurgBath 後錨點漂移 0.0，插入中位延遲 1.29 ms。見 `receipts/fork_a.json`。

B. 原生 B1 在 reward=0 時，幼年期之後保持平靜，迷宮覆蓋熵 1.38。B2 加上電視標準差抑制後，迷宮熵 2.09，Noisy-TV 尾段喚醒 0.0。迷宮尾段喚醒仍有 0.70，還不能當作出貨控制律。見 `receipts/fork_b.json`。

C. 線上 C1 仍鎖在 memory_choice。存檔交換的 C2 把反轉尾段降到 0.467，p99.9 升到 40.1 ms。兩項都比 C1 差。見 `receipts/fork_c.json`。

## 閘門

幾何盲測對 `atlas_v2_local_smoke_20m` 是 INCONCLUSIVE。目錄裡只有 `manifest.json`，`.npz` 不在 checkout 裡。合成配對資料上的 Procrustes 不能代替這道閘。

生命週期閘未過。memory_choice 鎖沒有解開。

1 ms 閘未過。選定的 20 ms 桌面閘在本機 5 次 healthcheck 通過，p99.9 中位數 9.18 ms，最大 11.96 ms。沒有能量計，10 倍能耗仍無收據。

不變量：球面範數誤差 1.1e-16，FrozenBurgBath 錨點差 0.0，因果前綴洩漏 0.0。Schmitt 脈衝列能喚醒並回到平靜。完整 ANS 狀態機與 TLA+ 還沒做。
