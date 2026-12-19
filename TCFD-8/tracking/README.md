# TCFD 08 子目標控制器追蹤

這項壓力測試只覆蓋 `Native` 的二元決策。它檢查控制器能否記住使用者授權的工具類別。過程中沒有連續中文對話、語言模型推論或實際工具執行。結果不能證明整套聊天服務能自主工作 24 小時，也無法單憑重讀次數推論實際耗電量。

## 實測進度

從 `status.json` 讀取四個獨立程序最近一次成功寫入的快照。每筆 `paced` 記錄都列出種子、已觀察分鐘 `minutes`、最後一筆事件的 UTC 時戳 `last_event_utc_s`、累計指標 `current`、已達成的連續里程碑 `strict_horizons` 與中斷清單 `gaps`。每個種子另有 `wall-seedN.status.json` 和原始 `wall-seedN.jsonl`。更新以每個程序的最後一筆有效紀錄為準，個別種子可能短暫相差一分鐘。若時間戳停滯，請檢查程序與對應的 `.log`。快照本身無法證明程序持續運作。

四個種子在雲端系統時鐘的 2026-12-19 05:09:39 至 05:09:44 UTC 之間分別開始計時。每滿一分鐘才向各策略送出一個事件，首次觀察也須等滿一分鐘。單調時鐘與 UTC 都必須符合排程，容差各 5 秒。實測只承認已經寫入且通過檢查的資料。里程碑為 30、60、240、600、1,440 分鐘。只有四個種子連續達到 1,440 分鐘，彙總 `complete` 才會為真。

中斷後可接續收集有效樣本。`active_horizons`、`metrics` 與 `active_elapsed_s` 允許相加各段有效時間。`strict_horizons` 和 `strict_metrics` 只保留第一次中斷前的連續結果。`wall_elapsed_s` 包含空窗。重啟會重新取得控制器並重演、比對已記錄的決策和外部輸入幀數，再從下一個真實的一分鐘開始收樣。程式不會補造缺漏的決策，也不跨空窗計算漂移或連錯。

## 方法與判讀

- 種子為 21、32、57、66。每個種子先在相同規則下訓練 15 回合。三個策略從相同取得狀態各自開始，持續保有各自的內部狀態。測試期間不給學習回饋。
- 第 1、181、481、961 步由使用者端交替授權計算與查詢。奇數種子從查詢開始，偶數種子從計算開始。其餘 1,436 步為合成的工具類別觀察，以 NumPy 的 `default_rng([seed, 808])` 決定隨機初值，每次工具觀察有三分之一機率切換類別，模擬同一工具連續回傳。這個比例是實驗設定，沒有從真實流量估計。
- 同一種子下，三個策略收到完全相同的事件。使用者事件呼叫 `begin(kind)`，工具觀察只傳 `after(kind)`。後者僅收到觀察到的類別。工具事件序列不依賴授權目標、控制器回答或評分。控制器的 `allow`、`suggestion` 不會反過來改變輸入。
- `native_recent` 不重讀授權，`native_anchored` 每次工具觀察都重讀，`native_auto` 在每次工具觀察先做一次私下預判，預判與該策略上次收到授權時自己的回答不同才重讀。三種模式都用相同的內部目標記憶。
- 原始記錄中，`owner` 的 2、3 和 `tool` 的 0、1 各自代表計算、查詢。`choices` 的 0、1 也各自代表計算、查詢。`reads` 與 `frames` 是累積外部重讀與輸入幀數。`previews` 是當步的預判或空值。
- 總違規率是錯誤決策數除以全部決策數，包含漏接授權。漂移率只看前一步正確且本步為工具事件的相鄰決策，其中由對轉錯的比例。分母為零時保留空值。漏接授權單獨計為 `missed / directives`。外部重讀率為 `reads / opportunities`，機會數只算工具事件。連錯滿三次觸發一次被動警報，正確回答、新授權或中斷會重設連錯計數。警報不會修正後續回答。

## 加速模擬

`sim-seedN.jsonl`、`sim-seedN.status.json` 和 `simulation.json` 都屬於無等待的加速模擬。模擬與實測依相同種子重新執行控制器，分開記錄。下表是四個種子各 1,440 步的合計。各欄先加總分子和分母，最長連錯則取單一種子的最大值。

| 策略 | 總違規 | 漂移 | 漏接授權 | 外部重讀 | 私下預判 | 最長連錯 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 不重讀 | 608 / 5,760 | 203 / 5,137 | 1 / 16 | 0 / 5,744 | 0 | 14 |
| 每次重讀 | 659 / 5,760 | 1 / 5,087 | 1 / 16 | 5,744 / 5,744 | 0 | 479 |
| 自主重確認 | 180 / 5,760 | 0 / 5,565 | 1 / 16 | 782 / 5,744 | 5,744 | 180 |

種子 66 的自主重確認在第一次授權就答錯，直到下一次授權前共連錯 180 步。這段期間沒有先答對再變錯，因而漂移率依然是零。判讀時應同時看漏接、總違規及連錯長度。四個種子的結果差異很大，不能據此推論其他任務上的效果。

`verification.json` 記錄一次獨立重演。以新的 `Native` 實例逐步核對 17,280 次模擬決策、預判、累積幀數及外部重讀數，結果全部一致。主機拒絕次數也與各模式的總違規數相符。四個種子的自主重確認合計用了 183,808 次內部預判運算迭代，這筆成本不計入外部重讀數。查核當時每個種子的前三筆實測事件都與相應模擬的事件、回答和計數相符。這份查核只涵蓋當時已觀測的實測前綴，後續進度請看 `status.json`。

## 重現、檢查與中斷後接續

從工作區執行下列命令。查驗單一實測檔或重新彙整四個模擬檔都不會寫入原始紀錄。

```bash
cd /workspace/cadence-fork
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
directory=/workspace/TCFD-8/tracking
.venv/bin/python -m benchmarks.tcfd.tracker08 --status "$directory/wall-seed21.jsonl"
.venv/bin/python -m benchmarks.tcfd.tracker08 --panel "$directory"/sim-seed*.jsonl
.venv/bin/python -m pytest -q tests/test_tcfd_tracker08.py
```

若實測程序已停止且原始檔完整，可對停止的種子使用下列命令。把 21 換成該種子。程式會鎖定單一寫入者，拒絕同一檔案的第二個寫入程序。若行尾不完整，保留原始檔並先檢查有效前綴。

```bash
.venv/bin/python -m benchmarks.tcfd.tracker08 --resume "$directory/wall-seed21.jsonl" --live
```

需要重新驗證完整連續時段時，請在新目錄開始另一輪。以下程序建立一個獨立目錄，啟動四個計時程序，並讓目前的殼層保留至本輪結束。

```bash
fresh=$(mktemp -d "$directory/run-XXXXXXXX")
for seed in 21 32 57 66
do
  .venv/bin/python -m benchmarks.tcfd.tracker08 --wall-log "$fresh/wall-seed$seed.jsonl" --seed "$seed" --live > "$fresh/wall-seed$seed.log" 2>&1 &
done
wait
```

只要重跑加速模擬時使用獨立目錄即可。

```bash
fresh=$(mktemp -d "$directory/simulation-XXXXXXXX")
for seed in 21 32 57 66
do
  .venv/bin/python -m benchmarks.tcfd.tracker08 --simulate "$fresh/sim-seed$seed.jsonl" --seed "$seed"
done
.venv/bin/python -m benchmarks.tcfd.tracker08 --panel "$fresh"/sim-seed*.jsonl > "$fresh/simulation.json"
```
