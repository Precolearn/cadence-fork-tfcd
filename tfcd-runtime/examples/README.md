# 選配示範　把四鍵介入授權接到實際轉移學習

已安裝 tfcd-runtime 0.3.1 後從本例的上層目錄執行。每行輸入為 24 個有限實數的 JSON 陣列。第一筆沒有可供學習的前置動作。之後只有 MICRO 或滿足正進展及介入證據的 CONFIRMED 能寫入一筆已完成的轉移。按鍵僅用於模擬器，沒有實體介面。S2 工作在此 Python 範例內同步執行，時間不屬於原生 G3a。

```bash
python examples/s2_revisit.py --isolate --seed 200 < examples/observations.jsonl
```

使用 `--isolate` 保留上一庫，同時在證據被撤銷時切換至空庫。省略時只有單庫。每庫為 4 個鍵各 192 筆的近期記憶，雙庫原始向量各占 294,912 B，合計 589,824 B，另加計數和 Python 物件。查詢 `host.memory.forecast(previous, key)` 回傳最後一次符合閾值的後繼向量，若沒有紀錄則沿用原觀測。閾值 0.021 適用於此合成迷宮的數值尺度。只有最近一次被撤銷的舊庫可供 `host.previous` 檢查。範例不自動拿舊模型控制新規則。

`observations.jsonl` 為固定回放的 32 筆介面樣本。它不會隨新按鍵變化，不能用於認證可控性。程序依需求抽新鍵，輸出可以不同。獨立會話預設從未支出的第 0 對開始。若接續同一試驗，主機要以 `--spent-pairs` 提供防回滾的累計上界，不能透過不斷重啟重置錯誤預算。

本例與證據包一併提供，未自動部署為服務或 wheel 入口。完整回放見 `studies/work.py`、`studies/work_split.py`。此範例依 GPL-3.0-only 提供。

## 練習個人觀測

在上層目錄執行 `python examples/try_observer.py`。以臨時資料夾讓新程序從 150 秒合成訊號提出兩個問題，收到教學後重開，核對記憶摘要及七個追問。若要輸出網頁練習檔而不啟動程序，可用 `python examples/try_observer.py --export practice.jsonl`。詳見[個人觀測](../research/OBSERVER.md)。

## 接續同一項模擬實驗

原始 CLI 的 `spent_pairs` 由呼叫端管理。若要在受信任的單機 Linux 檔案系統避免當機時重用序號，可用下列選配範例。先啟動已安裝 0.3.1 的虛擬環境，從含有 `examples/` 的目錄執行。帳本請放在私人且不會自動還原的持久性目錄，一項實驗只能使用同一個帳本。

```bash
python -m examples.reserved_revisit "$HOME/tfcd-risk" --initialize
python -m examples.reserved_revisit "$HOME/tfcd-risk" --frames 32 --isolate < examples/observations.jsonl
python -m examples.reserved_revisit "$HOME/tfcd-risk" --frames 32 --isolate --floor 32 < examples/observations.jsonl
python -m unittest -v examples.test_reservations
```

每批上限為 `--frames` 筆，預設 1,536 筆。每步最多授權一個新鍵對。先用獨占目錄鎖、檔案同步、原子更名及目錄同步保留同量序號，然後才讀樣本並輸出模擬鍵。串流結束、樣本錯誤或當機都不退回未使用配額。`reserved_through` 是下一批的起始下界，和本批實際的 `spent_pairs` 分開。輸入上游需按批次分流，超過上限的內容不處理。再次啟動清除舊證據與模型，頭 95 步不核准微探測計算，避免跨兩批的 96 步窗超額。這個策略可能增加重啟後的等待。這些檔案操作與主機鎖都在選配 Python 模擬器內，未加入原生 S1。

僅在全新的獨立試驗使用起始值零。接續外部試驗要用 `--initialize --floor N`，N 須為已預留的累計上限。每次執行時亦可透過 `--floor N` 帶入可信外部下界，拒絕較舊的本機狀態。預留總量最多 2³² 對。帳本失效、同步失敗、上限耗盡、權限異常、同時使用或發現未完成的 `pending` 一律停止。停用直到從獨立記錄查明歷史上限，無法證明時不要重啟。

本地檔案不能防範擁有者刪除帳本、整機快照還原、惡意修改、跨主機複本或不保證鎖與同步語意的檔案系統。需用獨立可信單調計數器或其他防回滾手段才可涵蓋該風險。每個新鍵對仍由作業系統按需取新位元。
