# 研究版操作與重現

[結果對照](RESULTS.md) · [參考資料和下載入口](SOURCES.md) · [檔案雜湊](EVIDENCE.sha256) · [主機設定](../docs/deployment.md)

下列指令以 Linux x86_64、Bash、目前目錄 `tfcd-runtime/` 為準。工作目錄、交易目錄與暫存空間使用 Linux 本機檔案系統。複製到 WSL 時避免把測試資料、`target/`、`.venv/` 或上一次的產物混進來源目錄。每次建立新的輸出目錄。完整重做不會下載檔案、修改核心排程、安裝服務或啟動實體操作。

## 1　建置與離線驗證

使用 Python 3.12、GCC、Bash、glibc 靜態開發檔、binutils、Rust 1.95.0（含 clippy、rustfmt）、Cargo。驗收腳本還需要可由 elan 選用的 Lean 4.30.0，WSL 也可讀取已安裝的 `lean.exe`。下列為第一次準備環境及工具鏈快取時的指令，套件來源與 Cargo 下載需要連線。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]' 'numpy==2.5.5'
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo fetch --locked --manifest-path tools/rta/Cargo.toml
elan toolchain install leanprover/lean4:v4.30.0
bash tools/verify.sh
```

`tools/verify.sh` 在工具齊備後離線執行。它重建原生程式，跑 Ruff、mypy、Rust fmt / Clippy / 測試、Python 測試及範例、固定版回應上界求解器測試、Lean、資料雜湊與實驗分母核對。從凍結的測資重新計算 50 個恢復點的候選狀態和首百步，並逐筆重新計算 300,000 筆更新及 100 個交易雜湊。假設客體啟動紀錄本身可信，離線重播不會再次開機。沒有附加目錄時，沒有原始計時軌跡可重播。

```bash
# 保留實驗證據下的 runs/ 及同層的 energy/、inquiry/、dormant/、lineage/、wrist-clock/、protected/、pulse/，核對原始軌跡與記憶。
bash tools/verify.sh --archive "$RUNS"
# 以 runs/ 上一層的 repeat、repeat-3、repeat-final 三個資料夾核對封存結果。
python tools/repeats.py "$(dirname "$(realpath "$RUNS")")"
# 新測量則按需要分別加入。--hardware 要求已合格的四窗原始檔。
python tools/recheck.py --software "$SOFTWARE" --soak "$SOAK" --hardware "$ABBA"
```

`--archive` 對應 9 個軟體窗、5 個長跑診斷和 2 個被拒的主機預檢。舊版 v1 只能驗證軌跡一致與當時的分類紀錄。v2 另重算 G3a、年齡與微步狀態。最早一次長跑缺少進入前／進入後的拆分，只核對當時的計數項目。軟體、診斷或數值核對無法換發硬體證書。雜湊保護已知版本的一致性，沒有第三方簽署或抗整套替換保證。

`tools/repeats.py` 使用各次的 SHA256SUMS，重算跨輪比較表及連動統計，檢查個人感測、投票與串流的決策是否與首輪一致。它比對指定封存紀錄，不能替新測量判定合格。三個重跑目錄及原始時序軌跡另存本機，未隨原始碼包分發。

### 重現決策、回饋與情境對照

在同一個 Linux 建置環境執行 `bash tools/run_applicability.sh`。預設讀取 `~/tfcd-work/har.zip` 與 `~/tfcd-work/motion.zip`，也能依序傳入兩個 ZIP 路徑。沿用[既有資料來源](SOURCES.md)，不會自動下載。腳本在新暫存目錄執行兩輪，逐位元比較並獨立重算，需預留約 210 MiB 給兩份逐步紀錄。輸出的 `eligible: False` 表示多情境候選未通過[採用門檻](APPLICABILITY_PROTOCOL.md)。腳本結束碼另反映有無成功重現[封存結果](APPLICABILITY_RESULTS.md)。

### 重現知識失效與本地回退

在同一個 Linux 建置環境執行 `bash tools/run_validity.sh`。預設使用上述兩份 ZIP，也可依序傳入 HAR 與 MotionSense 路徑。腳本在新的暫存目錄產生 `validity` 和 `qualification` 兩組，每組各有 `first`、`second` 兩輪逐步紀錄與統計，預留約 50 MiB，建置空間另計。它會核對[第一組](VALIDITY_PROTOCOL.md)與[第二組](QUALIFICATION_PROTOCOL.md)規則和來源雜湊，從原始感測檔重建選項，獨立重算狀態與統計，逐位元比較兩輪及封存結果。

兩組都應顯示 `Meets screening criteria: False`。末行 `Both ledgers and reports match` 代表已重現[通過與未通過的項目](VALIDITY_RESULTS.md)。任何資料、雜湊或分數不一致會中止並回傳非零結束碼。

### 重現失效、查核和換人對照

以下是[判定與限制](RELIABILITY_RESULTS.md)的獨立入口。沿用上方 Linux 環境，先備妥所選試驗用的原始檔。預設路徑為 `~/tfcd-work/har.zip`、`~/tfcd-work/motion.zip`、`~/tfcd-work/wisdm-uci.zip`。腳本不下載資料。每次在 `TMPDIR` 下建立新目錄，未設定時使用 `/tmp`，第一行會列出路徑。兩輪輸出和建置目錄會保留。空間有限時按列挑一項跑，先檢查暫存位置的可用空間。所有選項全部展開會產生數 GiB 資料。

| 要核對的內容 | 在 tfcd-runtime 執行 |
|---|---|
| 雙門檻、查核、回訪與去重分組共十四組 | `bash tools/run_reliability.sh` |
| 只跑前 64 步密集查核 | `TFCD_STUDY=startup bash tools/run_reliability.sh` |
| 只跑票的共同來源 | `TFCD_STUDY=origins bash tools/run_reliability.sh` |
| 手機原次序與亂序 | `bash tools/run_handset.sh` |
| 手機暖身 | `TFCD_STUDY=calibration bash tools/run_handset.sh` |
| 舊知支持與選擇的衝突 | `bash tools/run_witness_route.sh` |
| 單軸與斜向變化 | `TFCD_STUDY=locality bash tools/run_witness_route.sh` |
| 新投影、雙尾、歷史勝負回放 | `TFCD_STUDY=projection bash tools/run_witness_route.sh` |
| Lean 的十項命題及有限枚舉 | `python tools/check_authority.py` |
| 去重分組、動作影響查核、定額、替換來源、個人交接 | `bash tools/run_handover.sh` |
| 替換來源與已到筆數分段 | `TFCD_TRANSFER=substitution bash tools/run_handover.sh` |
| 逐人清空記憶，原檔與打散配對 | `TFCD_TRANSFER=personal bash tools/run_handover.sh` |
| 單題、兩題與時限的兩輪重建 | `bash tools/run_probe_controls.sh` |
| 原生兩路上限、票差及跨人共享 | `bash tools/run_native_choice.sh` |
| 單次錯報、最後情境與第二票 | `bash tools/run_single_fault.sh` |
| 切換與誤報、判斷方向、近期確認與八批重抽 | `bash tools/run_switch_controls.sh` |
| 近期借用的受益人和個別損失 | `bash tools/run_recipient.sh` |
| 回報與採納動作的歸屬 | `bash tools/run_attribution.sh` |
| 失敗後複核與兩次抽查間隔 | `bash tools/run_review_window.sh` 及 `bash tools/run_review_window.sh --paired` |
| 等待時間和預算，含上述兩次查核對照 | `bash tools/run_silence.sh` |
| 有效期前後相差一奈秒 | `bash tools/run_expiry.sh capacity/first/events.jsonl` |
| 隔離移除成功或失敗觸發 | `bash tools/run_surprise.sh capacity/first/events.jsonl` |
| 等價回報的記分與門檻 | `bash tools/run_vote_origin.sh first/surprise.jsonl.gz` |
| 輪替相位、原始票和結算風險 | `bash tools/run_rotation.sh` |
| 借用表窮舉和必要條件 | `bash tools/run_borrow_table.sh prior/opportunities.bin.gz` |
| 正解查核的次數和風險 | `bash tools/run_query_cost.sh prior/opportunities.bin.gz middle/opportunities.bin.gz` |
| 無提示回訪 | `bash tools/run_uncued.sh` |
| 保留舊存檔對照重新啟動 | `bash tools/run_restart_value.sh prior/branches.bin.gz` |
| 四個切點獨立挪動 | `bash tools/run_independent_cuts.sh first/native/branches.bin.gz first/dual64/branches.bin.gz` |
| 付費查核可能出錯 | `bash tools/run_query_tolerance.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz` |
| 只確認改選或每題複核 | `bash tools/run_query_confirmation.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz last/opportunities.bin.gz` |
| 逐類複核和最低超支 | `bash tools/run_selective_check.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz last/opportunities.bin.gz confirm/opportunities.bin.gz` |
| 同一時點讀出全部情境 | `bash tools/run_context_set.sh` |
| 無提示的回訪反轉 | `bash tools/run_context_shift.sh` |
| 核實過去的淨勝 | `bash tools/run_settled_credit.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz last/opportunities.bin.gz confirm/opportunities.bin.gz mixed/opportunities.bin.gz` |
| 反轉警示分四批重跑 | `bash tools/run_rank_repeat.sh` |
| 以已核實的餘額節省回票 | `bash tools/run_borrow_credit.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz last/opportunities.bin.gz confirm/opportunities.bin.gz mixed/opportunities.bin.gz settled/opportunities.bin.gz` |
| WISDM 完整重複只計一次 | `bash tools/run_window_identity.sh` |
| 免查方案換裝置 | `bash tools/run_wear_transfer.sh` |
| 任意身分的逐人查核下限 | `bash tools/run_identity_cost.sh prior/opportunities.bin.gz middle/opportunities.bin.gz recent/opportunities.bin.gz last/opportunities.bin.gz confirm/opportunities.bin.gz mixed/opportunities.bin.gz settled/opportunities.bin.gz saving/opportunities.bin.gz wear` |
| 入選條件與免查成本 | `bash tools/run_qualified_check.sh` |
| 固定參照與錯報位置 | `bash tools/run_frozen_alarm.sh` |
| 前後相似輸入與反轉 | `bash tools/run_tree_alarm.sh` |
| 個人與同步錯票 | `bash tools/run_path_failure.sh qualified` |
| 先後配對與單錯可分性 | `bash tools/run_pair_support.sh` |
| 本地記憶長度與距離 | `bash tools/run_local_geometry.sh capacity/first` |
| 長記憶與共享能否互證 | `bash tools/run_local_witness.sh` |
| 共享失準後的復甦 | `bash tools/run_shared_return.sh` |
| 首次達標與持續恢復 | `bash tools/run_recovery_hold.sh cuts/first` |
| 動作前後的回報時序 | `bash tools/run_after_action.sh qualified` |
| 舊題逐一結算 | `bash tools/run_deferred_check.sh qualified` |
| 分開移除情境切換的原因 | `bash tools/run_switch_cause.sh capacity/first/events.jsonl` |
| 先前回報能省幾張票 | `bash tools/run_paired_receipt.sh qualified` |
| 少付票後的個人反例 | `bash tools/run_paired_replay.sh` |
| 同一人才能沿用餘額 | `bash tools/run_owner_balance.sh qualified` |
| 從零開始的事後回報 | `bash tools/run_realized_reserve.sh qualified` |
| 從本地觀察推回共享 | `bash tools/run_reserve_model.sh` |
| 每人最多落後一題 | `bash tools/run_personal_limit.sh qualified paired` |
| 權重能保證動作嗎 | `bash tools/run_weight_action.sh qualified realized` |
| 勝方多久換一次 | `bash tools/run_order_effect.sh qualified realized` |
| 否決後是否還能免查 | `bash tools/run_veto_memory.sh qualified paired limit` |
| 勝方要持續多久 | `bash tools/run_winner_runs.sh qualified realized` |
| 把平均值當成每次收益的代價 | `bash tools/run_default_value.sh qualified realized` |
| 移除兩側共有票值 | `bash tools/run_vote_offset.sh capacity/first/events.jsonl` |
| 分組後能否辨認知識失效 | `bash tools/run_split_alarm.sh tree/first` |
| 選回舊情境能否補足差距 | `bash tools/run_frozen_context.sh offset/first/offsets.gz` |
| 前二十題能否保障下一段 | `bash tools/run_finite_risk.sh frozen/first` |
| 姿勢比例能否排除改選風險 | `bash tools/run_file_order.sh frozen/first` |
| 查核分歧能否再等四步 | `bash tools/run_dispute_delay.sh single/first/paths.bin.gz` |
| 事後能查清哪一方較準 | `bash tools/run_label_count.sh frozen/first` |
| 每條各錯一票的代價 | `bash tools/run_last_vote.sh qualified paired limit veto` |
| 第一次入選能否分開 | `bash tools/run_entry_signal.sh qualified paired limit veto` |
| 只學同一次動作 | `bash tools/run_issued_outcome.sh dispute/first/delayed.gz` |
| 事後成敗能證明什麼 | `bash tools/run_outcome_range.sh` |
| 當前不輸和以後不輸 | `bash tools/run_shadow_receipt.sh` |
| 改變範圍和退回本地 | `bash tools/run_change_scope.sh` |
| 八步內需要幾次同時查核 | `bash tools/run_probe_timing.sh` |
| 兩張錯票落在同一題 | `bash tools/run_ballot_budget.sh issued/first/issued.gz` |
| 多少外部答案足以否決超標 | `bash tools/run_truth_cost.sh` |
| 先確認改變或等到分清區域 | `bash tools/run_lagged_probe.sh` |
| 可否及時推翻至少一人夠準 | `bash tools/run_candidate_limit.sh frozen/first` |
| 排除查驗直接加分後的改選 | `bash tools/run_seed_receipt.sh frozen/first` |
| 不預查時每人最多少對一題 | `bash tools/run_first_risk.sh frozen/first` |
| 錯一張會破壞多少個人下限 | `bash tools/run_false_return.sh frozen/first` |
| 何時非重問不可 | `bash tools/run_pivotal_return.sh frozen/first` |
| 固定暖身與計分題能否消除差距 | `bash tools/run_matched_order.sh frozen/first` |
| 把同一步重問壓到兩張 | `bash tools/run_capped_receipt.sh frozen/first` |
| 早四步結算能追回幾題 | `bash tools/run_settlement_order.sh frozen/first` |
| 還原下一步結算要查幾張 | `bash tools/run_early_settlement.sh frozen/first` |
| 快速結算容許幾張說反 | `bash tools/run_fast_receipt.sh frozen/first` |
| 學習中改選情境 | `bash tools/run_live_context.sh offsets.gz "$HOME/tfcd-work/har.zip"` |
| 前後分人驗證 | `bash tools/run_person_match.sh live/first` |
| 延後一筆複核 | `bash tools/run_owed_check.sh frozen/first` |
| 早期記憶 | `bash tools/run_anchor_return.sh live/first` |
| 跨組警報 | `bash tools/run_cohort_alarm.sh` |
| 辨識時窗 | `bash tools/run_scope_window.sh` |
| 分路借用 | `bash tools/run_route_balance.sh` |
| 截短個人證據 | `bash tools/run_recent_scope.sh` |
| 參照來源 | `bash tools/run_reference_size.sh` |
| 實際發出試驗 | `bash tools/run_issued_history.sh` |
| 兩張錯票 | `bash tools/run_double_receipt.sh "issued/first/issued.gz"` |
| 三票判號 | `bash tools/run_local_sign.sh` |
| 即時提議 | `bash tools/run_live_proposal.sh` |
| 提議歷史 | `bash tools/run_proposal_effect.sh` |
| 等量借用 | `bash tools/run_equal_origin.sh` |
| 首次時機 | `bash tools/run_start_timing.sh` |
| 舊方向 | `bash tools/run_old_direction.sh` |
| 刺激門檻 | `bash tools/run_impulse_limit.sh` |
| 雙底線 | `bash tools/run_dual_floor.sh` |
| 交接順序 | `bash tools/run_cascade_order.sh` |
| 移動反轉時刻 | `bash tools/run_shifted_delay.sh dispute/first/delayed.gz` |
| 扣除最新刺激 | `bash tools/run_quiet_history.sh` |
| 均衡來源 | `bash tools/run_balanced_origin.sh` |
| 情境數與容量 | `bash tools/run_bank_count.sh` |
| 容量與延遲 | `bash tools/run_bank_delay.sh` |
| 角色輪換 | `bash tools/run_rotating_source.sh` |
| 十組門檻 | `bash tools/run_margin_grid.sh` |
| 交接分解 | `bash tools/run_advice_timing.sh` |
| 門檻反例 | `bash tools/run_margin_witness.sh` |
| 本人標記排列 | `bash tools/run_label_orbit.sh "$HOME/tfcd-work/har.zip"` |
| 衝突三用途 | `bash tools/run_conflict_roles.sh "$HOME/tfcd-work/har.zip"` |
| 單獨切換範圍 | `bash tools/run_switch_range.sh "$HOME/tfcd-work/har.zip"` |
| 中點確認 | `bash tools/run_switch_confirm.sh "$HOME/tfcd-work/har.zip"` |
| 缺答後的記憶 | `bash tools/run_switch_outage.sh "$HOME/tfcd-work/har.zip"` |
| 寫入理由 | `bash tools/run_write_reasons.sh "$HOME/tfcd-work/har.zip"` |
| 負票全表 | `bash tools/run_negative_table.sh "$HOME/tfcd-work/har.zip"` |
| 連續分段 | `bash tools/run_negative_split.sh "$HOME/tfcd-work/har.zip"` |
| 事後預警 | `bash tools/run_shared_alert.sh` |
| 八項確認 | `bash tools/run_policy_check.sh "$HOME/tfcd-work/har.zip"` |
| 逐批排除 | `bash tools/run_cut_elimination.sh "$HOME/tfcd-work/har.zip"` |
| 中點確認 | `bash tools/run_cut_followup.sh "$HOME/tfcd-work/har.zip"` |
| 警示錯配 | `bash tools/run_alert_clock.sh` |
| 全段確認 | `bash tools/run_cut_held.sh "$HOME/tfcd-work/har.zip"` |
| 新增壓力 | `bash tools/run_cut_stress.sh "$HOME/tfcd-work/har.zip"` |
| 逐筆交換 | `bash tools/run_entry_swap.sh "$HOME/tfcd-work/har.zip"` |
| 分歧選擇 | `bash tools/run_disagreement_route.sh "$HOME/tfcd-work/har.zip"` |
| 意圖時機 | `bash tools/run_intent_timing.sh "$HOME/tfcd-work/har.zip"` |
| 零分把關 | `bash tools/run_zero_point.sh "$HOME/tfcd-work/har.zip"` |
| 出手配額 | `bash tools/run_intent_quota.sh "$HOME/tfcd-work/har.zip"` |
| 跨人分歧 | `bash tools/run_triad_route.sh "$HOME/tfcd-work/har.zip"` |
| 分歧補驗 | `bash tools/run_resolve_split.sh` |
| 警示回放 | `bash tools/run_closed_alert.sh` |
| 支持組合 | `bash tools/run_support_table.sh "$HOME/tfcd-work/har.zip"` |
| 單題撤回 | `bash tools/run_mode_site.sh` |
| 同答票值 | `bash tools/run_vote_state.sh` |
| 成功後的情境搜尋 | `bash tools/run_search_reward.sh` |
| 分叉前預測 | `bash tools/run_fork_forecast.sh` |
| 封頂補驗 | `bash tools/run_ticket_cap.sh` |
| 預留例行查核 | `bash tools/run_reserved_rounds.sh` |
| 查一題再換 | `bash tools/run_probe_wait.sh` |
| 從修正學習 | `bash tools/run_learned_correction.sh "$HOME/tfcd-work/har.zip"` |
| 跨段的個人帳 | `bash tools/run_person_chain.sh "$HOME/tfcd-work/har.zip"` |
| 配對風險 | `bash tools/run_paired_shift.sh` |
| 回報總說對 | `bash tools/run_reported_pass.sh` |
| 清空、舊例與回退 | `bash tools/run_core_ablation.sh "$HOME/tfcd-work/har.zip"` |
| 原題時鐘與追問成本 | `bash tools/run_clock_transfer.sh` |
| 讀取範圍與三票上界 | `python tools/check_read_support.py` |
| 本地讀取、訊號隔離與尾段上界 | `bash tools/run_local_selection.sh` |
| [背景壓縮干擾](STRESS_RESULTS.md)的封存判定 | `python tools/check_interference.py` |
| 只驗算固定排程的必要額度、時限與反例 | `python tools/check_probe_bound.py` |
| 驗算封存的記憶體取樣與分段 | `bash tools/run_footprint.sh` |
| 另開八個完整診斷窗，沿用記憶體暫存 | `TMPDIR=/dev/shm bash tools/run_footprint.sh --measure` |
| 連續與每邏輯小時復原，兩輪各 86,400,000 步 | `bash tools/run_endurance.sh` |

`run_reliability.sh` 可設 `TFCD_STUDY` 選一個名稱，依次有 `context-lock`、`capacity`、`reference`、`physical-reference`、`quorum`、`late-audit`、`confirmed`、`paired`、`scope`、`spacing`、`return`、`startup`、`origins`、`disjoint`。三元比較和 quorum 一起核對。完整套組可依序傳入 HAR、MotionSense 兩份 ZIP。手機腳本只接 WISDM，跨資料腳本按上方三份 ZIP 的順序接收路徑。

`run_handover.sh` 可以只用 HAR。已有 disjoint 紀錄時，把該次輸出下的 `disjoint/first/events.jsonl` 路徑當成第一個參數，第二個參數可傳 HAR ZIP。腳本會先核對來源雜湊。未傳入紀錄時自行重建兩輪 disjoint，再驗證下游。可用 `TFCD_TRANSFER` 單選 `handover`、`quota`、`substitution` 或 `personal`。配對、長序列和換人的多程序試驗可透過 `TFCD_WORKERS=2` 限制同時工作的程序。 替換來源的兩輪也各自重算[已到筆數](AVAILABILITY_RESULTS.md)，和同一份封存總表比對。[個人交接](PERSONAL_RESULTS.md)逐人重置，單程序運行。

[重問與回退](PROBE_RESULTS.md)預設從 HAR 重建上游，再逐一以另一套程式核對單題、兩題、時限，兩輪核對原始紀錄與封存摘要。已有同一輪的兩份上游紀錄，可以依序把 `disjoint/first/events.jsonl`、`personal-first/events.jsonl` 的路徑傳給 `bash tools/run_probe_controls.sh`，第三個參數可指定 HAR ZIP。需使用上方的 Lean 環境。

[原生兩路選擇](NATIVE_CHOICE_RESULTS.md)、[票差](VOTE_STRENGTH_RESULTS.md)和[跨人共享](CHOICE_TRANSFER_RESULTS.md)合用 `run_native_choice.sh`。預設先重跑兩輪 capacity，再各自重建兩輪選擇研究。已有先前的 `capacity/first/events.jsonl` 時，可傳其路徑作第一個參數，另可傳 HAR ZIP 作第二個參數。兩種入口都驗算同一份封存摘要與逐條雜湊。

[逐一錯報](SINGLE_FAULT_RESULTS.md)、[最後情境](FINAL_CUE_RESULTS.md)及[第二票](SECOND_VOTE_RESULTS.md)只用套件內既有的創始者資料。`bash tools/run_single_fault.sh` 以兩個工作行程獨立建置兩輪，重跑原生決策、比較查核與讀出、另算風險界，再逐位元比較。每輪的 `paths.bin.gz` 依即時原生、延遲原生、延遲雙門檻，逐排、逐人先寫無錯再依查核時刻寫各單錯分支。每條解壓後為 255 位元組。依次為 680 位元的動作、查核旗標和保留答案，每位元組由低位到高位讀取。保有上次輸出的 `first/paths.bin.gz`，可把該檔完整路徑接在 `bash tools/run_single_fault.sh --verify` 後，只核對壓縮紀錄與封存摘要。驗算仍需本機原生工具鏈。

[分岔配對](SWITCH_PAIR_RESULTS.md)、[切換方向](SWITCH_DIRECTION_RESULTS.md)、[近期確認](RECENT_CONFIRMATION_RESULTS.md)及[八批重抽](CONFIRMATION_REPEAT_RESULTS.md)只用已核對的 HAR ZIP。`bash tools/run_switch_controls.sh` 可另接 HAR ZIP 路徑，逐項重建兩輪，在新資料夾各別編譯，核對摘要與逐條雜湊。前三項逐輪獨立驗算。最後一項兩輪相同比對，另逐步驗算一次。只驗算封存紀錄時用 `bash tools/run_switch_controls.sh --verify`，亦可在其後接入 HAR ZIP 路徑。這兩個入口都不需要另存大型感測紀錄。

[個別損失](RECIPIENT_RESULTS.md)及[回報歸屬](ATTRIBUTION_RESULTS.md)沿用 HAR 原檔。執行 `bash tools/run_recipient.sh` 和 `bash tools/run_attribution.sh`，可在尾端加 HAR ZIP 路徑。兩者都各自重建兩輪，再用獨立程式從原始輸入驗算。若只要從原始資料重建、核算封存表格，可在路徑之前加 `--verify`。前者額外保留判斷時可用的紀錄，若要對照舊位元，將 HAR ZIP、`research/evidence/recipient.json`、第一輪 `opportunities.bin.gz` 依序傳給 `python tools/check_recipient.py`。回報歸屬另以 `python tools/check_attribution_bound.py` 執行 Lean 驗證。這項也包含在標準驗收。

[最近三份複核](REVIEW_WINDOW_RESULTS.md)、[前兩次查核時刻](GAP_PAIR_RESULTS.md)與[下一次回報](SILENCE_RESULTS.md)只用既有的創始者資料。一次重建全部可執行 `bash tools/run_silence.sh`，不必再分開重跑前兩項。腳本會建立專用的暫存目錄，分別保留兩輪 `branches.bin.gz`，格式與上面的單錯紀錄相同。第一項在 `tfcd-window.` 開頭的子目錄，第二項在 `tfcd-gaps.` 開頭的子目錄，第三項在輸出根目錄。各有 `first` 與 `second` 兩份。依此順序把三個壓縮檔的路徑接在 `bash tools/run_silence.sh --verify` 後面即可重新驗算。只要前一項用 `bash tools/run_review_window.sh`，只要第二項加上 `--paired`，兩者末尾都可另加 `--verify` 和對應的壓縮檔路徑。這些比較不會連上裝置。

[有效期](EXPIRY_RESULTS.md)和[回報觸發](SURPRISE_RESULTS.md)都需要容量試驗的第一份紀錄。可用 `TFCD_STUDY=capacity bash tools/run_reliability.sh` 重建。以上表的相對位置為例，執行時請從實際輸出根目錄取 `capacity/first/events.jsonl` 的路徑，分別傳給 `bash tools/run_expiry.sh` 和 `bash tools/run_surprise.sh`。[等價記分](VOTE_ORIGIN_RESULTS.md)的 `bash tools/run_vote_origin.sh` 需要後一項輸出根目錄下的 `first/surprise.jsonl.gz`。三者都可以在末尾加上 HAR ZIP 的位置。若只驗算封存的路徑，先在腳本名稱後加入 `--verify` 和該項的壓縮紀錄路徑，再接原本的輸入參數。三項壓縮紀錄依序為 `expiry.jsonl.gz`、`surprise.jsonl.gz`、`vote-origin.jsonl.gz`，各在第一輪和第二輪的子目錄內。前兩項都不需另存檢查點。另用 `python tools/check_vote_origin_bound.py` 獨立檢查數學關係，這項也納入標準回歸。

[輪替相位](ROTATION_RESULTS.md)、[逐票風險](BALLOT_RISK_RESULTS.md)與[結算風險](VERDICT_RISK_RESULTS.md)共用原生重播。`bash tools/run_rotation.sh` 從空白重跑兩次。兩版每輪總計近三百萬條路徑，請預留時間。若已保留位元，從產物目錄取得第一輪兩個壓縮檔的實際位置，依序傳給 `bash tools/run_rotation.sh --verify first/native/branches.bin.gz first/dual64/branches.bin.gz`，僅重建統計與抽查控制器。`python tools/check_verdict_bound.py` 另核對單步命題，也納入標準回歸。

[借用表](BORROW_TABLE_RESULTS.md)需要[分歧試驗](RECIPIENT_RESULTS.md)產出的舊版 `opportunities.bin.gz` 和同一份 HAR。將表內的 `prior/opportunities.bin.gz` 換成該檔路徑。預設另跑新排列兩輪，再用另一套程式獨立重播核對。已有兩份紀錄時，`bash tools/run_borrow_table.sh --verify new/opportunities.bin.gz prior/opportunities.bin.gz` 依新、舊順序傳入。HAR 壓縮檔可放在指令最後。`python tools/check_borrow_bound.py` 只驗上界，資料來源由前述完整腳本檢查。

[查核成本](QUERY_COST_RESULTS.md)依序接收分歧試驗和借用表各自的 `opportunities.bin.gz`。[無提示回訪](UNCUED_RESULTS.md)產生的 `branches.bin.gz` 是[重啟對照](RESTART_VALUE_RESULTS.md)的輸入。表中的 `prior/` 和 `middle/` 請換成實際目錄。三項都可把 HAR 壓縮檔放在最後。要單獨驗算舊檔，在原參數之前加 `--verify` 和該項的紀錄路徑，三項的檔名依序為 `opportunities.bin.gz`、`branches.bin.gz`、`restart.bin.gz`。

[獨立切點](INDEPENDENT_CUTS_RESULTS.md)依序需要輪替相位的原生和隔離版紀錄。已有完整結果時，可在這兩條路徑前加 `--verify cuts/native.bin.gz cuts/dual64.bin.gz`，省略兩輪全量產生。[付費查核耐錯](QUERY_TOLERANCE_RESULTS.md)再傳入查核成本的紀錄 `recent/`。[改選前複核](QUERY_CONFIRMATION_RESULTS.md)多傳入耐錯試驗的 `last/`。兩項均可在第一個路徑前加 `--verify new/opportunities.bin.gz`，最後可另傳 HAR。這裡的目錄名皆指各輪實際產物，不能調換順序。`python tools/check_query_veto.py` 在標準回歸中核對單錯反例和 Lean 證明。

[逐類複核](SELECTIVE_CHECK_RESULTS.md)與[超支診斷](VOTE_SHORTFALL_RESULTS.md)共用一份分歧紀錄。依上段順序再傳入改選前複核的 `confirm/opportunities.bin.gz`。已有結果時可在五份路徑前加 `--verify new/opportunities.bin.gz`。[同一步讀情境](CONTEXT_SET_RESULTS.md)以 `--verify contexts.bin.gz` 驗算。兩組均可另在最後傳 HAR 壓縮檔。

[回訪反轉](CONTEXT_SHIFT_RESULTS.md)用 `--verify revisit.bin.gz` 從原始前史驗算。[核實後改選](SETTLED_CREDIT_RESULTS.md)在五份路徑後面再接逐類複核產生的 `mixed/opportunities.bin.gz`，有第七份紀錄時在六份路徑前加 `--verify settled/opportunities.bin.gz`。這一項也會核對 `formal/SettledCredit.lean`。兩項均能在命令最後指定 HAR 壓縮檔。

[另四批反轉](RANK_REPEAT_RESULTS.md)有本試驗自己的 `revisit.bin.gz` 時，可用 `--verify revisit.bin.gz` 驗算。[動用餘額](BORROW_CREDIT_RESULTS.md)在六份路徑後接核實後改選的 `settled/opportunities.bin.gz`，有第八份紀錄時在七個參數之前加 `--verify saving/opportunities.bin.gz`，同時檢查 `formal/BorrowCredit.lean`。兩項均可在最後加上 HAR 壓縮檔。

[視窗重複](WINDOW_IDENTITY_RESULTS.md)與[免查換裝置](WEAR_TRANSFER_RESULTS.md)分別使用 WISDM 同一個封存。兩個指令皆可在最後接 `wisdm-uci.zip`。已有完整的實驗目錄時，在壓縮檔前分別加 `--verify identity` 或 `--verify wear`，用各自五份及兩份壓縮紀錄驗算。

[任意身分的查核下限](IDENTITY_COST_RESULTS.md)使用八份既有分歧、換裝置的 `wear` 目錄和 HAR。已有第 297 至 344 號紀錄時，在八份分歧前加 `--verify floor`。最後可接 `har.zip`。腳本一併檢查 `formal/IdentityCost.lean`，再以獨立整數動態規劃重算費用。

[入選條件](QUALIFIED_CHECK_RESULTS.md)用 HAR 與 WISDM。已有六份壓縮紀錄和摘要時用 `bash tools/run_qualified_check.sh --verify qualified`。兩種方式都能在最後接 `har.zip wisdm-uci.zip`。

[固定參照](FROZEN_ALARM_RESULTS.md)可在指令後加 `--verify frozen`，再接原始 HAR 與 WISDM 壓縮檔。重建 C 路徑、列舉每一份單錯、核對 `formal/FrozenAlarm.lean`。初算的簡化已撤回。

[前後輸入關係](TREE_ALARM_RESULTS.md)也使用 HAR 和 WISDM。可加 `--verify tree` 並在最後接兩個原始封存。核對 `formal/TreeAlarm.lean`、兩個建樹算法、每次首次警示與逐人原檔順序。

[個人與同步錯票](PATH_FAILURE_RESULTS.md)所用的 `qualified` 是上方入選試驗的第一份紀錄目錄。兩次重算、分叉核對並檢查 `formal/PathFailure.lean`。

[前後配對](PAIR_SUPPORT_RESULTS.md)只需 WISDM 壓縮檔。可在指令後指定路徑。兩次重跑、逐條核對全部單錯與可分性，另檢查 `formal/PairSupport.lean`。

[本地長度與比對方式](LOCAL_GEOMETRY_RESULTS.md)用容量試驗的第一份目錄及 HAR。兩輪重做，再獨立重建每個儲存槽與改動順序。

[長記憶與共享](LOCAL_WITNESS_RESULTS.md)可接 HAR 與 WISDM 原始壓縮檔，重新計算並用 `tools/local_witness.c` 核對原生回放。

[共享模型復甦](SHARED_RETURN_RESULTS.md)可接相同兩個封存檔。另核對八種世界在可見資訊相同時的警示與決策。

[逐窗檢查復甦](RECOVERY_HOLD_RESULTS.md)讀切點逐一移動試驗的第一份目錄。串流讀兩個壓縮檔，另驗 `formal/RecoveryHold.lean` 與兩種互補序列計數。

[動作前後](AFTER_ACTION_RESULTS.md)共用入選實驗的六個壓縮紀錄。重建實際選擇、每種單錯分支與僅看入選歷史的最佳值，另驗 `formal/AfterAction.lean`。

[舊題逐一結算](DEFERRED_CHECK_RESULTS.md)重用入選試驗的六份壓縮紀錄。第一次借用的必要條件及路徑容量下限另由 `formal/DeferredCheck.lean` 檢查。

[移除切換](SWITCH_CAUSE_RESULTS.md)用容量試驗的 `events.jsonl` 及 HAR。可在原參數前加 `--verify first`，讀取先前輸出目錄中的 `first/switches.gz` 和 `first/variants.json`。兩個入口都會獨立編譯 22 個暫存版本和重播全部作答。

[補查先前採納](PAIRED_RECEIPT_RESULTS.md)讀取六組已入選試驗的原始分歧目錄，逐一嘗試補問時機和錯票位置。

[配對查核換排列](PAIRED_REPLAY_RESULTS.md)由 HAR 和 WISDM 重建第 393 至 440 號。若已有原始分歧目錄可加 `--verify first`，仍會獨立重建。

[逐人使用餘額](OWNER_BALANCE_RESULTS.md)沿用同一份六組分歧，依接收者追蹤逐條、逐人餘額與預算下限。

[按實際答對數記帳](REALIZED_RESERVE_RESULTS.md)另從 HAR 和 WISDM 產生全程本地答覆，包含從未分歧的時刻。保留 `first` 作為後面命令的 `realized`。

[同一參數的手算對照](RESERVE_MODEL_RESULTS.md)不另讀外部資料，驗證開始時刻、共同估計區間與反轉後的逐步實得。

[限制個人損失](PERSONAL_LIMIT_RESULTS.md)讀取原六組與第 393 至 440 號分歧，再重建第 441 至 464 號五組，列舉舊票、本題票及補查錯誤。

[機率與動作](WEIGHT_ACTION_RESULTS.md)用六組原始分歧與完整的 H 回報。兩次整數比判定後，以同一終點的權重獨立核對。

[勝方順序對照](ORDER_EFFECT_RESULTS.md)沿用完整 H 與六組分歧，窮舉相同勝負數的不同排列。核對原樣、最少與最多交換及兩種結尾。

[記住同人否決](VETO_MEMORY_RESULTS.md)的 limit 是個人下限產生的 first 目錄。另重播第 465 至 512 號，對比六種免查條件。可在參數前加 `--verify first` 讀取本次的原始紀錄。

[連勝長度](WINNER_RUNS_RESULTS.md)重算六組分歧與完整 H。從可見紀錄重建相容勝方歷史，核對首次改選和下一次判斷前的反例。

[本地實得分](DEFAULT_VALUE_RESULTS.md)用同一份完整回報及分歧，分開比較固定平均、本地實際結果及只看已選動作。

[固定票差](VOTE_OFFSET_RESULTS.md)讀容量試驗第一輪的原始事件及 HAR ZIP。64 種隔離建置各自重播，對照動作、觸發、還原及凍結答案。

[按預測分組的警示](SPLIT_ALARM_RESULTS.md)的 tree/first 是樹警示的原始目錄。用原始 WISDM 各人紀錄再驗檔案順序，獨立重算所有單一錯報。

[換人後的情境上限](FROZEN_CONTEXT_RESULTS.md)取票差試驗輸出的 offsets.gz，逐個讀取既有情境與本地記憶。用 ZIP 另做抽樣及拆分介面回放。

[抽樣下的個人風險](FINITE_RISK_RESULTS.md)使用凍結情境的含 contexts.gz 目錄。獨立檢查 386 組計數界線、各次選擇及單一錯報。

[相同題目的不同排列](FILE_ORDER_RESULTS.md)以相同目錄與 HAR ZIP 核對列號、重複半窗、逐類成績、七種排列與所有一次修正。

[第三票也有延遲](DISPUTE_DELAY_RESULTS.md)用單一錯票試驗的 paths.bin.gz。重建四種處理的發問、按序寫入及凍結結果。可加 `--verify first` 使用本次首輪目錄。

[按分歧回報總數](LABEL_COUNT_RESULTS.md)以凍結目錄與同一份 HAR ZIP 重建分組，逐一比對同段勝負範圍、報告修正和跨段改選。

[最後一票的下限](LAST_VOTE_RESULTS.md)分別以入選、配對重播、個人下限、同人否決的原始檔重建每條容量，對照整數分配與小型決策樹。

[第一次的辨識費](ENTRY_SIGNAL_RESULTS.md)也讀取這四個目錄。逐組計入所有世界的必要首題費用，重建各行每個票數的淨勝上界。

[回報屬於哪個動作](ISSUED_OUTCOME_RESULTS.md)讀取衝突延遲試驗第一輪的 delayed.gz，重建五種成敗假設的原始動作、票、費用與保留結果。

[沒做的動作值幾分](OUTCOME_RANGE_RESULTS.md)與後面兩個感測回放都讀取同一對 HAR 和 WISDM 封存，預設取自 $HOME/tfcd-work。核對當時已到的回報與從未借用的對照。

[還原本地回報](SHADOW_RECEIPT_RESULTS.md)重建兩情境的短例和感測資料的局部記憶，另核對相異錯報是否導致回填失真。

[局部失效的證據](CHANGE_SCOPE_RESULTS.md)重算配對、所有候選起點和新舊錯誤位置，另比較整體與局部回退得失。

[重問時刻的下限](PROBE_TIMING_RESULTS.md)不需感測封存。檢查短例和完整排程，另測一區慢兩步或兩區都沒跟上現場的反例。

[三票的錯誤上限](BALLOT_BUDGET_RESULTS.md)讀取同一次動作的 issued.gz，逐一核對三票中至多兩張翻轉的位址。

[查核者的查核成本](TRUTH_COST_RESULTS.md)不需感測資料，從完整與部分回報各自重建可能的錯票數，再檢查抽樣下限。

[慢兩步的查核題](LAGGED_PROBE_RESULTS.md)不需感測資料，核對同一份回報對應兩個不同情境的例子，再核對每種排法的時限。

[候選誤差的承諾](CANDIDATE_LIMIT_RESULTS.md)讀取凍結的 contexts.gz 與同目錄摘要，檢查候選誤差是否還能符合承諾，以及最早能否准許借用。

[只驗一次的後續收益](SEED_RECEIPT_RESULTS.md)使用同一份凍結資料，將當下直接查到的正確答案與後續免查借用分開記帳。

[首次借用的代價](FIRST_RISK_RESULTS.md)使用凍結資料與 HAR。以抽樣和原檔次序分開核對首次風險、每一步差額與最差人次。

[一次假成功](FALSE_RETURN_RESULTS.md)使用凍結資料與 HAR，將錯誤依次放到每個可能回報點，檢查後續改選與實得差額。

[只追問關鍵回報](PIVOTAL_RETURN_RESULTS.md)使用凍結資料、HAR 和 C 編譯器。驗算無錯與單一錯報所有可到達的詢問。

[同題換序](MATCHED_ORDER_RESULTS.md)使用凍結資料與 HAR，逐人對齊相同題號，另檢查刪除共用半窗後的配對。

[限制追問尖峰](CAPPED_RECEIPT_RESULTS.md)使用凍結資料、HAR 和 C 編譯器。分開記預查與當步追問，逐一檢查錯票位置與尖峰。

[分開選人與結算](SETTLEMENT_ORDER_RESULTS.md)使用凍結資料與 HAR，比較六種提議，各自改變結算時間和首敗後能否再借。

[提早查已借題](EARLY_SETTLEMENT_RESULTS.md)使用凍結資料與 HAR。逐步比對動作，並用動態規劃驗算事後最低成本。

[快速票錯一張](FAST_RECEIPT_RESULTS.md)使用凍結資料與 HAR。枚舉所有可達單錯，從相容的未到真值重算每次付費時刻與決定，另以四個等待位置檢查單步上限。

[學習中改選情境](LIVE_CONTEXT_RESULTS.md)沿用票差試驗產生的 `offsets.gz`。重建當時已知的情境和本地讀出，逐題查核可用資訊、已到的回報、每人餘額和事後上限。

[前後分人驗證](PERSON_MATCH_RESULTS.md)使用前項產生的 `first`，內含 `live.gz` 和 `live.json`。分人查核 33 種前半指派與後半借用，另查全段事後挑選的差距。

[延後一筆複核](OWED_CHECK_RESULTS.md)使用凍結資料與 HAR。逐一翻轉可達付費位置，另從單查時刻表重排每筆款項、比對問題和所有停點的累計張數。

[早期記憶](ANCHOR_RETURN_RESULTS.md)使用原生情境輸出及 HAR，另以累計和及前綴極值檢查警報與實際採用。

[跨組警報](COHORT_ALARM_RESULTS.md)從 HAR 交換供給與接收組，經原生介面重跑不同人數的反轉組。

[辨識時窗](SCOPE_WINDOW_RESULTS.md)重建 480 個 42 步時窗，從 HAR 和動態規劃查核兩假設的最近距離與相同回報串。

[分路借用](ROUTE_BALANCE_RESULTS.md)從 HAR 重算分歧路徑與各人餘額，再以原生介面和分人前綴獨立驗算。

[截短個人證據](RECENT_SCOPE_RESULTS.md)從 HAR 重建舊排列和另三批新排列，以個人前綴和核對候選、警報與餘額。

[參照來源](REFERENCE_SIZE_RESULTS.md)從 HAR 重新擬合八個參照，在同一題上比較停借之前與之後。

[實際發出試驗](ISSUED_HISTORY_RESULTS.md)從封存前後兩種介入重建所有行動、延遲成敗、背景更新及終點狀態。

[兩張錯票](DOUBLE_RECEIPT_RESULTS.md)必須傳入已發動作試驗產生的 issued.gz。列舉第二處可達問點，對照每條單錯，另核對未達標、失守與保留。已有兩張錯票原始紀錄可在路徑前加 `--verify "double/first"`。

[三票判號](LOCAL_SIGN_RESULTS.md)比較原生兩欄與共同除數前的整數格點結果，核對原始困難題及超齡回退。

[即時提議](LIVE_PROPOSAL_RESULTS.md)把各臂自己的當下動作和下步回報交還原生控制器，比對實際人別的前綴得失。

[提議歷史](PROPOSAL_EFFECT_RESULTS.md)從原始檔重建每次警示、原生提議與採用後各人的累積得失。

[等量借用](EQUAL_ORIGIN_RESULTS.md)重新抽取不重疊的兩組，另解線性參照並逐步比較封存前後的七種動作。

[首次時機](START_TIMING_RESULTS.md)對每條按機會次序比較四種首次採用條件，以精確分派數核對對照。

[舊方向](OLD_DIRECTION_RESULTS.md)以動態規劃和位元集合交叉檢查兩種誤差上限及所有時窗。

[刺激門檻](IMPULSE_LIMIT_RESULTS.md)預設重建兩輪，可用 --verify 搭配已有完整原始資料的目錄。另從公開介面重播 800 條。

[雙底線](DUAL_FLOOR_RESULTS.md)倒推 2,592 個有限賽局起點，再比較實際發出的動作與獨立重算。

[交接順序](CASCADE_ORDER_RESULTS.md)重新擬合與逐人重播兩個順序及五種替代來源。固定每條路徑的兩個備案。比較器另以無號 0、1 重跑，避免把標記 0 的負票算成極大的正值。

[移動反轉時刻](SHIFTED_DELAY_RESULTS.md)需兩票分歧試驗的第一輪紀錄。按查核的聯集合併等效時刻，驗算 75,344 條非代表路徑和 400 條公開介面路徑。

[扣除最新刺激](QUIET_HISTORY_RESULTS.md)以同一個觀測器讀出各組的狀態，再用無觀測器的公開介面重播 960 條延遲路徑。

[均衡來源](BALANCED_ORIGIN_RESULTS.md)按人和類別控制配額，從保留列和相鄰列檢查隔離，再核對 7,056 條原生路徑。

[情境數與容量](BANK_COUNT_RESULTS.md)分開驗算寬度、情境數和寫入方式，從封存狀態重算 46,080 條原生路徑。

[容量與延遲](BANK_DELAY_RESULTS.md)逐一檢查 118,937 條正常與分歧路徑，從另一套原生副本另跑 960 條。

[角色輪換](ROTATING_SOURCE_RESULTS.md)核對每十輪的職責計數、5,220 組有向配對、15,120 條實際重播與逐人移除。

[十組門檻](MARGIN_GRID_RESULTS.md)重建 2,080 個抽樣次序、41,600 條即時與 197,757 條延遲路徑。可用 `--verify` 指定原始目錄及即時摘要，仍會獨立重播。

[交接分解](ADVICE_TIMING_RESULTS.md)逐人驗算資格、兩個交接時刻、四格建議與停借修正。交叉格只用於說明已知差額。

[門檻反例](MARGIN_WITNESS_RESULTS.md)按精確雙精度界線檢查 2,383 條即時重播及五組延遲案例，掃過每欄，並核對實際不落後區域的交集。

[本人標記排列](LABEL_ORBIT_RESULTS.md)每輪重建 9,447,840 列，另按少數類位置重排、解增廣方程、精算臨界分數，逐人還原保底、替換層與整數對比。

[衝突三用途](CONFLICT_ROLES_RESULTS.md)重建八格的 43,520 條即時及 157,024 條延遲紀錄，比對七個對比、十二條邊和各自真實詢問分母。

[單獨切換範圍](SWITCH_RANGE_RESULTS.md)重建 37,284 段即時與 20,931 段延遲分支，從各段另一端驗算，檢查每段詢問位置與完整覆蓋。

[中點確認](SWITCH_CONFIRM_RESULTS.md)重建 64 組配對與 9,322 條移位路徑，核對首個失敗和 327,642 個未測家族。

[缺答後的記憶](SWITCH_OUTAGE_RESULTS.md)重算新 17,251 段與移位家族 244 條路徑，獨立還原最後兩區的寫入歷史與八種交叉讀取。

[寫入理由](WRITE_REASONS_RESULTS.md)重跑 15 個寫入對照，獨立驗算 120,000 條即時路徑與 334,318 份延遲紀錄。

[負票全表](NEGATIVE_TABLE_RESULTS.md)重播任意三條件布林表的 512 條延遲與 10,240 條即時路徑，逐一核對未用位址和否決原因。

[連續分段](NEGATIVE_SPLIT_RESULTS.md)在每條路徑核對左端、最右可表示點及兩個極端寫法，重算 32,211 個共同分段。

[事後預警](SHARED_ALERT_RESULTS.md)重建 246 條歷史的實發、接收及採納，凍結每一步狀態，逐格比對移除背景讀出、動作偏差與切換備案。

[八項確認](POLICY_CHECK_RESULTS.md)重算八個固定條件在 64,000 條即時路徑和 158,942 份延遲紀錄的成績。

[逐批排除](CUT_ELIMINATION_RESULTS.md)以 139,880 條原生路徑覆蓋仍有效區間，重播每條最右可表示端點。

[中點確認](CUT_FOLLOWUP_RESULTS.md)獨立重播 52,800 條即時路徑、核對 146,943 份延遲紀錄。變更切點時各爭議路徑須分開檢查詢問歷史。

[警示錯配](ALERT_CLOCK_RESULTS.md)核對 240 種配對，按人保留相位關聯，重算六個時間平移分布。

[全段確認](CUT_HELD_RESULTS.md)重建 64 組、14,425 條原生路徑，核對五段的全部交集與逐人中點分數。

[新增壓力](CUT_STRESS_RESULTS.md)比對 15,520 份新舊抽樣、22,255 條新路徑、20,480 筆逐人成績和首次完全否決。

[逐筆交換](ENTRY_SWAP_RESULTS.md)核對 3,368 條寫入干預、五段差額與正反兩種順序。

[分歧選擇](DISAGREEMENT_ROUTE_RESULTS.md)重播 41,280 條原生歷程，逐筆驗算 4,835,274 次分歧與八個對照。

[意圖時機](INTENT_TIMING_RESULTS.md)核對 412,800 條意圖路徑和 82,560 次首次觸底期望。

[零分把關](ZERO_POINT_RESULTS.md)核對新舊 30,880 份抽樣及十四種控制的 864,640 條帳目。

[出手配額](INTENT_QUOTA_RESULTS.md)核對 61,760 條、三種抽法的整數分子、停止時刻與補滿次數。

[跨人分歧](TRIAD_ROUTE_RESULTS.md)核對不同人員、相同訓練量、打亂標記和 5,952,000 次逐步比較。

[分歧補驗](RESOLVE_SPLIT_RESULTS.md)從零產生兩遍，核對 308,410,368 條逐切點計分及 458 次介面重播。已有紀錄可用腳本的 `--verify` 選項，需提供分歧補驗目錄與兩張錯票試驗的 singles.gz。

[警示回放](CLOSED_ALERT_RESULTS.md)檢查 1,968 份獨立歷程、1,338,240 次實發及 453,328 次採納。已有記錄可用 `--verify` 指定閉環與原狀態兩個目錄。

[支持組合](SUPPORT_TABLE_RESULTS.md)在舊五批選定後，核對 10,240 份新抽樣及新舊 82,240 條 × 256 種選法。`--verify` 依序指定新檢核、原分歧、零分目錄及 HAR 檔。

[單題撤回](MODE_SITE_RESULTS.md)逐筆核對 5,816 條時序，另重建 509 條原生投影。加上 `--verify` 時依序給此批原始目錄和警示回放目錄。

[同答票值](VOTE_STATE_RESULTS.md)重建兩種前史，核對四種組合的檢查點與實發。`--verify` 只需給單題撤回的原始目錄。

[成功後的情境搜尋](SEARCH_REWARD_RESULTS.md)先核對原 m7，再從三種搜尋條件各重跑八種策略。使用 `--verify` 時依序給新紀錄和警示回放目錄。

[分叉前預測](FORK_FORECAST_RESULTS.md)重建 15,360 個決策點，先封存預測，再核對 76,800 條後續和五種觀察長度。使用 `--verify` 時給原始分叉目錄。

[封頂補驗](TICKET_CAP_RESULTS.md)完整重跑所有切點與首次分歧。使用 `--verify` 時依序給封頂紀錄和舊版價格目錄。

[預留例行查核](RESERVED_ROUNDS_RESULTS.md)重建四組前段長度與預留方式，檢查三個晚切點、兩個情境讀法。使用 `--verify` 時給原始紀錄目錄。

[查一題再換](PROBE_WAIT_RESULTS.md)重建 122,880 條後續。使用 `--verify` 時依序給本次查核與分叉前預測的原始目錄。

[從修正學習](LEARNED_CORRECTION_RESULTS.md)以 HAR 壓縮檔重建三批人員，封存先驗，再按四步延遲重播兩套帳和全部同狀態分叉。

[跨段的個人帳](PERSON_CHAIN_RESULTS.md)用 HAR 重建 768 段，按時間線逐題核對已發出與在途回報、兩套帳及重啟。

[配對風險](PAIRED_SHIFT_RESULTS.md)從三份感測資料重建既有 17,664 條紀錄。已有核對過的紀錄時可用 `--verify` 指定 `events.jsonl`。

[回報總說對](REPORTED_PASS_RESULTS.md)以相同感測紀錄核對查核錯誤、回報延遲及可見上限。可用 `--verify` 指定同一份 `events.jsonl`。

[清空、舊例與回退](CORE_ABLATION_RESULTS.md)先核對既有證據與封存規格，再從相同輸入重建兩次。每位使用者只用同一個 `$HOME/tfcd-work/ablation-replay` 協定目錄。已有完整資料就只覆核，未完成不會自動重開額度。另有完整的一對時，可在 HAR 路徑後加 `--verify` 及該預留目錄，目錄內須有 `reservation.json`、`first` 和 `second`。兩次重建不增加獨立人數。

[時鐘與追問成本](CLOCK_TRANSFER_RESULTS.md)使用封存的無錯答題位置、原始創始者輸入和純量驗算器。已有[單錯票](SINGLE_FAULT_RESULTS.md)的原始紀錄時，執行 `bash tools/run_clock_transfer.sh --verify single/first/paths.bin.gz` 會另驗全部歷程的雜湊並逐題核對無錯紀錄。兩種方式都不啟動新試驗。

[讀取範圍](READ_SUPPORT_RESULTS.md)以原封存輸入、整數相似度排名、逐窗枚舉和 Lean 檢查可選證據。無須下載資料或選取控制器。

[延遲本地讀取](LOCAL_SELECTION_RESULTS.md)可直接核對七份封存證據。若本機已有原始紀錄，執行 `bash tools/run_local_selection.sh --verify "$HOME/tfcd-work/har.zip" "$HOME/tfcd-work/next-241225-f7e1252/selection-1227/trial"` 會先核對兩輪的來源、設定、原始輸入、軌跡與計時雜湊。再從原始查核表重算所有候選窗、各組已發答案和模型歸屬，以單筆錯報、同窗標記改名核對差異，再將三組各自送入全新行程，只用已結算票重算每條訊號，再以逐筆往返和大整數驗算每次選窗。最後驗算記憶更新、另計固定輪服務、扣除空欄位的成本估算，以及有無回報步驟的原始耗時。沒有原始紀錄仍可核對結論、例子、計費恆等式、雙向動態規劃與 80,640 個讀取條件。兩種方式都不重新採樣，沒有新增前景決策。

[八個常駐記憶體診斷窗](FOOTPRINT_RESULTS.md)只在指定 `--measure` 時才開始新量測。需 Linux、可執行的暫存目錄、可讀取自己子行程的 smaps 及 smaps_rollup、邏輯 CPU 2、4、6、8 與 HAR ZIP。約需二十多分鐘，另計建置時間。兩組依序執行，結果目錄由腳本印出。在該目錄下有 `footprint` 和 `mapping` 兩個子目錄，在專案中把兩者的完整路徑依序傳給 `bash tools/run_footprint.sh --verify` 即可連原始紀錄一起驗算。重跑只核對資料與測量規則，不要求時間和常駐記憶體讀數相等。

成功重現時，兩輪逐步紀錄與報表相同，報表也與封存的 JSON 相同。研究條件未通過會如實印出 `False`，執行中止或非零結束碼才表示重現流程出了問題。計時窗是非決定性的獨立診斷，見[狀態與計時](ENDURANCE_RESULTS.md)。沒有實體核可或耗電結論。

## 2　直接使用

```bash
tfcd-runtime self-test
tfcd-lab --web --port 0
# 停止網頁服務後，用相同的工作階段記憶接續。
tfcd-lab --cycles 4 --ask '學會哪些詞' --ask '目標 3 2 避開 2 2' --ask '為什麼'
tfcd-sense --native --demo --ask '感測活動統計'
tfcd-ground --native --demo 1
tfcd-ground --native --demo 17
```

- `tfcd-sense --native --profile pocket --store "$HOME/pocket-life" < phone.jsonl` 接收 50 Hz 的時間序列。每行一筆，例如 `{"stamp_ns":20000000,"g":[0.01,-0.02,0.98]}`。時間為遞增整數奈秒，三軸以 g 表示，絕對值不超過 16。每點間距限制 15–25 ms，間斷則重新暖機，128 點後每 64 點輸出。腰部改為 `waist`。同一目錄只能用同一位置和來源，重播與真實輸入分開。預設每滿 16 窗及正常 EOF 寫入統計，不保存原始訊號。非正常中斷可能遺失最後一批未提交統計。用 `tfcd-sense --profile pocket --store "$HOME/pocket-life" --ask '上次觀察到什麼'` 讀取摘要。可選 `--adaptive` 重用最多三次，對靜止窗仍可能出錯。
- `tfcd-ground --native --sensor torso < torso.jsonl` 每行為 125 × 3 數值陣列，以 DSADS 三軸原始加速度單位計，軀幹可換成 `arm` 或 `leg`。`full` 和 `auto` 每行需三個同時段陣列，依軀幹、右臂、右腿排列。前者全算，後者依分差逐次計算。沒有省略實際取樣。省略 `--native` 即使用 NumPy 參考實作。
- 網頁支援內建感測片段及畫格。另有[聲音頁](SOUND.md)，可用合成音、短音檔或自行啟動錄音。問句不會執行任意指令。選用本機語言辨認時另裝 `llama-cpp-python==0.3.38`，加上 `--model "$GGUF"`。指定 [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`，SHA-256 為 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。該檔未併入套件，無需網路推論服務。

### 從片語到另一種按鍵配置

先依[教學示範](UTTER.md)試用 `tfcd-say`，或在研究室選「從示範學語」。整套離線試驗使用 [SCAN 指定版本](https://codeload.github.com/brendenlake/SCAN/zip/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f)的原始 ZIP，放在 `$DATA/scan.zip`。旁邊如有同名的 `language/scan.zip` 可以直接核對[指定摘要](SYNTAX_PROTOCOL.md)。不需解壓。中文語句試驗與 SCAN 分開，沒有 ZIP 也可以做。

```bash
testdir=$(mktemp -d)
for n in 1 2; do
    PYTHONHASHSEED=$((817+99*n)) python tools/scan_eval.py "$DATA/scan.zip" "$testdir/syntax-$n"
    PYTHONHASHSEED=$((6319+791*n)) python tools/syntax_revision.py "$DATA/scan.zip" "$testdir/syntax-$n" "$testdir/revision-$n"
done
diff -qr "$testdir/syntax-1" "$testdir/syntax-2"
diff -qr "$testdir/revision-1" "$testdir/revision-2"
PYTHONHASHSEED=32273 python tools/utter_replay.py "$testdir/utter-3"
PYTHONHASHSEED=32274 python tools/utter_replay.py "$testdir/utter-4" --tape "$testdir/utter-3/nibbles.bin"
diff -qr "$testdir/utter-3" "$testdir/utter-4"
python tools/check_phrase.py
```

新錄製的抽樣會改變起點。若要重現已報告的第三輪，第一次呼叫也要加上 `--tape "$ARCHIVE/language/utter-3/nibbles.bin"`，其中 `$ARCHIVE` 是實驗證據目錄。原始兩輪只有 `tools/utter_eval.py DEST`，沒有保存抽樣。只能檢查剩下的原始資料，見[追加說明](UTTER_REPLAY_PROTOCOL.md)。

### 一組語句查時間，也做連續試走

接續上面的第三輪教學，須有 `600-1.bin` 與 `review.json`。下面會讀取該組示範，分別從空白重做[回想與推演](RECOLLECTION.md)。題目中的四個名稱來自穿戴資料，不使用教學原有的方向詞。

```bash
python tools/check_recollection.py
for n in 1 2; do
    PYTHONHASHSEED=$((37 + n * 293)) python tools/recollection_eval.py "$testdir/utter-3" "$testdir/recollection-$n"
done
diff -qr "$testdir/recollection-1" "$testdir/recollection-2"
```

### 借用舊裝置的實測表

接續前面的 `$testdir/recollection-1`。會重做[五種模擬器](RELAY.md)的來源學習、拒絕或借用舊規則、480 個新起點與編碼、十次直接枚舉，以及前一輪的回測。

```bash
for n in 1 2; do
    PYTHONHASHSEED=$((37 + n * 293)) python tools/relay_eval.py "$testdir/recollection-1" "$testdir/relay-$n"
done
diff -qr "$testdir/relay-1" "$testdir/relay-2"
```

### 換機後哪些錯誤能被發現

以同一份 `relay-1` 作為兩次獨立重播的起點。保留已經拒絕的案例，絕不以舊實驗中後來補按的按鍵作為抽查知識。

```bash
python tools/check_spotcheck.py
for n in 1 2; do
  PYTHONHASHSEED=$((37+n*293)) python tools/spotcheck_eval.py "$testdir/relay-1" "$testdir/spotcheck-$n"
done
diff -qr "$testdir/spotcheck-1" "$testdir/spotcheck-2"
python tools/spot_history.py "$testdir/spotcheck-1" "$testdir/spot-history.json"
```

### 每秒自主學習，逐筆確認收到

[四秒試用](LISTEN.md)可直接用命令列。重做下列時間測試另需 MHEALTH 和 PAMAP2 的 ZIP。先執行以下命令。全程維持相同的程式與 Python 環境。Linux 的時間紀錄與 Windows 的交叉計時分開保存。

```bash
R=$(mktemp -d)
python tools/listen_source.py "$DATA/mhealth-uci.zip" "$DATA/pamap2-uci.zip" "$R/input"
python tools/check_cutoff.py
for s in pilot first rest; do
    printf 'set -euo pipefail\ncd %q\nexport PATH=%q\nbash tools/listen_run.sh %q %q\n' "$PWD" "$PATH" "$R" "$s" > "$R/$s.sh"
done
printf 'Linux root %s\n' "$R"
```

純 Linux 可依序 `bash "$R/pilot.sh"`、`bash "$R/first.sh"`、`bash "$R/rest.sh"`。最後兩段合計 53,032 秒另加重啟開銷。只有指定 `TFCD_LISTEN_CLOCK=1` 且兩份資料齊全時，`tools/study.sh` 才附帶完整等速測量。要一併重建 Windows 交叉紀錄，直接用下面這個方式啟動三份腳本，每次只執行一次。先在 Windows 端的 `tfcd-runtime` 資料夾開啟 PowerShell，把第一行改成前一步印出的 Linux 路徑。下例假設發行版為 Ubuntu。

```powershell
$R = '/tmp/在此填入實際目錄'
foreach ($s in 'pilot','first','rest') {
    $log = Join-Path $env:TEMP ("tfcd-" + [guid]::NewGuid().ToString() + ".log")
    .\tools\clock_log.ps1 -Launcher "$R/$s.sh" -OutputPath $log
    $unix = '\\wsl.localhost\Ubuntu' + $R.Replace('/','\')
    Copy-Item -LiteralPath $log -Destination (Join-Path $unix "$s\clock-windows.log")
}
```

兩邊紀錄齊備後回到同一個 Bash。核對每一步的狀態、按鍵、父摘要、主機間隔及回覆。新的排程延遲不應要求和原來的測試相同。

```bash
python tools/listen_audit.py "$R" pilot --output "$R/pilot.json"
python tools/listen_audit.py "$R" first --output "$R/first.json"
python tools/listen_audit.py "$R" rest --prior "$R/first.json" --output "$R/rest.json"
```

### 續送及刻意放慢寫入

接續前面在 Windows 留存時鐘的 `$R`。下列前兩行重現連續逾時的統計。合成訊號的中斷、阻塞測試只需要本機 Python 環境，使用新路徑，另需約四分鐘。測試只會結束它自己在臨時目錄建立的接收程序。

```bash
python tools/listen_delays.py "$R/first.json" "$R/first" "$R/delays-first.json"
python tools/listen_delays.py "$R/rest.json" "$R/rest" "$R/delays-rest.json"
I=$(mktemp -d)
for n in 1 2; do
    PYTHONHASHSEED=$((139+n*118)) python tools/intake_recovery.py "$I/intake-$n"
done
python tools/intake_pressure.py "$I/pressure" --reference "$I/intake-1/report.json"
```

### 在同一時間把同一批訊號送給兩種接收端

[原速配對](INTAKE_PAIR_PROTOCOL.md)沿用上一節的輸入目錄。短試送可單獨執行，完整稽核另需保留 `$R/first` 和 `$R/first.json`。以下仍在同一個 Linux 環境中。

```bash
python tools/check_intake.py
for s in pair-pilot pair; do
    printf 'set -euo pipefail\ncd %q\nexport PATH=%q\nbash tools/intake_run.sh %q %q\n' "$PWD" "$PATH" "$R" "$s" > "$R/$s.sh"
done
```

接著用上面的 PowerShell 腳本，將迴圈第一行改成 `foreach ($s in 'pair-pilot','pair') {`。同一台 Windows 主機的計數器會記錄每個階段的進度。驗證時用下列兩個命令，各自留下輸出。

```bash
python tools/intake_pair_audit.py "$R" "$R/pilot-pair.json" --pilot
python tools/intake_pair_audit.py "$R" "$R/full-pair.json" --first "$R/first.json"
```


### 延長個人時間紀錄

[簡短合成範例](CHRONICLE.md)不需要下載資料。下列公開重播沿用上面的 `$R/input`，不需時鐘紀錄。重新接收兩次，包含檔案與目錄同步，每輪 45,464 個提交。使用臨時測試目錄。請勿將個人記憶放入公開重播。

```bash
python tools/check_chronicle.py
T="$R/chronicle"
mkdir -m 700 "$T"
for stream in sync queued; do
    python tools/chronicle_stream.py "$R/input" "$T/$stream" "$stream"
done
python tools/chronicle_eval.py "$R/input" "$T" "$R/chronicle.json"
```

另可設定 `TFCD_CHRONICLE=1` 以 `tools/study.sh` 重做。每個完整秒的提交和各段終點應一致，暫收與提交交錯的時機、檔案雜湊和高峰佇列長度可以不同。

### 原生封包、分段提交和自主研習

[接收方案](AGENT_PROTOCOL.md)使用上面的 `$R/input` 和 `$R/chronicle/sync`。最前一項會重建本機語言介面。一般只看範例，可用已裝好的版本執行第四行。指定 `TFCD_AGENT=1` 會在 `tools/study.sh` 同時加入延長記憶試驗。中止測試只會停止它自己建出的接收子程序，請用沒有個人檔案的空路徑。

```bash
bash tools/compile.sh
bash tools/check_imu.sh
python tools/check_agent.py
python examples/try_agent.py
A="$R/agent"
mkdir -m 700 "$A"
python tools/agent_restart.py "$A/cuts"
for mode in reduced practice json; do
    python tools/agent_stream.py "$R/input" "$A/$mode" "$mode"
done
python tools/agent_replay.py "$R/input" "$A" "$R/chronicle/sync"
```

兩組有額外演練的離線對照以 `tools/agent_offline.py` 限定實驗內的隨機來源。原有資格條件、介入額度和存檔仍走同一個接收器。一般使用與命令列範例不會採用該覆寫。

### 只向來源請求兩處

[選擇與對照](SELECTIVE.md)沿用 `$R/input`，不需等候受試者的實際時間。下列最後一行會呼叫獨立程序，為每個完整秒寫一次新日誌，目錄必須在本機 POSIX 檔案系統。

```bash
python tools/check_selective.py
python examples/try_attend.py
python tools/selective_eval.py "$R/input" "$R/selective-1"
python tools/selective_eval.py "$R/input" "$R/selective-2" --reverse
diff -qr "$R/selective-1" "$R/selective-2"
python tools/attend_eval.py "$R/input" "$R/attend-1" "$R/selective-1/report.json"
```

用 `tools/study.sh` 全量重播時可設定 `TFCD_SELECTIVE=1`。兩個語料庫都要有原始壓縮檔。只試合成資料不用準備公開輸入。

### 主動感知與辨別接線

沿用上節的 `$R/input` 與 `$R/selective-1`。電表使用套件內已核對的三路紀錄。試按辨別只用模擬器。第二輪改變執行順序，翻轉未被選中的位元後才遮住。先完整重算第一輪的選擇，再比對兩個介面的公開紀錄輸出。

```bash
python tools/check_joint.py
python tools/check_circuit.py
python examples/try_joint.py
python tools/joint_eval.py "$R/input" "$R/joint-1" "$R/selective-1/report.json"
python tools/joint_eval.py "$R/input" "$R/joint-2" "$R/selective-1/report.json" --reverse
diff -qr "$R/joint-1" "$R/joint-2"
python tools/joint_eval.py "$R/input" "$R/joint-1" "$R/selective-1/report.json" --audit
python tools/circuit_eval.py "$R/circuit-1"
python tools/circuit_eval.py "$R/circuit-2" --reverse
diff -qr "$R/circuit-1" "$R/circuit-2"
python tools/circuit_eval.py "$R/circuit-1" --audit --joint "$R/joint-1"
```

用 `tools/study.sh` 可設 `TFCD_CIRCUIT=1` 包含 `TFCD_JOINT=1`，後者會啟用 `TFCD_SELECTIVE=1`。單獨執行 `tools/circuit_eval.py` 不需要原始語料，獨立執行 `--audit` 時若省略 `--joint` 就逐步重算兩份公開資料的請求。詳見[主動感知](JOINT.md)與[辨別接線](CIRCUIT.md)。

### 從觀察到句子再到三燈

只用內建的穿戴及分電表紀錄和本機模擬器。獨立執行時選一個空資料夾作 `R`，或沿用前節的 `$R`。估計需數分鐘。可用 `TFCD_CROSSING=1` 加入完整的 `tools/study.sh`。正式應用的微探測使用作業系統亂數。這個離線重現試驗改用可重播的介入序列。

```bash
python examples/try_crossing.py
python tools/check_crossing.py
python tools/crossing_eval.py "$R/crossing-1"
python tools/crossing_eval.py "$R/crossing-2" --reverse
diff -qr "$R/crossing-1" "$R/crossing-2"
python tools/crossing_eval.py "$R/crossing-1" --audit
```

程式將每組假設逐題封存為 `panel-*.z`，按[獨立解題器](../tools/crossing_reference.py)的 `queries` 順序，以 zlib 解壓後按 `FORMAT` 解讀。其他兩份壓縮檔是 UTF-8 JSON。`meanings.json.z` 含完整題目、示範和實測。`policy.json.z` 含每次操作結束時的狀態指紋、所選階段和試走路徑，沒有權杖或個人資料。詳見[測試條件](CROSSING_PROTOCOL.md)和[結果](CROSSING.md)。

### 從觀察到行動

詳見[選題與錯答](PATTERNS.md)及[試走](ROAM.md)。以下使用一次性的本機目錄，兩個程序不可以同時持有同一記憶。測試結束後可保留該目錄作為測試記憶。

```bash
labdir=$(mktemp -d)
python -m tfcd.roam --store "$labdir/m" --learn 歸巢
python -m tfcd.roam --store "$labdir/m" --learn 折返
python -m tfcd.roam --store "$labdir/m" --goal 歸巢 --without 折返 --world gear
python -m tfcd.lab --store "$labdir/m" --ask '順序 歸巢 在哪裡試過' --ask '順序 歸巢 拿掉第1筆呢'
python -m tfcd.roam --store "$labdir/m" --steps 20
```

重做研究時沿用下節產出的 `rhythm-1` 和 `rhythm-2`。先完成本機原生模組建置。使用沒有同名實驗的輸出資料夾。第一輪另完整重算。

```bash
python tools/check_order.py
for n in 1 2; do
    opt=()
    if [[ "$n" == 1 ]]; then opt+=(--verify); fi
    python tools/pattern_eval.py "$out/rhythm-$n" "$out/patterns-$n" "${opt[@]}"
    python tools/pattern_review_eval.py "$out/rhythm-$n" "$out/pat-review-$n" "${opt[@]}"
    python tools/roam_eval.py "$out/roam-$n" "${opt[@]}"
done
for trial in patterns pat-review roam; do diff -qr "$out/$trial-1" "$out/$trial-2"; done
```

模擬試驗的封存含該次 `life.py` 和 `lab.py`。原始碼日後可擴充，重跑時若檔案變動，只能將新來源及結果另存後再比較，不能覆寫先前的來源紀錄。

### 讓程式自行觀察、選擇要驗證的關係與按鍵

以下用新的子目錄示範。操作記錄和實驗室相同，兩邊一次只開一個寫入者。在新目錄連走七步會觀察到第一個可用規律，並在轉盤上第一次試走。組合、先推演、再試走和接線變更的預期結果見[自主研習](LIFE.md)。

```bash
P=$(mktemp -d)/group
tfcd-life --store "$P" --steps 7
tfcd-life --store "$P" --remember 交替 ABABAB
tfcd-life --store "$P" --ask '如果在轉盤先交替再交替'
tfcd-life --store "$P" --try '在轉盤先交替再交替'
tfcd-life --store "$P" --room dial --shift
tfcd-life --store "$P" --try '轉盤交替'
tfcd-lab --store "$P" --ask '研習 上次怎麼做'
```

`tfcd-life --store "$(mktemp -d)/full" --steps 6000` 可用來從空白推進完整公開時間線。命令列一次提交至多 32 步，完整研究透過同一個介面每步分開提交，兩者的提交次數與摘要不同。要重做整合研究，見下方「逐樣本 25 Hz、順序預測與跨領域類比」。

### 個人觀測、記憶和預測

```bash
python examples/try_observer.py
tfcd-lab --store "$HOME/public-change-trial" --diary 3 --ask '日誌 接下來呢' --ask '日誌 上次預測對嗎'
```

[個人觀測](OBSERVER.md)說明 JSONL、真實管線、網頁接續和刪除範圍。[預測](RHYTHM.md)按已見順序核對可用的歷史依據。重做研究請用全新的輸出目錄，以下假設已有本節後方建立的 `$out/scout-dev`、`$out/scout-1`、`$out/scout-2` 和 `$data/pamap2-uci.zip`。

```bash
for n in 1 2; do
    python tools/rhythm_eval.py "$out/scout-dev" "$out/scout-$n" "$data/pamap2-uci.zip" "$out/rhythm-$n"
done
diff -qr "$out/rhythm-1" "$out/rhythm-2"
python tools/observer_recovery.py "$out/observer-pilot" --pilot
for n in 1 2; do
    python tools/observer_recovery.py "$out/observer-$n"
done
```

也可讓 `tools/study.sh` 重做。資料齊備時會重算順序，設定 `TFCD_OBSERVER_CLOCK=1` 另做中止試驗。程序試驗只會終止自己建立的觀測子程序。三次中止都在指定回覆之後。隨機題號和各次計時不要求位元相同，另核對問題、示範、補送位置與時序。

### 延遲三秒的教學

使用上面的 MHEALTH 和離線 `scout-1`。計時和[離線重播](FLOW.md)分開。若只做 Linux 試驗，可設 `TFCD_FLOW_CLOCK=1` 執行資料齊備的 `tools/study.sh`，也可以單獨執行下列發送程式。完整計時包含 Windows 交叉核對，從已啟用的 Linux 環境產生啟動檔，每組各用全新的位置。

```bash
F=$(mktemp -d)
for s in short long; do
    extra=""
    if [[ $s == short ]]; then extra=--pilot; fi
    {
        printf 'set -euo pipefail\ncd %q\nexport PYTHONPATH=%q OPENBLAS_NUM_THREADS=1\n' "$PWD" "$PWD/src"
        echo 'echo starting $(date -u +%s)'
        printf '%q -u tools/flow_trial.py %q %q %s | tee %q\n' "$(command -v python)" "$data/mhealth-uci.zip" "$F/$s" "$extra" "$F/$s.log"
        echo 'echo finished $(date -u +%s)'
    } >"$F/$s.sh"
done
echo "$F"
```

在 Windows PowerShell 把 `$F` 設為上一步顯示的 Linux 路徑。以已安裝 Ubuntu 的 WSL 為例，從執行目錄操作。

```powershell
foreach ($s in 'short','long') {
    $log = Join-Path $env:TEMP ("flow-" + [guid]::NewGuid() + ".log")
    .\tools\clock_log.ps1 -Launcher "$F/$s.sh" -OutputPath $log
    $unix = '\\wsl.localhost\Ubuntu' + $F.Replace('/', '\')
    Copy-Item -LiteralPath $log -Destination (Join-Path $unix "$s\clock-windows.log")
}
```

回到 Linux，對每台機器實際記錄的時間與當時的試驗一起核對。

```bash
for s in short long; do
    extra=()
    if [[ $s == short ]]; then extra=(--pilot); fi
    cp "$F/$s.log" "$F/$s/flow.log"
    python tools/flow_audit.py "$F/$s" "$out/scout-1" "${extra[@]}" --output "$F/$s.json"
done
```

若改核對現成證據，`$F/$s` 用 `$ARCHIVE/scout/flow-$s`，第二個位置參數用 `$ARCHIVE/scout/1`。保留原有兩份日誌，不執行複製步驟。短組仍需 `--pilot`。

### 試驗站、製作與限制問題

預設種子 200，先用新路徑試一次。實驗室首頁用「自學工坊」進入。頁面上提問可省略「工坊」，主頁面及 `--ask` 要附上。先關閉原先開著同一份記憶的服務。

```bash
D=$(mktemp -d)
tfcd-lab --store "$D/lab" --seed 200 --workshop 61 --ask '工坊你學到什麼' \
  --verify-question '如果沒有虹光還能做微光嗎'
tfcd-lab --store "$D/lab" --verify-question '如何取得微光'
tfcd-lab --store "$D/lab" --web --port 0
```

新檔第 61 回完成一件。第一題只需一次否定測試，重開後第二題逐步測七次。實際行走和當場測試分開。未完成的製作可能占用材料，此時需先完成訂單，才能做新的提問試驗。當場試驗會更新磁碟，普通問答不會新增工坊觀測。若輸入無法理解、詞還沒學到或製作正在進行，`--verify-question` 會明確失敗。

### 自主探索與回訪

啟動網頁後按「自主棲地」。也可在新的記憶目錄跑 160 次請求，低儲量休息或重學地圖也算一次。第一條命令的每行是一次回應。環境的補給條件與能量帳目見[試驗說明](HABITAT.md)。

```bash
tfcd-lab --store "$HOME/.local/state/tfcd/orchard" --forage 160 \
    --ask 棲地狀態 --ask 棲地為什麼 --ask 棲地記憶 --ask '棲地比較 目前 電路 1 2'
work=$(mktemp -d)
for i in 1 2; do
    python tools/habitat_eval.py --output "$work/fixed-$i.json"
    python tools/forage_eval.py --archive "$work/routes-$i"
done
cmp "$work/fixed-1.json" "$work/fixed-2.json"
```

固定試驗另做 8 組對照。走路試驗使用作業系統的新抽樣，不能要求兩輪逐步相同。使用 `--archive` 的核對需要 `runs/` 同層的 `habitat/routes-1` 和 `habitat/routes-2`，包含分段存檔與每筆路線。

### 學習動作時自己找還不熟的片段

```bash
tfcd-live "$HOME/pulses" --learn --discover --incremental --familiar --notices cautious
tfcd-live "$HOME/pulses" --familiar-early --notices cautious
```

`--discover` 會改變提問。每十個完整五秒片段挑一段，提供 `question.coverage_gain` 十個分數。請只回答 `question.end_ns` 指定的那一段。`--familiar` 和 `--familiar-early` 只能選一個，分別要看滿五秒及至少兩秒。兩者都保留原本的一秒猜測，通知與模擬只會採用 `observed`。輸入 `{"ask":"熟悉嗎"}` 查詢最近一次比對。這些開關不會更新舊的歷史回答。使用方式與錯誤分類見[未教動作](FAMILIAR.md)。

### 讓候選分區競爭與回退

在全新的目錄跑下面的 [UCI HAR 轉換範例](../examples/evolve_recordings.py)。`classes` 可列出各設定的標籤。第一次成功教學後，才可用該目錄觀察。只有有上個已採納版本時才可 `rewind`。

```bash
A=$(mktemp -d)/waist
for phase in first next; do
  python examples/evolve_recordings.py "$DATA/har.zip" "$phase" | tfcd-evolve "$A" teach --profile waist
done
tfcd-evolve "$A" status --profile waist
python examples/evolve_recordings.py "$DATA/har.zip" stream | tfcd-evolve "$A" observe --profile waist
```

`waist`、`pocket`、`watch` 的教學每行一個 JSON 物件，四個欄位為 `use`（fit 或 review）、`group`（非負整數受試者代號）、`label`（該設定的中文標籤）和 `g`（128 × 3 個加速度數值）。訓練與評核需分人。觀察每行一筆 `stamp_ns`、`g` 三軸值。手錶資料以 9.80665 m/s² 換算成 g。

`watch-time` 的教學另加 `stamp_ns`，每行只放一筆三軸值。分組、角色或標籤更換後重新開始累積。只對已經收到的時間區間做 50 ms 加權平均，收齊 128 格才產生一個 6.4 秒視窗。換設定需新建目錄。詳見[連續修訂與時間資料](ADAPTATION.md)。

若要重現[只校正輸出的版本](PROTECTED.md)，使用不同的新目錄。兩條命令使用相同的分組方式。第二次教學才加 `--protect`，拒絕時狀態只新增來源角色與時間。前景下個視窗再讀取已完整發布的狀態。已完成的輸出不會改判。

```bash
B=$(mktemp -d)/waist
python examples/evolve_recordings.py "$DATA/har.zip" first | tfcd-evolve "$B" teach --profile waist
python examples/evolve_recordings.py "$DATA/har.zip" next | tfcd-evolve "$B" teach --profile waist --protect
python examples/evolve_recordings.py "$DATA/har.zip" stream | tfcd-evolve "$B" observe --profile waist
tfcd-evolve "$B" rewind --profile waist
```

### 用連續動作教新的名稱

網站以六種公開動作示範同一個選題演算法。命令列可直接重現第 0 至第 18 題的進度。每次 `--demo` 從空白開始，示範不接觸個人記憶。

```bash
tfcd-field --demo 0
tfcd-field --demo 1
tfcd-field --demo 18
```

真實輸入從標準輸入讀取，每行一個 UTF-8 JSON 物件，最多 2,048 B。以 `tfcd-field --store "$HOME/torso-life"` 接收單路，或用 `tfcd-field --triple --defer-arm --store "$HOME/three-sites"` 處理同步的軀幹、右臂與右腿。讓程式建立新的私有目錄。三路與單路的記憶分開，不能混用。以下為三路的一個時間點，單路只留 `at_ns` 和 `torso`。

```json
{"at_ns":40000000,"torso":[0.02,-0.03,9.80],"arm":[0.1,9.62,-0.35],"leg":[0.4,9.77,0.01]}
```

1. 使用 25 Hz 的三軸加速度，單位 m/s²，每軸絕對值不超過 156。時間為遞增整數奈秒，期望間距 40 ms。間距超出 32–48 ms 時，會放棄未完整片段、未滿批的選題資料和待答問題，從新時間點開始。每 125 筆形成一段，不重疊。等待 10 段時約需 50 秒輸入。
2. 每段輸出 `observation`。每第 10 段另含 `question`，其中 `clip` 是本次程序中想詢問的段號，可能早於最新的一段。若知道答案，可在同一程序送入 `{"answer":"此處填入當次 question.token","word":"跳躍"}`。每個問題只收一次，下一題、斷訊或重啟後不再有效。沒有回答就不會從自己的猜測更新。每詞最多 8 個原型、24 個詞、1–24 個中文字、英文字母或數字。原始時間序列不寫入記憶，特徵原型仍可能具有個人識別性。
3. 也可送入 `{"ask":"學會哪些詞"}`、`{"ask":"回想 跳躍"}`、`{"ask":"上次動作"}` 或 `{"ask":"為什麼問"}`。上次動作指這次程序的分類，與跨重啟保存的名稱分開。延後計算右臂時，最多會在記憶體暫存一批 10 段右臂資料。兩路已決定答案時省略第三票。被選去教學的片段會補算右臂。
4. 想把辨認接到模擬器，先用 `tfcd-lab` 示範並命名一條路徑，例如「跳躍」，然後停止網頁服務。同名才能連動，兩邊詞長及可用字元交集為 1–12 個漢字或英文字母，另須避開保留詞。以下指令指定預設模擬記憶，在另一個目錄繼續三路感測學習。

```bash
LAB="${XDG_STATE_HOME:-$HOME/.local/state}/tfcd/lab"
tfcd-field --triple --defer-arm --store "$HOME/three-sites" --respond-in "$LAB" --max-cycles 16
# 結束輸入後再開啟實驗室讀取最後一次已完成的回應
tfcd-lab --store "$LAB" --ask '上次感應'
```

同一感測記憶中連續兩段都至少兩處同名後，才會嘗試已學的模擬路徑。穩定的同一名稱不會反覆喚醒，直到另一名稱穩定、資料斷開、重新教學或重開程序。每次啟動的反應上限為 1–128，預設 16 次。自選環境後尚須本輪觀察有足夠介入證據。若不是預設種子，以 `--lab-seed` 設成原實驗室的 200–219 之一。可另加 `--allow-setup` 在同一預算內先選可行起點，會增加錯誤移動的機會。輸出中的 `setup` 為另付出的按鍵，`executed` 是原示範的實際模擬軌跡。回應在主機程序同步處理，沒有硬即時保證。沒有指定 `--respond-in` 不會連動。

在上述三處連動指令加上 `--confirm-all`，只有即將喚醒的那一窗需要三處同意。若前兩處已經一致，會為這次確認多算手臂。未確認時保持觀察，沒有扣除模擬額度。[無切換提示試驗](CONTINUOUS_PROTOCOL.md)直接用連續的人體讀值測試兩種策略。手臂原始訊號仍須同步提供。

### 每秒檢查有沒有換活動

只在已有三部位記憶後使用。這個模式只接收感測樣本，不收教學或問題。每秒輸出一次。前四秒只出初選，至少第六秒才可能穩定。兩個完整判斷重疊四秒。使用下列第一個指令可只觀察，第二個才會連動已有示範的模擬器。

```bash
tfcd-field --triple --store "$HOME/three-sites" --watch
tfcd-field --triple --store "$HOME/three-sites" --watch --respond-in "$LAB" --background --max-cycles 16
```

`--background` 另開模擬執行緒。適合按原始節奏提供資料，事件使用 `clip` 對應秒次。佇列只容四份判斷，塞滿再投遞或等候超過一秒會失敗並停止，不能用全速管線灌入。離線快速回放時省略 `--background`。標準輸出要及時讀取，以免阻塞。操作皆限於模擬器。這是[每秒檢查的取捨](WATCH_PROTOCOL.md)與[真實節奏的試驗](PACED_PROTOCOL.md)。

### 一邊觀察一邊學習

沿用三處 25 Hz 的逐行輸入格式。請使用獨立記憶。以下各行是不同的執行方式，向標準輸入逐行送 JSON，結束一個程序再使用下一個。

```bash
tfcd-live "$HOME/pulses" --learn
tfcd-live "$HOME/pulses"
tfcd-pulse "$HOME/pulses" status
tfcd-pulse "$HOME/pulses" observe
tfcd-pulse "$HOME/pulses" observe --swift
```

* `tfcd-live` 每 25 筆輸出一次。單秒判斷在 `observed`，`strength` 為 0、1、2（未決、弱、強）。`stable` 只在達成穩定改變的那一秒出現名稱。`examined` 為本秒查過的示範片段數。`--learn` 允許新建記憶和提問。在十個完整五秒段後取一段，問題同時回傳索引 `choice`（0 至 9）和結束時間 `end_ns`。輸入 `{"answer":"當次 question.token","word":"走路"}` 可教該段。同一問題、跨斷訊或重開後的答案不能再用。新回答只影響未來，斷訊丟棄不滿五秒的資料和短期觀測，保留候選池中已完整的五秒段。詞典和每詞最多 40 個短段特徵會存檔，未加密。
* 輸入 `{"ask":"上次動作"}`、`{"ask":"最近一分鐘"}`、`{"ask":"記得什麼"}`。前兩項只查本程序最近最多 60 個完整秒。重啟只保留學到的名字與辨識特徵。若給 `--respond-in "$LAB" --max-cycles 16`，另用同名路徑嘗試回應。在 `tfcd-live`，「其他」永遠不選路徑。
* `tfcd-pulse` 只做其中一種操作。另可用 `teach` 分開教，`observe` 預設較審慎，`--swift` 連續兩票同名即算，`--full` 逐一搜尋。此處所有名稱均為普通類別。兩個介面的模擬都在前景等待，沒有控制外界的能力。[逐秒延遲和誤認](PULSE.md)。

### 連續教學時縮短建表和分離收件

```bash
tfcd-live "$HOME/pulses" --learn --incremental --notices cautious
tfcd-live "$HOME/pulses" --learn --incremental --queued
tfcd-field --store "$HOME/field" --triple --defer-arm --queued
```

* `--incremental` 保留有效的最近異類距離與見證。每次只更新一類。第一次開啟仍會重建。存檔格式和原本的單秒記憶相同。若要核對原生程式，可用 `bash tools/check_delta.sh` 和 `python tools/check_delta.py`。
* `--queued` 適合按實際節奏送入的 JSONL。每筆以 LF 分隔。請持續讀取輸出。前景負責取出完整行並依序交件，一個工作執行緒處理判斷、問答、存檔和輸出。上限為一筆處理中加四筆等候。加入第五筆等待資料、開始處理前已等超過一秒、超過大小限制或工作端故障時停止。正常 EOF 會先完成已收件的工作。
* 只有 `taught` 代表收到寫入確認。錯誤時進行中的寫入可能已完成，待處理的輸入會中止。請重啟核對記憶，勿自行重送過期答案。系統管線和來源端沒有納入佇列上限。一般檔案高速回放請用原本的同步模式。排隊選項下 `tfcd-field` 和 `tfcd-live` 每行含換行分別最多 2,048 和 4,096 位元組。兩者的感測存檔格式不同，必須分開。

### 降低重複通知

```bash
tfcd-live "$HOME/pulses" --learn --from-100hz --notices cautious
```

沿用逐行輸入。指定 `--notices` 時，依 `notice` 通知，`stable` 仍供檢查原分類。可送入 `{"ask":"最近通知"}`。可選 `usual`、`quiet`、`quorum`、`cautious`，見[操作與取捨](NOTICES.md)。保守版延後通知，可能漏掉短促動作。

### 把比較詞帶到即時資料流

用實驗室的「學比較詞」教 `起伏`。先關閉使用相同存檔的網頁服務，再執行下列其中一種。讀取比較詞時會取得記憶快照，隨後釋放實驗室。這個選項不啟動模擬。

```bash
LAB="${XDG_STATE_HOME:-$HOME/.local/state}/tfcd/lab"
tfcd-live "$HOME/pulses" --learn --read-words "$LAB"
tfcd-live "$HOME/pulses" --learn --read-words "$LAB" --from-100hz
```

預設仍以 25 Hz 給三組同步讀值。加上 `--from-100hz` 後，才以 100 Hz 接收，時間落在第一個時間戳起每 10 ms 的格點，容許前後 2 ms，不可佔用同一格兩次。可以用 `null` 表示單軸或整個部位缺資料。缺項或跳格時，丟棄所在的四筆組，立即取消待答題。輸入超出範圍或時鐘錯誤會停止。不要自己用零補值。

連續送完至少兩個整秒後，另送一行 `{"ask":"比較 起伏"}`。以軀幹加速度模長（千分之一 m/s²）比較前一秒與當前一秒，時間在左、右依序排列。可給至多三個不同的比較詞，以空格分開。前面平手才繼續。資料斷訊後要重新累積。比較結果不會代替動作投票。作者的網頁教學例子用每五筆的平均幅度，線上兩秒以每秒 25 筆各自的幅度直接比較，採樣間距有別。

重做[比較詞試驗](COMPARISONS.md)時，用下方物理量試驗所列四份資料及 `dsads-uci.zip`。需要 SciPy。離線核對已附紀錄只需 NumPy。

```bash
python tools/check_compare.py
python tools/compare_eval.py "$DATA" --output "$T/compare.json"
python tools/compare_eval.py "$DATA" --output "$T/compare-repeat.json"
cmp "$T/compare.json" "$T/compare-repeat.json"
python tools/check_challenge.py
for suffix in '' '-repeat'; do
    python tools/challenge_eval.py "$DATA" --prior "$T/compare$suffix.json" --output "$T/challenge$suffix.json"
    python tools/contrast_eval.py "$DATA" --compare "$T/compare$suffix.json" --challenge "$T/challenge$suffix.json" --output "$T/contrast$suffix.json"
    python tools/invent_eval.py "$DATA" --compare "$T/compare$suffix.json" --contrast "$T/contrast$suffix.json" --output "$T/invent$suffix.json"
    python tools/revisit_eval.py "$DATA" --compare "$T/compare$suffix.json" --contrast "$T/contrast$suffix.json" --invent "$T/invent$suffix.json" --output "$T/revisit$suffix.json"
done
cmp "$T/challenge.json" "$T/challenge-repeat.json"
cmp "$T/contrast.json" "$T/contrast-repeat.json"
cmp "$T/invent.json" "$T/invent-repeat.json"
cmp "$T/revisit.json" "$T/revisit-repeat.json"
```

[追加查證](CHALLENGE.md)要在教過至少一題後開始。介面上的「開始查證」先展示第一題，送出第一個答覆後才會存檔。未完成八題或排除全部解釋時，這個詞不能用於即時比較。初始圖形用實際單位，查證題是沒有物理單位的合成整數。

[組合新規則的實驗](INVENTION.md)需要同一批物理量和穿戴資料。「探索新規則」會用到所有既有的示範。若已經開始「查證」或「探索新規則」，就必須完成那一輪才能把新詞用於即時資料流。查證時的整數為教學數值，刻意重問的舊例會沿用最初存入的整數。查證時可能左右互換。

### 在不同程序之間做無座標盲測

```bash
D=$(mktemp -d)
tfcd-map --store "$D/ordinary" --learn 晨霧
tfcd-map --store "$D/ordinary" --seek 晨霧
tfcd-map --store "$D/ordinary" --seek 晨霧 --kind altered
tfcd-map --store "$D/sym" --kind symmetric --learn 晨霧
tfcd-map --store "$D/sym" --kind symmetric --seek 晨霧
tfcd-map --store "$D/sym" --kind symmetric --seek 晨霧 --ask-once
```

逐條執行。相同裝置設定須用相同 `--seed`，預設 200。學習只在新來源成功一次。目標裝置永遠重新探索。無座標的 `path` 和 `target` 使用零起算的感測簇，中文呈現從一開始。兩種反例預期回傳 2，狀態可為 `incompatible` 或 `ambiguous`，證據不足或感測有矛盾也會停止。`--ask-once` 額外使用一次非目標示範，資料由知道真實對應的模擬教師提供。

### 只預報、不控制的數值資料流

每一時刻有一個已知輸入 u 和一個量測值 y。準備兩份無標題 CSV，欄位為 `tick,u,y`，各自從 0 開始，時間間隔固定。數值須有限且絕對值不超過 10⁶。訓練建議至少 512 行，上限 250,000 行，追蹤可分多個行程。以下以 8 步後為例。

```bash
ROOT=$(mktemp -d)
tfcd-forecast "$ROOT/forecast" train --horizon 8 < train.csv
tfcd-forecast "$ROOT/forecast" follow < unseen.csv > predictions.jsonl
tfcd-forecast "$ROOT/forecast" status
```

前 16 筆累積歷史，之後每行都會給出預測目標時間、只看輸出的預測、訓練選出的預測、兩者混合值、權重、已結算筆數和已落盤的最後時間。舊預報的答案要等 8 筆後才可修正權重。選擇 1、8、16 或 64 步，另可在訓練時加 `--warm 50`。資料中斷後依 `status` 回傳的 `next_tick` 提供後續資料，跳號和重複皆拒收。預設每 256 筆及正常結束時保存。異常中斷可能需要重送剛才的一段，讀取端應依目標時間去重。可用 `follow --checkpoint 1` 改為逐筆同步，會增加寫入成本。記憶中包括最近 17 筆原始資料，沒有加密。

## 3　從原始資料重做研究

以下檔名是本機快取名稱。先從原始出處取得指定壓縮檔並保留原位元組。用 `sha256sum` 核對，各腳本也會核對。個人原始檔、公開原始壓縮檔與 GGUF 均未納入 Git 變更。

| 來源 | 本機快取名稱 | SHA-256 |
|---|---|---|
| [UCI HAR 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)，內含 UCI HAR Dataset.zip 的外層壓縮檔 | `har.zip` | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` |
| [MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) 的 B_Accelerometer_data.zip | `motion.zip` | `0bf7446dd2e6aca6f7a6ea55012c7e3d7a43887c34c6d05d480473f3216ee07b` |
| [UCI Daily and Sports Activities 256](https://archive.ics.uci.edu/dataset/256/daily%2Band%2Bsports%2Bactivities)，包含 data/a01/p1/s01.txt | `dsads-uci.zip` | `f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e` |
| [單筆手勢原始紀錄](https://depts.washington.edu/acelab/proj/dollar/xml.zip) | `strokes.zip` | `c5d81282e46571d813fdcab06d67ef96c848c736922deaba5189a9658b1e43f6` |
| [UCI WISDM 507](https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip) | `wisdm-uci.zip` | `6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469` |
| [FSDD 固定版](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/d6938f9bf1545aa66d8489fc9f1385a7abd64282) | `fsdd-v1.0.10.zip` | `0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f` |

```bash
# 只在需要另外兩組外部試驗且已經備妥工具時設定。
# export TFCD_GGUF=/absolute/path/to/qwen.gguf
# export TFCD_GUEST_KERNEL=/absolute/path/to/vmlinuz
# 可指定允許使用的邏輯處理器，省略時取第一個。
# export TFCD_CORE=2
# 選用同時控制與壓縮。須能使用三個不同的邏輯 CPU，另需約八分鐘。
# export TFCD_CONCURRENT_CORES="2 4 6"
D=$(mktemp -d)
bash tools/study.sh "$D/run" "$DATA"
(cd "$D/run" && sha256sum -c --quiet SHA256SUMS)
```

`$DATA` 指向上表四個原始檔的父目錄。用絕對路徑。這會重新編譯、逐項試驗及核對六個訓練／回放產物與隨附檔位元組一致。二進位完全一致只針對已記錄的平台與函式庫，換平台可能牽涉浮點差異。腳本不會覆寫舊實驗，失敗會停在該項，並留存 `logs/`。部分試驗採系統亂數，不能期待每次的探索路線、時間、雜湊與結果完全相同。

新增的[提問](FIELD_PROTOCOL.md)、[延後計算與選擇性回答](AGREEMENT_PROTOCOL.md)、[感測連動](RESPONSE_PROTOCOL.md)與[組句](PHRASE_PROTOCOL.md)也能各自重做。以下用新的臨時目錄， `stream` 第 2 個參數為先前同一切分的投票結果，感測連動的第 2 個參數為串流結果。兩種連動策略用相同資料，模擬器會依新介入亂數再觀察。

```bash
T=$(mktemp -d)
python tools/field_eval.py "$DATA/dsads-uci.zip" --output "$T/field"
python tools/agree_eval.py "$DATA/dsads-uci.zip" --output "$T/agreement.json"
python tools/stream_eval.py "$DATA/dsads-uci.zip" "$T/agreement.json" --output "$T/stream.json"
python tools/response_eval.py "$DATA/dsads-uci.zip" "$T/stream.json" --output "$T/response.json"
python tools/response_eval.py "$DATA/dsads-uci.zip" "$T/stream.json" --allow-setup --output "$T/response-setup.json"
python tools/continuous_eval.py "$DATA/dsads-uci.zip" --output "$T/continuous.json"
python tools/duet_eval.py "$DATA/har.zip" --cores 2 4 6 --pilot --output "$T/duet-pilot.json"
python tools/duet_eval.py "$DATA/har.zip" --cores 2 4 6 --output "$T/duet.json"
python tools/probe_eval.py --pilot --output "$T/probe-pilot.json"
python tools/probe_eval.py --output "$T/probe.json"
python tools/watch_eval.py "$DATA/dsads-uci.zip" --output "$T/watch.json"
bash tools/check_pulse.sh
python tools/check_pulse.py --output "$T/pulse-formal.json"
for suffix in '' '-repeat'; do
  python tools/pulse_eval.py "$DATA/dsads-uci.zip" --prior "$T/watch.json" --output "$T/pulse$suffix"
  python tools/live_eval.py "$DATA/dsads-uci.zip" --pulse "$T/pulse/pulse.json" --watch "$T/watch.json" --output "$T/live$suffix.json"
done
python tools/interview_eval.py --output "$T/interview.json"
python tools/interview_eval.py --explicit-limit --output "$T/interview-first.json"
python tools/phrases_eval.py --output "$T/phrases.json"
python tools/acoustic_eval.py "$DATA/fsdd-v1.0.10.zip" --output "$T/acoustic.json"
for mode in spoken listen; do
  for suffix in '' '-repeat'; do
    python "tools/${mode}_eval.py" "$DATA/fsdd-v1.0.10.zip" --acoustic "$T/acoustic.json" --interview "$T/interview.json" --output "$T/$mode$suffix.json"
  done
done
python tools/dormant_eval.py "$DATA" --output "$T/dormant"
python tools/lineage_eval.py "$DATA" --prior "$T/dormant/dormant.json" --output "$T/lineage"
python tools/wrist_quality.py "$DATA/wisdm-uci.zip" --prior "$T/dormant/dormant.json" --output "$T/wrist-quality.json"
python tools/wrist_clock_eval.py "$DATA/wisdm-uci.zip" --prior "$T/dormant/dormant.json" --output "$T/wrist-clock"
python tools/protected_eval.py "$DATA" --prior "$T/lineage/lineage.json" --timed "$T/wrist-clock/wrist-clock.json" --output "$T/protected"
python tools/check_protected.py --study "$T/protected/protected.json" --archive "$T/protected" --output "$T/protected-formal.json"
python tools/check_dormant.py --study "$T/dormant/dormant.json" --timed "$T/wrist-clock/wrist-clock.json" --output "$T/dormant-formal.json"
```

| 要單獨重做的問題 | 腳本與參數 |
|---|---|
| 原始基準 | 在乾淨的 a61e875 編譯該版 `tools/compile.sh`。工作目錄為該版的 tfcd-runtime，執行 `PYTHONPATH="$PWD/src" python "$NEW/tools/learning_eval.py" --output "$D/baseline.json"`，其中 NEW 指向本分支的 tfcd-runtime。研究腳本輸出的 current-founders 是目前程式的新量測。 |
| 記憶、好奇心、主動、推理、無座標、詢問 | `python tools/NAME_eval.py --output "$D/NAME.json"`。NAME 依序可用 memory、exploration、active、routes、atlas、question。每次在新路徑執行。 |
| 規則、介入與跨程序 | `python tools/lab_eval.py --output "$D/lab.json"` 可加 `--gguf "$GGUF"`。另有 `python tools/arm_study.py --output "$D/arm.json"` 及 `python tools/mission_eval.py --output "$D/mission"`。後者建立新目錄。 |
| 真實感測、壓縮與手勢 | [study.sh](../tools/study.sh) 列出 har、pocket、cues、regions、grounding、folds、compute、strokes 及 shape 的輸入和產物。省算測試的計時分母見 [COMPUTE_PROTOCOL.md](COMPUTE_PROTOCOL.md)。 |
| 真實客體重新開機 | `python tools/fault_eval.py "$KERNEL" --output "$D/recovery.json"` 和 `python tools/long_eval.py "$KERNEL" --output "$D/long.json"`。不要傳入實體磁碟。 |

QEMU 試驗使用 Linux x86_64、`qemu-system-x86_64` 8.2.2、SeaBIOS、cpio、靜態 busybox、mkfs.ext4 和可讀的客體核心。原始客體為 Ubuntu 6.8.0-155-generic，核心 SHA-256 為 `83c9ad01c3198d234cdf451e416bb10f969c369b04855be1b5bcf9133b0c13cd`。使用可開機至 initramfs 且支援 virtio-blk、ext4 的核心。工具會建一個臨時初始檔案系統，兩個一次性映像為 32 MiB 和 2 MiB。沒有網路、主機檔案系統掛載或主機電源操作。使用客體內的 SIGKILL 或該虛擬機的 QMP system_reset。測完刪除臨時映像，保留 JSON 及主機端核對資料。

### 逐樣本 25 Hz、順序預測與跨領域類比

以 `$T` 為可寫的實驗目錄，`$D` 為快取。完整感測試驗要跑 12 小時 39 分以上，可單獨選擇 `TFCD_PACED_CLOCK=1`。這條命令只收 Linux 實測。如需從當次原件比對 Windows 進度，另用 `python tools/pace_clock.py "$ARCHIVE/paced" --output "$T/host-pace.json"`，指定未存在的輸出檔。

```bash
python tools/paced_eval.py "$D/dsads-uci.zip" --archive "$T/paced-pilot" --pilot
python tools/paced_eval.py "$D/dsads-uci.zip" --archive "$T/paced"
python tools/check_blend.py
python tools/check_analogy.py
```

先依「個人觀測、記憶和預測」取得 `rhythm-1` 及 `rhythm-2`，或採用已封存的 `scout/rhythm-1` 與 `scout/rhythm-2`。從 [UCI 235](https://archive.ics.uci.edu/static/public/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption.zip) 取得 `household-uci.zip`，從 [UCI 849](https://archive.ics.uci.edu/static/public/849/power%2Bconsumption%2Bof%2Btetouan%2Bcity.zip) 取得 `tetouan-uci.zip`。完整 ZIP 的雜湊分別見[家庭計畫](ANALOGY_PROTOCOL.md)與[城市計畫](REST_PROTOCOL.md)。順序假說的實驗可直接用隨附的三路分表位元，不需另行下載。

```bash
for n in 1 2; do
  extra=()
  if [[ $n == 1 ]]; then extra+=(--verify); fi
  python tools/blend_eval.py "$T/rhythm-$n" "$T/blend-$n" "${extra[@]}"
  python tools/analogy_eval.py "$D/household-uci.zip" "$T/analogy-$n" "${extra[@]}"
  python tools/rest_eval.py "$D/tetouan-uci.zip" "$D/household-uci.zip" "$T/rest-$n" "${extra[@]}"
  python tools/motifs_eval.py "$T/motifs-$n" "${extra[@]}"
  python tools/play_eval.py "$T/motifs-$n" "$T/play-$n"
  python tools/life_eval.py "$T/motifs-$n" "$T/rest-$n" "$T/life-$n"
done
for trial in blend analogy rest motifs play life; do diff -qr "$T/$trial-1" "$T/$trial-2"; done
cmp "$T/analogy-1/electric.bin" src/tfcd/data/electric.bin
```

`tools/study.sh` 在快取具備相應檔案時執行上述離線比較。可從 [25 Hz 原時間紀錄](PACED.md)、[編碼與位元損失](BLEND.md)、[跨領域預測](ANALOGY.md)、[從例子提出假說](MOTIFS.md)、[探索與試走](PLAY.md)和[自主研習](LIFE.md)查到各次分母。

### 跨裝置動作詞和每二十秒一次的提問

將 [MHEALTH](https://archive.ics.uci.edu/static/public/319/mhealth%2Bdataset.zip) 另存為 `mhealth-uci.zip`，SHA-256 為 `16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0`。同一資料夾放下面九人時間線的 [PAMAP2](https://doi.org/10.24432/C5NW2H) 原始 ZIP。只解析加速度與活動名稱。以下以環境變數 `DATA` 指向兩份壓縮檔的目錄。若兩者都可讀，`tools/study.sh` 會做完整比較。

```bash
python tools/scout_eval.py "$DATA/mhealth-uci.zip" "$DATA/pamap2-uci.zip" scout-dev --development
for n in 1 2; do
    python tools/scout_eval.py "$DATA/mhealth-uci.zip" "$DATA/pamap2-uci.zip" "scout-$n"
done
cmp scout-1/report.json scout-2/report.json
cmp scout-1/trials.xz scout-2/trials.xz
```

每次都從 ZIP 重建來源例子、十二個參照及開發時間線，校驗後才評分。程式版本相同時，`report.json` 可與 [收錄報告](evidence/scout-1.json) 對照。不同壓縮器版本不應比較壓縮位元，應比較解壓內容。

### 從拒答、主動提問到重開後追問

沿用上一節的 `scout-dev`、`scout-1` 和 `scout-2`。前兩項分別重讀對應輪次的資料。最後一項只用套件隨附的開發三人資料，會建立臨時的空白記憶，使用同一個 Python 解譯器啟動本機命令列。

```bash
for n in 1 2; do
    python tools/support_eval.py scout-dev "scout-$n" "support-$n"
    python tools/attention_eval.py scout-dev "scout-$n" "attention-$n"
    python tools/diary_eval.py "diary-$n"
done
for name in support attention diary; do
    diff -qr "$name-1" "$name-2"
done
```

比較[拒答代價](SUPPORT.md)、[等額提問](ATTENTION.md)和[日誌](DIARY.md)。前兩項動作辨識的計分單位是有標記的秒，後一項檢查主動選中的問題、儲存的一致性和可追溯的回答。後一項包含當次執行的應用程式原始碼快照。後續修改應用程式時，快照摘要可能變化，請分開核對決策、問答和資料本身。

### 相同動作名稱的提前停止和連續收件

沿用上節的壓縮檔、輸出目錄與原生建置。確認 `src/tfcd/libtfcd_glimpse.so` 已建立。

```bash
python tools/check_glimpse.py
bash tools/check_glimpse.sh
for n in 1 2; do
    python tools/glimpse_eval.py "$DATA/mhealth-uci.zip" "glimpse-$n" --prior "scout-$n/report.json"
done
diff -qr glimpse-1 glimpse-2
python examples/try_motion.py --pace
```

前兩輪逐秒核對凍結起點和每二十秒提問的狀態。最後一行獨立用兩種合成訊號和一次性目錄，實際跑約 80 秒。若只看 Linux 內部時間，命令如下。完整組約 4 小時 27 分 13 秒，另加開檔與寫檔時間。每個輸出目錄都必須是新的。

```bash
python -u tools/motion_trial.py "$DATA/mhealth-uci.zip" short --pilot | tee short.log
python -u tools/motion_trial.py "$DATA/mhealth-uci.zip" long | tee long.log
```

若要重算雙時鐘報表，改在 Windows PowerShell 呼叫 [clock_log.ps1](../tools/clock_log.ps1)。先建好 Linux 啟動檔，指定已安裝的執行環境、資料與工作路徑。以下只示範短組。正式組要移除 `--pilot`，並換另一個新資料夾。電腦休眠和佇列滿載可能會中止實驗。

```bash
#!/bin/bash
set -euo pipefail
cd "$HOME/tfcd-runtime"
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
printf 'starting %s\n' "$(date -u +%s)"
python -u tools/motion_trial.py "$HOME/data/mhealth-uci.zip" "$HOME/clock-short" --pilot | tee "$HOME/short.log"
printf 'finished %s\n' "$(date -u +%s)"
```

```powershell
./tools/clock_log.ps1 -Launcher /home/me/run-short.sh -OutputPath C:\Temp\clock-windows.log
```

回到先前 Linux 的來源目錄，複製兩份時鐘紀錄，不要修改行序。第二個位置參數用同一輪離線報告的目錄。

```bash
cp /mnt/c/Temp/clock-windows.log "$HOME/clock-short/"
cp "$HOME/short.log" "$HOME/clock-short/motion.log"
python tools/motion_audit.py "$HOME/clock-short" scout-1 --pilot --output short-clock.json
```

收錄的[短組報表](evidence/motion-short.json)可用 `實驗證據/scout/realtime-short` 及 `實驗證據/scout/1` 重新核對。[七人全程報表](evidence/motion-long.json)使用 `實驗證據/scout/realtime-long`，不加 `--pilot`。例如在執行目錄指定 `ARCHIVE` 為實驗證據根目錄後執行下列兩步。時間與記憶雜湊只針對同一次的原始紀錄。

```bash
python tools/motion_audit.py "$ARCHIVE/scout/realtime-long" "$ARCHIVE/scout/1" --output "$T/long-clock.json"
cmp research/evidence/motion-long.json "$T/long-clock.json"
```

### 從規則介入到可行性驗證

先依開頭設定來源目錄、原生函式庫和 Lean。無需外部訓練檔。前三組會在 `study.sh` 中執行。製作課程用系統隨機數，各輪獨立核對原始資料，不能要求兩輪時間、位元組或移動取樣完全相同。

```bash
T=$(mktemp -d)
for n in 1 2; do
  python tools/recipe_eval.py "$T/learn-$n"
  python tools/course_eval.py "$T/course-$n" "$n"
  python tools/witness_eval.py "$T/witness-$n"
done
for f in trials.jsonl report.json; do cmp "$T/learn-1/$f" "$T/learn-2/$f"; done
for f in questions.jsonl report.json; do cmp "$T/witness-1/$f" "$T/witness-2/$f"; done
python tools/check_workshop.py
python tools/check_witness.py
```

[兩種記憶策略的長時間對照](SEASON.md)另行執行。開始到結束期間，固定程式碼和輸入。每 900 回完成一段，可用 `--through 1` 核對第一段。完整評分需要額外時間。以下 Linux 命令只寫自己的時鐘。若另收 Windows 時鐘，請在第一次完整評分前把外部紀錄及 Linux 輸出存為該目錄的 `clock-windows.log`、`seasons.log`，評分附加 `--host-clock`。格式同下方的感測重播。

```bash
python -u tools/season_run.py "$T/pilot" --pilot
python tools/season_eval.py "$T/pilot"
python -u tools/season_run.py "$T/season" | tee "$T/season.log"
python tools/season_eval.py "$T/season"
python -u tools/season_raw.py "$T/raw-pilot" --pilot
python tools/season_raw.py "$T/raw-pilot" --evaluate --pilot
python -u tools/season_raw.py "$T/raw-full" | tee "$T/raw-full.log"
python tools/season_raw.py "$T/raw-full" --evaluate
```

兩次正式實驗從各自空白的路徑開始，用兩種不同的排程時鐘。各需至少 28,800 次排程，另有程序啟動與核對時間。若已在首次完整評分加上 `--host-clock`，可另用 `python tools/season_rate.py "$T/raw-full" --output "$T/rate-raw.json"`。初版則換成 `"$T/season"`，輸出至另一個新檔案。

### 低解析度定位、校正與反向重演

使用 [DAVIS 2016 官方壓縮檔](https://cgl.ethz.ch/Downloads/Data/Davis/DAVIS-data.zip)。可直接傳入完整的 `DAVIS-data.zip`，不需解開。下例把檔案稱為 `davis480.zip`。本機從完整 ZIP 的中央目錄按範圍下載，確認 ETag 和 ZIP 成員校驗，保留 README、Annotations/db_info.yml、三份 480p 清單及[約定](VISION_PROTOCOL.md)中的 42 段 480p 原始 JPEG 與 PNG。選取的 5,965 個檔案依檔名排序，以 ZipInfo 預設時間和 ZIP_STORED 重包，得到 395,484,443 位元組，SHA-256 為 `f5d7cab002bd84c13c029442bc38319e5ee5cbc40a8a2f10a4d4939a477f5c12`。這不是 1,958,016,855 位元組的官方包雜湊。原始檔案集合的逐段摘要及縮圖串流可按下列命令核對，不需重建一樣的 ZIP 容器。

試驗用了 Node.js 22.22.1 和 Pillow 13.0.0。只有載入 DAVIS 原圖時才需要 Pillow。另行安裝到指定目錄時，可指定 `TFCD_PILLOW` 給 `tools/study.sh`。以下在已建置的 Linux 來源目錄執行，`T` 是空白輸出資料夾，`DATA` 是資料來源目錄。

```bash
export PYTHONPATH="$PWD/src${TFCD_PILLOW:+:$TFCD_PILLOW}"
node --experimental-default-type=module tools/check_tracker.mjs
for part in train val; do
  for n in 1 2; do
    python tools/vision_eval.py "$DATA/davis480.zip" "$part" "$T/$part-$n"
  done
  cmp "$T/$part-1/trace.json" "$T/$part-2/trace.json"
  cmp "$T/$part-1/report.json" "research/evidence/vision-$part.json"
done
for n in 1 2; do
  python tools/gesture_eval.py "$T/gestures-$n"
  python tools/retrace_eval.py "$T/gestures-$n" "$T/return-$n"
done
cmp "$T/gestures-1/frames.json" "$T/gestures-2/frames.json"
cmp "$T/return-1/report.json" "$T/return-2/report.json"
```

[封存的四份校驗值](vision-seal.json)會在開啟保留影片前核對。成本與座標檔可重做，時間會因主機而異。合成課程的原生探測重新抽樣，各世界位置、記憶版本及可行題數允許不同。重驗不用碰真實相機或網路。

### 九人的原始活動與缺測

將 [UCI 的內層 ZIP](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip) 命名為 `pamap2-uci.zip`。使用外層 ZIP 時，先取出其中原名 `PAMAP2_Dataset.zip`，不重新壓縮。程式先核對完整封存檔雜湊，再讀 Protocol。比例與計分見[九人研究](NATURAL.md)。未提供原始資料時，封存重算仍可檢查授課、時標、決策與統計，無法重新計算加速度特徵。

```bash
work=$(mktemp -d)
python tools/natural_source.py "$DATA/pamap2-uci.zip" --output "$work/pam-quality.json"
for i in 1 2; do
    python tools/natural_eval.py "$DATA/pamap2-uci.zip" --quality "$work/pam-quality.json" --output "$work/natural-$i"
done
cmp "$work/natural-1/natural.json" "$work/natural-2/natural.json"
```

完整封存重驗時，將 `natural-1/` 放在 `runs/` 同層並命名為 `natural/`。

接續上面的 `work`，用已凍結記憶看 Optional，並從逐秒投票重算四種通知。下例的 DSADS 投票和已教路徑使用隨附封存檔，`tools/study.sh` 會從原始資料重建這兩項。

```bash
for i in 1 2; do
    python tools/optional_eval.py "$DATA/pamap2-uci.zip" --memory "$work/natural-$i" --output "$work/optional-$i.json"
    python tools/notice_eval.py "$work/natural-$i/natural.json" "$work/pam-quality.json" "$work/optional-$i.json" \
        research/evidence/pulse.json research/evidence/watch.json --output "$work/notices-$i.json"
done
cmp "$work/optional-1.json" "$work/optional-2.json"
cmp "$work/notices-1.json" "$work/notices-2.json"
```

### 依實際時間重播感測與分段計時

這兩組需另行啟動。一般離線驗證只核對已經保存的紀錄。輸出目錄必須尚未存在。資料同上節的 `dsads-uci.zip`。請從建置完成的 TFCD 執行環境操作。兩個正式命令各自需要至少 12 小時 39 分 20 秒及 2 小時 22 分 25 秒。程式不更動電源或休眠設定。

```bash
T=$(mktemp -d)
python -u tools/paced_eval.py "$DATA/dsads-uci.zip" --pilot --archive "$T/accelerated"
python -u tools/paced_eval.py "$DATA/dsads-uci.zip" --archive "$T/paced" | tee "$T/paced.log"
python -u tools/staged_eval.py "$DATA/dsads-uci.zip" --pilot --archive "$T/stages-test"
python -u tools/staged_eval.py "$DATA/dsads-uci.zip" --archive "$T/stages" | tee "$T/stages.log"
```

以上命令可產生 Linux 的逐筆計時，自身不產生外層的 Windows 時戳。完整證據另存 Windows 端進度紀錄，格式為開頭 `START UTC毫秒 頻率`，每行 `已過計數 UTC毫秒 程序輸出`，結尾 `END 已過計數 UTC毫秒 回傳碼`。Linux 程序輸出另用 `starting` 及 `finished` 兩行包圍，保留中間原始輸出。已封存的原始計時可用以下命令重算。將 `RAW` 設為「實驗證據」的 Linux 路徑。

```bash
python tools/pace_clock.py "$RAW/paced" --output "$T/clock.json"
python tools/staged_clock.py "$RAW/staged/run-full01" --output "$T/staged-clock.json"
```

### 增量距離表的時間線重跑

沿用上面兩份時間線與品質檔。每次從原始壓縮檔、空白記憶和其他人示範重新執行。保留所有五種條件。目錄 `delta/run-1` 和 `delta/run-2` 放在封存根目錄，與 `runs` 平行。

```bash
for i in 1 2; do
    python tools/delta_eval.py "$DATA/pamap2-uci.zip" --quality "$work/pam-quality.json" \
        --reference "$work/natural-$i/natural.json" --archive "$work/delta-$i"
done
cmp "$work/delta-1/delta.json" "$work/delta-2/delta.json"
```

### 發現未教動作與熟悉度

承接上面的 `work`、`DATA` 和按人分開的時間線。測試使用兩個不同的資料集。DSADS 的動作片段是從原檔準備，PAMAP2 的逐秒判斷需要前面的完整、增量及 Optional 實驗。

```bash
for i in 1 2; do
    python tools/discover_eval.py "$DATA/dsads-uci.zip" --archive "$work/discover-$i"
    base=("$DATA/pamap2-uci.zip" --training "$work/natural-$i/natural.json"
          --quality "$work/pam-quality.json" --encoded "$work/delta-$i/delta.json"
          --notices "$work/notices-$i.json" --optional "$work/optional-$i.json")
    python tools/familiar_eval.py "${base[@]}" --archive "$work/familiar-$i"
    python tools/familiar_eval.py "${base[@]}" --archive "$work/short-$i" --compare-five "$work/familiar-$i/familiar.json"
done
cmp "$work/discover-1/discover.json" "$work/discover-2/discover.json"
cmp "$work/familiar-1/familiar.json" "$work/familiar-2/familiar.json"
cmp "$work/short-1/familiar.json" "$work/short-2/familiar.json"
```

封存根目錄下 `discover`、`familiar`、`short` 內分別以 `run-1`、`run-2` 作為兩輪目錄名稱。

### 分區回饋與手勢

[試驗條件](MESH_PROTOCOL.md)和[原生程式](../native/mesh.c)獨立於即時 S1。完整重跑腳本已包含這一項。要獨立複驗，使用以下指令，第二輪選另一個輸出檔名。

```bash
bash tools/compile.sh
python tools/check_mesh.py
python tools/mesh_eval.py "$DATA/strokes.zip" --core 2 --output "$D/mesh.json"
bash tools/mesh_audit.sh
```

最後一行另外需要支援 AddressSanitizer 和 UndefinedBehaviorSanitizer 的 GCC。兩個檢查器用於 C 分區程式，既有 Rust 啟動函式不在其插樁範圍內。原始碼包不含共用函式庫。建置後保留 `libtfcd_mesh.so` 和 `libtfcd_s1.so` 在同一目錄，另以 `bin/mesh.sha256` 核對。既有控制器二進位清單不含研究用分區程式。

### 實測的物理量

從[出處](SOURCES.md)下載四份資料，保留原始檔名及壓縮位元組。另裝研究用 SciPy 1.17.0（只取用 MAT 解析器）。以下指令在 Linux、原始碼目錄、已啟用 Python 環境中執行。前兩份足夠重建第一輪。第二輪須備齊四份。重新訓練不會修改套件內的紀錄。

| 檔案 | SHA-256 |
|---|---|
| CascadedTanksFiles.zip | `eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51` |
| EMPS.zip | `f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59` |
| SilverboxFiles.zip | `2398dda503ac4c30f46c7a1ba09d8a8864d001cc71bbeb59f207a054cc592d8c` |
| WienerHammerBenchMark.mat | `096e6128687efb664d146d28fc17db4c5a94f247c4b3a2e451319be1efb25ae2` |

```bash
T=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src"
python tools/dynamics_eval.py "$DATA" --output "$T/dynamics.json"
python tools/trust_eval.py "$DATA" --output "$T/trust.json"
```

### 回到過去的情境

先跑單一感測，再讓兩組感測共用一份原生狀態。每次關閉原生日誌再重新開啟，核對記憶與回訪時實際要求的訊號。第二輪會逐次核對第一輪的 152 份原生快照摘要。全程不開啟主機的感測裝置。

```bash
T=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src"
python tools/recall_eval.py "$DATA/dsads-uci.zip" --output "$T/recall.json"
python tools/second_eval.py "$DATA/dsads-uci.zip" --prior "$T/recall.json" --output "$T/second-look.json"
python tools/inquiry_eval.py "$DATA/dsads-uci.zip" --prior "$T/second-look.json" --archive "$T/inquiry" --output "$T/inquiry.json"
cmp research/evidence/recall.json "$T/recall.json"
cmp research/evidence/second-look.json "$T/second-look.json"
cmp research/evidence/inquiry.json "$T/inquiry.json"
```

### 讓新示範和舊記憶競爭

`tfcd-evolve` 會從分組標註的三軸資料產生候選，用未參與擬合的組別挑選容量。第一次建立模型後，還要和現有版本及舊示範比較才會更新。對照[候選](DORMANT_PROTOCOL.md)和[換版](LINEAGE_PROTOCOL.md)條件。這個指令不替換 `tfcd-sense` 的預設模型，不控制硬體。

下例使用同一份 UCI HAR 壓縮檔。每次在空白資料夾開始。第一批 8 人示範、2 人驗證，第二批 8 人示範、3 人驗證。最後從官方測試資料的六類各取第一段。兩次教學後的交易檔已與分批實驗逐位元組核對。這六段依序預期步行、上樓、下樓、坐姿、站姿、躺姿，第四段實際判成站姿。這個例子不是完整測試集的正確率。

```bash
D=$(mktemp -d)
tfcd-evolve "$D/brain" classes --profile waist
python examples/evolve_recordings.py "$DATA/har.zip" first | tfcd-evolve "$D/brain" teach --profile waist
python examples/evolve_recordings.py "$DATA/har.zip" next | tfcd-evolve "$D/brain" teach --profile waist
tfcd-evolve "$D/brain" status --profile waist
python examples/evolve_recordings.py "$DATA/har.zip" stream | tfcd-evolve "$D/brain" observe --profile waist
```

* 自有資料按行輸入 UTF-8 JSON。教學的每行含 `use`（`fit` 或 `review`）、`group`（0 至 2³²−1 的來源代號）、`label`（`classes` 列出的值）和 `g`（128 列三軸加速度，單位 g）。每種用途都要有所有類別，教與驗使用不同來源編號，後續不得對調。每行上限 32,768 字元，每組最多 24,000 段。不必輸入真實姓名，模型、整數來源和摘要保存在未加密的本機目錄。
* 觀察時每行只讀 `stamp_ns`（嚴格遞增的整數納秒）和 `g`（一筆三軸）。腰部 `waist` 與褲袋 `pocket` 採 50 Hz，手錶 `watch` 採 20 Hz。偏離名義週期超過四分之一會重新集滿 128 筆。視窗不重疊。更新程序持有寫入鎖時使用先前已核對的版本並標示 `writer_busy`。釋放後於下一個完整視窗讀取。跳過未讀版本時明示 `skipped`。
* `learning.accepted` 為 false 表示候選未替換舊版。只有 `rewind` 為 true 且確定要回退時，才執行 `tfcd-evolve "$D/brain" rewind --profile waist`。它會提交新一代，還原上一份模型和教學、驗證記憶，保留已用過的來源分工，不能再次回退。第一批的標籤本身仍需信任，沒有先前的獨立記憶可以把關。

### 按批喚醒背景

[並行實驗](WAKE.md)和[手機順序對照](HISTORY.md)。兩個工作者需不同且可用的邏輯 CPU，以下與原試驗相同。使用空輸出目錄。首三組也可由 `TFCD_WAKE_CORES="2 4" bash tools/study.sh "$D/run" "$DATA"` 啟用。手機順序對照會在有 HAR 的預設研究流程中執行。

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
T=$(mktemp -d)
for name in pilot founders har; do
    extra=()
    if [[ $name == har ]]; then extra+=(--har "$DATA/har.zip"); fi
    python tools/wake_trials.py "$name" "$T/$name" --cores 2 4 "${extra[@]}"
    python tools/wake_eval.py "$T/$name"
done
python tools/history_eval.py "$DATA/har.zip" "$T/history"
```

最後一項預設和隨附的首個逐筆通知窗核對動作雜湊。其他時序的輸出可能受本地退回影響。可自行加入 `--wake "$T/har/report.json"` 檢查新測量是否也和固定邏輯時間相符。

### 快照什麼時候過期

[旁路規則](AGE_PROTOCOL.md)和[逐組結果](AGE.md)。先依第 1 節建置，在套件來源根目錄執行。第二組真實節拍共十窗，約 246 秒。做完整研究時 `TFCD_PACED_AGE=1` 也會加入第二組。兩種時鐘分開封存。

```bash
export PYTHONPATH="$PWD/src"
T=$(mktemp -d)
python tools/check_age.py
bash tools/check_age.sh
python tools/age_trials.py "$T/logical"
python tools/age_eval.py "$T/logical"
python tools/age_trials.py "$T/paced" --paced
python tools/age_eval.py "$T/paced"
```

每個目錄的 `setup.json` 在取得分數前寫下來源、版本和欄位。`trace.json` 含逐窗實際計時與雜湊。每個 bin 檔為 13,600 列，各 33 個小端序 64 位字，`margin`、`bound`、`blind`、`residual` 是浮點，其他為無號整數。讀取型別見 [age_trials.py](../tools/age_trials.py)。程式不改動原決策，重做真實時間會有新的延遲。

### 確認後還要等多久

在安裝環境執行 `python tools/check_duration.py`。使用 `TFCD_TIMING=1` 啟動上述穿戴資料重驗時，會連同延長記憶及串流自主練習組一起跑。已有分段輸入及[自主練習重播](AGENT_PROTOCOL.md)時，可在 runtime 目錄單獨進行下列檢驗。`input` 指向有 `input.json` 及十九份 xz 紀錄的資料夾。`agent` 需包含 `report.json`、`practice/` 及其子目錄。

```bash
dest=$(mktemp -d)
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/listen_example.py "$input/m1.xz"
for i in 1 2; do
    python tools/timing_eval.py "$input" "$dest/timing-$i"
done
diff -qr "$dest/timing-1" "$dest/timing-2"
python tools/timing_stream.py "$input" "$dest/timing-live" "$agent" "$dest/timing-1/report.json"
```

每段的預測紀錄按 `<QQ?BBBQ40H` 儲存，依次是段內第幾格確認、觀察長度、是否觀察到改變、目前與先前兩個狀態、上一個完整間隔，接五種方法各八個機率整數。前兩個狀態沒有資料時用 8。家庭用電取封裝的逐分鐘三路活動資料，只算一次冷啟動，兩次完整試驗都保留。詳見[方案](TIMING_PROTOCOL.md)。可另跑 `pytest -q tests/test_inlet.py tests/test_timing.py tests/test_stream_transfer.py`。

## 4　物理資格和拒算

下列範例用前景 2、背景 3。以實體拓撲選擇同封裝的不同實體核心，實際的背景 S2 維持一般排程。各次使用新的輸出路徑。先看預檢的 `blockers`，通過才執行相同設定上的正式測量。WSL 仍允許軟體壓測與明確標示的普通排程診斷。

```bash
tfcd_sw_certify --core 2 --background 3 --output "$D/sw"
tfcd-soak --diagnostic 60000 --core 2 --background 3 --output "$D/diagnostic"
tfcd_hw_certify --preflight --core 2 --background 3 --priority 90 --output "$D/hw-check"
tfcd-soak --preflight --core 2 --background 3 --output "$D/soak-check"
```

```bash
# 只供已備妥的實體機，各項需獨立執行，不能同時搶同一核心。
tfcd_hw_certify --run --core 2 --background 3 --priority 90 --period-us 1000 --deadline-us 1000 --pairs 2 --output "$D/abba"
tfcd-soak --thermal --temperature "$TEMP_SENSOR" --core 2 --background 3 --output "$D/thermal"
tfcd-soak --run --core 2 --background 3 --output "$D/day"
```

`TEMP_SENSOR` 為實機 CPU 封裝 hwmon 溫度檔，毫攝氏度。熱穩定跑 28,800,000 步，正式長跑為 86,400,000 步。只用單一創始者重複串流檢查持續運行，多創始者的 ABBA 另做。若中止需保留該次收據，不能把幾段相加。OS 空載 timerlat 尚需在合格物理平台另外取得完整 24 h 原始證據。

### 等效感測工作量的電表試驗

```bash
python tools/sensor_energy.py --preflight --core 2 --output "$D/sensor-check.json"
python tools/sensor_energy.py --run "$DATA/motion.zip" --core 2 --output "$D/sensor-abba.json"
python tools/sensor_energy.py --replay "$D/sensor-abba.json"
```

這一組只比較相同褲袋分類工作的批次處理。次序為 NumPy、原生、原生、NumPy。每窗 8 × 7,369 筆，核對完整輸出指紋。計入固定頻率的同執行緒電表讀取開銷，計算能量上下界、每筆焦耳及平均瓦數。只支援實機封裝累計 RAPL 或另傳 `--external` 與正確 `--modulus-uj` 的累計 hwmon 微焦耳讀值。功率上限、儀表延遲、量化精度及重置排除均需獨立確認。這項即使通過也不表示全系統節能或 G3b 通過。

### 回應時間上界

`python tools/rta_eval.py --input "$D/bounds.json" --output "$D/bound.json"`。未給輸入或證據不符時回傳 2 並記錄拒算。使用 [dy-wcet 固定版](https://github.com/DYResearch/dy-wcet/tree/8bb83ad7699e95a092bb6ed86f3b094ffab40cee)。輸入 JSON 的 `schema` 須為 `tfcd.rta.v1`。四個物件均要有相對於輸入檔的 `file`、`sha256`、非空的 `basis` 和不低於 1000 的整數 `safety_permille`。

| 物件 | 另需提供 |
|---|---|
| core | file 指向本版正式 ABBA 的 certificate.json，從逐筆軌跡核對後取最大核心延遲。 |
| release | `ns` 為 timerlat 上界，`duration_s` 至少 86,400，原值不得超過 200,000 ns。 |
| irq | `ns` 為聚合中斷成本，`aggregate` 必須為 true。另填 `min_gap_ns` 和 `jitter_ns`。 |
| bus | `ns` 是一次工作承受的匯流排、快取和 DMA 阻塞總額，`per_job_total` 必須為 true。 |

成本及抖動向上取微秒，最小間距向下取微秒。除 core 外的三份原始證據由操作者審核、填入保守值，程式檢查雜湊與邊界，不會理解任意量測檔的內容。結果只在輸入假設成立時有效，沒有從機器碼證明 WCET。

## 5　Windows 封裝電能補測

只在已經有 EMI v2 封裝通道的 Windows、連接交流電、且 WSL 已用同一份來源建置出工作程序的環境才可嘗試。這台機器的 Ubuntu、資料、二進位檔及 [Windows 主機方案](HOST_PROTOCOL.md) 已分開準備。不能與其他試驗並行。不要改驅動或停用系統保護。先看[時鐘補測](HOST_CLOCK.md)。

在 Windows PowerShell 到 `tfcd-runtime` 後執行下列指令。每個工作量單獨取新檔名。程式拒絕覆蓋輸出。控制器完整試驗會在兩個重負載窗後分別停下來逐筆重播，重播時間在讀表窗之外。

```powershell
foreach ($mode in @('control','sensor','sensor-paced','pen')) {
    $id = 'emi-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 tools/host_energy.py $mode --output "$id.json" --worker wsl.exe --distribution Ubuntu --cd /home/lee --exec /bin/bash /home/lee/tfcd-work/host-worker.sh $id
    if ($LASTEXITCODE -ne 0) { throw "EMI $id failed" }
}
```

換環境時需建立同用途的工作程序。它依次接收目錄名稱與測試模式，在 Linux 執行 `python tools/host_trial.py --cache "$DATA" --output "$WORK/$1" "$2"`。標準輸出專供控制訊息，載入模型後才會通知 Windows 開始。輸入檔與軟體版本需和本次相同。工作目錄為執行環境原始碼根目錄，`PYTHONPATH` 指向其 `src`。硬體、背景程式與散熱條件均會影響讀值。

```bash
# Linux 已建置的來源樹，核對收錄的五份紀錄及所有樣本。
python tools/host_replay.py
# 用 Windows 產生的指定紀錄代替。只有控制器另有原始軌跡。
python tools/host_replay.py --one "$FILE"
python tools/host_replay.py --one "$CONTROL_FILE" --archive "$WORK/$ID"
```

### 前景與背景通知間隔

在 Windows 從本目錄使用與 WSL 相同的檔案。工作程序使用已編譯的原生控制器。兩種模式各放入八窗，含 20 個創始模型。目錄需為新路徑。[設定與限制](WAKE_PROTOCOL.md)和[逐筆核對](WAKE.md)有工作量及時鐘說明。

```powershell
$work = '/home/lee/tfcd-work'
foreach ($mode in @('fast','slow')) {
    $id = 'wake-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/wake_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u tools/wake_energy.py worker "$work/$id"
    if ($LASTEXITCODE -ne 0) { throw "Wake $mode failed" }
}
```

取得原始紀錄時的 `tools/age_trials.py` 含一個長欄位表。既有兩組試驗已封存檔案摘要。`tools/check.sh` 對該檔核對原始 SHA-256 及 Ruff 靜態檢查，免除自動換行格式檢查。改動任何位元組都需要一併處理證據版本。

### 視覺追蹤的封裝電表試驗

先用上節的保留組輸出，在 WSL 執行 `python tools/vision_energy.py prepare "$DATA/davis480.zip" "$T/val-1" /home/lee/tfcd-work/vision-power.bin`，只在新的目標路徑建立本機影像暫存，不要發佈它。Node.js 需支援 `process.threadCpuUsage`。Windows 和 WSL 兩邊的來源必須一致，並保留[同一份輸入校驗](evidence/vision-power-input.json)。在 Windows PowerShell 執行下列[八窗配對試驗](VISION_ENERGY_PROTOCOL.md)。

```powershell
$work = '/home/lee/tfcd-work'
foreach ($mode in @('batch','pace')) {
    $id = 'vision-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/vision_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u tools/vision_energy.py worker "$work/vision-power.bin"
    if ($LASTEXITCODE -ne 0) { throw "EMI $id failed" }
}
```

### 補給選擇與更新的封裝電表試驗

[棲地工作量](HABITAT_ENERGY_PROTOCOL.md)和[時鐘處理](PAIRED_CLOCK.md)記錄測量界線與第一組失敗原因。工作目錄為 Windows 的 tfcd-runtime。Ubuntu 的 live 副本與 Windows 端必須有相同來源和換行，副本已有建置成果及隨附實驗檔。每一種節奏運行四個完整窗、四個主動窗。保留量測時的 `.partial` 和最終 `.json`，不得以重跑覆寫先前資料。

```powershell
$work = '/home/lee/tfcd-work'
foreach ($mode in @('batch','pace')) {
    $id = 'habitat-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/habitat_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u tools/habitat_energy.py worker
    if ($LASTEXITCODE -ne 0) { throw "Habitat $id failed" }
}
```

### 增量建表與整段感測的封裝電表試驗

依照[增量計時範圍](DELTA_ENERGY_PROTOCOL.md)，先反覆建表，再從九人的 ZIP 跑完整處理。準備工作比前面的補給試驗多一個 `$work/pamap2-uci.zip`。第一個輸入仍是同一檔案，用於檢查實驗身分。兩種負載皆以最高可得速率執行。

```powershell
$work = '/home/lee/tfcd-work'
foreach ($mode in @('table','stream')) {
    $id = 'delta-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/delta_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u tools/delta_energy.py worker "$work/pamap2-uci.zip"
    if ($LASTEXITCODE -ne 0) { throw "Delta $id failed" }
}
```

### 一秒分類的能量試驗

[本項](PULSE_ENERGY_PROTOCOL.md)另設條件，保留了 25 Hz 背景實驗。請記錄其他工作。下面以 Linux 有已建置的 `live/`、環境 `env/`、公開的 DSADS 和新建的 `pulse-1/`（上節的 `$T/pulse`）為例。請依實際位置更新 `$work`。這個量測每次都會使用當前裝置電表，與離線核對封存結果不同。

```powershell
$work = '/home/lee/tfcd-work'
foreach ($mode in @('batch','pace')) {
    $id = 'pulse-' + $mode + '-' + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/pulse_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u tools/pulse_energy.py worker "$work/dsads-uci.zip" "$work/pulse-1"
    if ($LASTEXITCODE -ne 0) { throw "Pulse $id failed" }
}
```

`--archive` 應指向內含 0 至 3 號子目錄的路徑。彙整分母、輸出指紋、時鐘與品質規則都會重算。舊組保留原先的 CLOCK_MONOTONIC 比較，不能把它當成合格補測。獨立的 Linux 實體機資格維持第 4 節規則。

### 自學工坊、動作詞與三位元收件

[工坊](COURSE_ENERGY_PROTOCOL.md)使用全新的 Linux 目錄，程式會在各窗完成後另存工作紀錄。[動作詞](GLIMPSE_ENERGY_PROTOCOL.md)需要已核對的第一輪 `glimpse` 逐秒紀錄和 `research/evidence/glimpse-1.json`。[三個活動位元](CUTOFF_ENERGY_PROTOCOL.md)需要與 `listen_source.py` 一致的輸入目錄。此處沿用這台電腦當初的 Linux 路徑。更換環境請調整前三行及 Python 位置。Windows 及 Linux 來源、原生位元組及實驗輸入都要先固定。每一輪輸出都用新名稱。

```powershell
$work='/home/lee/tfcd-work'
$glimpse="$work/glimpse-study-1"
$inputFolder="$work/listen-data-01"
function Invoke-TfcdEnergyWindow {
    param([string]$Kind,[string]$Mode,[string]$Data)
    $file="tools/${Kind}_energy.py"
    $id="$Kind-$Mode-" + [guid]::NewGuid().ToString('N')
    if ($Kind -eq 'course') { $Data="$work/$id" }
    py -3.12 -X utf8 -u $file measure $Mode "$id.json" wsl.exe --distribution Ubuntu --cd "$work/live" --exec /usr/bin/env "PYTHONPATH=$work/live/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$work/env/bin/python" -u $file worker $Data
    if ($LASTEXITCODE -ne 0) { throw "Stopped $id" }
}
foreach ($mode in 'batch','pace') { Invoke-TfcdEnergyWindow course $mode '' }
foreach ($mode in 'batch','bounds','pace') { Invoke-TfcdEnergyWindow glimpse $mode $glimpse }
foreach ($mode in 'batch','sums','pace') { Invoke-TfcdEnergyWindow cutoff $mode $inputFolder }
```

保留 `.partial`、`.json` 和工坊各目錄。內附的[重算程式](../tools/recheck.py)會比對每窗原始取樣、品質條件和輸出。含封存路徑時還要重播工坊任務及兩種感測輸入。新做的量測有獨立的排程和電表紀錄，不能配回原本的計量窗。

### 收件、存檔和自主研習的封裝電量

[七組測量](AGENT_ENERGY_PROTOCOL.md)使用同一個 Windows 主機和 Linux 建置，事先用 `bash tools/compile.sh` 完成原生程式。主機的量測檔案和 WSL 的工作目錄都需要用新名稱。請將 `$d` 指向 WSL 的測試原始碼。此處 `$w/listen-data-01` 為已核對的 `$R/input`。

```powershell
$w='/home/lee/tfcd-work'
$d="$w/live"
foreach ($mode in 'input','conversion','loop','save','learn','clock','fifo') {
    $id="agent-$mode-" + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/agent_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd $d --exec /usr/bin/env "PYTHONPATH=$d/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$w/env/bin/python" -u tools/agent_energy.py worker "$w/listen-data-01" "$w/$id"
    if ($LASTEXITCODE -ne 0) { throw "Stopped $id" }
}
```

另存每組的 `.partial`、`.json` 和同名工作資料夾。後五組每窗均有 `state.bin` 及壓縮的 `raw.xz` 回覆。前兩組不寫記憶，按封存的量化輸入重算。時鐘和能源拒收條件見[既有方法](PAIRED_CLOCK.md)。

### 用同一種文字格式收件與分段等待

[十進位解碼](DECIMAL_PROTOCOL.md)和[原速喚醒](PACING_PROTOCOL.md)各自另取八窗。沿用前節的 Windows Python 3.12、WSL2、Linux 端編譯與資料準備。命令在來源根目錄的 PowerShell 執行。兩端的來源必須相符，量測不會變更電源和時鐘。此處 `$w/env` 是備有 NumPy 的 WSL 來賓虛擬環境。若要比對電表原始封存，保留對應主機記錄，不能用新量的數字替換。

```powershell
$w='/home/lee/tfcd-work'
$d="$w/live"
foreach ($mode in 'direct','convert','mixed','reordered') {
    $id="decimal-$mode-" + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/decimal_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd $d --exec /usr/bin/env "PYTHONPATH=$d/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$w/env/bin/python" -u tools/decimal_energy.py worker "$w/listen-data-01"
    if ($LASTEXITCODE -ne 0) { throw "Stopped $id" }
}
foreach ($mode in 'wake','cadence') {
    $id="pacing-$mode-" + [guid]::NewGuid().ToString('N')
    py -3.12 -X utf8 -u tools/pacing_energy.py measure $mode "$id.json" wsl.exe --distribution Ubuntu --cd $d --exec /usr/bin/env "PYTHONPATH=$d/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 "$w/env/bin/python" -u tools/pacing_energy.py worker "$w/listen-data-01" "$w/$id"
    if ($LASTEXITCODE -ne 0) { throw "Stopped $id" }
}
```

第二項另保留 WSL 的八個編號目錄。每窗 `wait.json` 依序包含最後一筆的序號、遲到奈秒與多次休眠的紀錄。每次休眠是開始前距預定時刻尚差的 RAW 奈秒、請求等待奈秒、實際 RAW 差、校時時鐘差。時間必須對得上下一筆剩餘或最後的遲到。兩組分別有[重算解碼](../tools/decimal_energy.py)與[重算等待](../tools/pacing_energy.py)。

在 Linux 另跑以下局部測試，不會讀取 Windows 電表。

```bash
bash tools/compile.sh
bash tools/check_decimal.sh
pytest -q tests/test_decimal_input.py tests/test_inlet.py tests/test_monitor.py tests/test_pacing.py
python tools/check_decimal.py --output "$dest/decimal-formal.json"
python tools/check_pacing.py --output "$dest/pacing-formal.json"
```

最後兩行另需前文所列的 Lean。要從標準輸入一面接收一面看已存的學習狀態，請看[管線示範](INLET.md)和[資料送出程式](../examples/pipe_motion.py)。

### JSONL 欄位順序與送件

先完成[固定欄序](DECIMAL.md)、[任意欄序](ORDER.md)和[送件時鐘](PACING.md)所需的同一套穿戴輸入。快速檢查用下列命令。

```bash
bash tools/compile.sh
bash tools/check_order.sh
pytest -q tests/test_field_order.py tests/test_decimal_input.py tests/test_inlet.py tests/test_monitor.py tests/test_pacing.py
```

要在相同 Windows EMI 與 WSL2 條件下量測，沿用上文的電表程序與 CPU 2。將計量腳本兩端都替換為 `tools/pacing_energy.py`，組別依次為 `wake cadence`。worker 參數為穿戴資料 input 的 Linux 路徑和每組全新的輸出目錄。量測 `tools/order_energy.py` 時四組依次用 `ordered swapped permute fallback`。該 worker 只需要 input 目錄。組別由 measure 自行補到 worker 最後。每組都需要新的 JSON 位置與不存在的同名 .partial。兩項試驗不能同時使用同一量測環境。

### 選用的 M4 重播

需要可執行 `qemu-system-arm` 的 Linux、`readelf` 與已有 `thumbv7em-none-eabi` 標準元件的 Rust 1.95，另完成本專案的一般編譯。重建兩次並核對資料可用[同一份腳本](../tools/replay_m4.sh)。不需系統服務，也不會接觸實體板。

```bash
bash tools/replay_m4.sh
```

## 相同空間的事件保留

[逐頁選擇](PAGES.md)的重做已整合到 `TFCD_TIMING=1` 的研究流程，接在逐筆時間預測的完整重播之後。使用 [tools/pages_eval.py](../tools/pages_eval.py) 啟動各自的本機接收與學習程序，另以早期四分之一、最近四分之一和全部歷史查詢。每個格式從空目錄開始兩次，再按目錄比較。頁內壓縮使用 Python 3.12 的內建 zlib，其他 zlib 實作或版本可能影響 DEFLATE 位元組及格式選擇。

`python tools/check_pages.py` 核對 Lean 命題與具體案例。兩種處理的重播資料在原始紀錄的 `scout/listen/pages-compact-1` 至 `pages-compact-2`、`pages-deflate-1` 至 `pages-deflate-2`。深度核對會用每種格式第一輪的原始接收紀錄與對照檔重建，再核對第二份紀錄和每段的摘要。

## 連續未辨識的 JSONL

用 `pytest -q tests/test_dispatch.py tests/test_field_order.py tests/test_inlet.py tests/test_monitor.py` 檢查[連續失敗後略過重試](DISPATCH.md)。量測方式沿用任意欄序，主機與來賓都改為 [dispatch_energy.py](../tools/dispatch_energy.py)，組別依序為 `decimal regular bursts direct`。保留量測原始值，同一個目的地不能重用。

## 感測端、主機與即時回覆

[分批接收](EDGE.md)和[分頁記憶](PAGES.md)同用 `TFCD_TIMING=1` 的重播。加入 `TFCD_EDGE_CLOCK=1` 會另執行[原速試驗](EDGE_CLOCK.md)的八十秒短例、不等待全量和原速全量。全量至少要 53,032 秒，外加啟動、重播和稽核時間。這幾項無需接上實機。使用前文的 Linux 版本和編譯環境，快速驗證可以執行以下步驟。

```bash
bash tools/compile.sh
bash tools/check_edge.sh
pytest -q tests/test_edge.py tests/test_edge_clock.py tests/test_pages.py
python tools/check_edge.py
python examples/try_edge.py
```

[主機電量](EDGE_ENERGY.md)使用同一個 Windows EMI 電表程序，但主機和來賓程式都換成 [wire_energy.py](../tools/wire_energy.py)，依序為 `host local seconds frames`。worker 在組名前需要穿戴輸入目錄與每組新的計時輸出目錄，與分段等待相同。後兩組各需至少 16 分鐘。每組量測獨立，避免和其他密集重播同時進行。 第一次的 `seconds` 計量失效後，保留各窗，[預先約定](EDGE_REPEAT.md)再完整執行 `seconds frames` 各一組，不拼接舊窗口。另用 `python tools/edge_clock_tables.py research/evidence` 依現有證據計算各人延遲表。

## 單獨重播物件指令

在前文的 Linux Python 環境與專案根目錄，以 `bash tools/replay_scenes.sh --fetch` 下載鎖定版本、核對摘要並新建重播目錄。已有先前的來源檔時，用 `bash tools/replay_scenes.sh "$data/grounded/source"`，不要求其他研究的輸入。可再給一個不存在的輸出路徑。個別階段的日誌在該次的 `logs` 下。

包含開發集、正式集、換碼、獨立屬性輸入重播、教室練習卡驗證與兩次選課。跨感測器記憶的部分另需要對應的記憶輸入，見 [重播結果與限制](MEMORY_SCENE.md)。各分組的分母見 [原始表](GROUNDED_TABLES.md)。

## 逐秒摘要的主機電量

量測[逐秒摘要](BRIEF_ENERGY.md)使用前文同一套環境，主機和 worker 改用 [brief_energy.py](../tools/brief_energy.py)，依序為 `host local seconds batch`。原速每組八窗各 120 秒。只有 `local` 的 B 端計入原生轉換與管線。以 `python tools/receiver_tables.py research/evidence brief` 從封存記錄重建[電量明細](BRIEF_ENERGY_TABLES.md)。該指令無需 Windows 電表。

## 只用局部視野學先後

[離線教室](CLASSROOM.md)不需要安裝模擬器。要重跑[外部試走](DOORS.md)，使用 Linux x86_64、Python 3.12、NumPy 2.5.5、typing_extensions 4.16.0。在本專案根目錄執行 `bash tools/replay_doors.sh --fetch`。它只在新建資料夾下載及安裝[鎖定檔案](../tools/doors-requirements.txt)，逐一跑開發、正式、換碼和逐步回讀，不啟用視窗。已有安裝檔可以改用 `bash tools/replay_doors.sh "$data/doors/wheels"`，第二參數可指定不存在的輸出目錄。整組研究的 `TFCD_DOORS=1` 也只讀該快取。用 `python tools/door_tables.py research/evidence` 重建[表格](DOORS_TABLES.md)，不需要模擬器。以本機封存的觀察重新試走時可核對動作和更新，但紀錄只包含曾走過的路徑。

## 連續改變與恢復

在獨立試走的命令前加入 `TFCD_CHANGE=1`，例如 `TFCD_CHANGE=1 bash tools/replay_doors.sh --fetch`。已有上一步的輸出，可在該輸出目錄指定為 `target` 後另用 `bash tools/replay_changes.sh "$target/packages" "$target/change"`，最後的目錄必須不存在。新一輪的分組和[方法說明](DOOR_CHANGE.md)對應。重製表格執行 `python tools/door_change_tables.py research/evidence`。本機的整段記錄另存於 `實驗證據/shift`。

不需要外部套件的小型示範用 `python examples/try_sequence.py`。它建立暫時練習簿，在本機生成房間，由成敗學語序。再選取物件示範、關閉重開、做 24 題凍結試走與兩次事件排序，不修改既有使用者的記憶。

## 串列埠上的逐秒前端

依[虛擬 M4](EDGE_M4.md)的工具鏈，在 Linux 專案根目錄準備同一套 Rust 編譯器及 `thumbv7em-none-eabi` 標準元件、`readelf` 和 `qemu-system-arm`。先執行原生建置 `bash tools/compile.sh`。已建置的環境可以單獨用 `bash tools/replay_serial.sh` 從兩個空目錄製作韌體，交叉比對執行檔及主機回覆。輸入是隨包提供的一段範例。命令自行選用暫存目錄，輸出位置在第一行。這套程序不燒錄硬體。

另在前文包含穿戴與家庭用電資料的 `bash tools/study.sh "$data" "$out"` 前面加上 `TFCD_TIMING=1 TFCD_SERIAL_CLOCK=1`，會從輸入檔建立分頁記憶和逐秒比較組，再做原速短例、不等待全量、原速全量三次。最後一項只算排程就需 53,032 秒。保留所有原始輸出及診斷值。用 `python tools/serial_tables.py research/evidence` 依已有紀錄產生[分段延遲表](SERIAL_TABLES.md)。本機隨附的原始檔在 `實驗證據/scout/listen/serial-m4-1`、`serial-m4-2` 和 `serial-clock-*`。見[可查證的項目及邊界](SERIAL.md)。

## 連接物件、時間與語序

在同一輪重播啟用 `TFCD_DOORS=1 TFCD_TIMING=1`，輸入目錄同時提供前述物件指令、門房套件、兩份穿戴與用電資料，程序會在指物測試後自動執行[細部間隔試驗](DETAIL.md)。已取得資料時，單獨用 `bash tools/replay_detail.sh "$out/grounded" "$out/listen" "$out/doors/doors-full-1" "$out/detail-again"`。前兩個位置分別包含物件指令的 `dev`、兩份 `pages-compact-1` 和 `pages-compact-2`。第三個位置包含 `active-00` 第 32 回合的快照與詞表。最後一個位置必須還不存在。

用 `pytest -q tests/test_detail.py tests/test_memory_scene.py` 檢查間隔、缺少參照、校準和查閱界線。用 `python tools/detail_tables.py research/evidence` 重建表格。兩份結果和封存版本在本機 `實驗證據/grounded`。完整核對會從三個來源重新執行兩次佈局，逐欄核對。

## 封存後重排一處原始碼

開門評分程式的 `counts` 欄位清單原為單行，改成格式化工具要求的多行。比對 Python 解析樹相同。依照原本的程序重做開門與改變詞義各兩種分組和兩種編碼。除了該檔的雜湊，八份報告逐欄相同，所有歷程和快照也逐位元組相同。原始測量的程式、報告及日誌在本機 `實驗證據/doors/before-format` 和 `實驗證據/shift/before-format`。原封存的版本保留原始碼，與目前工作樹有這一處格式差異。

## 用兩次經驗推測新的環境

已有門房依賴套件時，在上面試走產生的目錄以 `bash tools/replay_successor.sh "$target/packages" "$target/successor"` 從空白重跑。也可以用 `TFCD_SUCCESSOR=1 bash tools/replay_doors.sh --fetch` 在新目錄取得鎖定的套件後連續執行。前者離線，後者需要網路。這兩條方法都會從頭跑開發與正式兩組的兩種編碼，依照保存觀察重播，並和已封存的四份 JSON 比對。

另以 `python tools/check_successor.py` 執行 Lean 和小型標量核對，`pytest -q tests/test_successor.py` 測錯報、選擇與恢復。用 `python tools/successor_tables.py research/evidence` 產生[逐套成績](SUCCESSOR_TABLES.md)。原觀察、動作與快照保存在本機 `實驗證據/successor`。採用條件與反例請見[推算變化](SUCCESSOR.md)。

## 依問題決定補學的範例

在已編譯的工作樹執行 `python examples/try_journey.py`。會在自己的暫存目錄使用原生穿戴輸入、保存和重開，逐行印出缺少判斷、補學的成本、回查順序和第一次用推算決定行動的時間。執行 `pytest -q tests/test_journey.py` 驗證八組提問、回報錯誤、練習次數、重開、資料損壞與舊版本請求。參考[互動步驟與限制](JOURNEY.md)。

## 核對先後順序是否過期

執行 `python examples/try_review.py` 重現第 32 回合答錯、另試八回、重開後沿用以及第 33 回合重查。用 `pytest -q tests/test_reconfirm.py tests/test_door_review.py tests/test_reconfirm_transfer.py` 和 `python tools/check_reconfirm.py` 測候選更新、錯報、失效、存檔和形式化條件。合併檢查已收在 `bash tools/verify.sh`。

- 已有開門套件時，用 `bash tools/replay_reconfirm.sh "$target/packages" "$target/reconfirm"` 在空白目錄重跑四組。需要連網準備套件時，用 `TFCD_RECONFIRM=1 bash tools/replay_doors.sh --fetch`。後者也會先重跑原始試驗。
- 本機有隨附原始證據時，在 `tfcd-runtime` 執行 `bash tools/replay_reconfirm_transfer.sh ../../實驗證據/grounded ../../實驗證據/scout/listen ../../實驗證據/reconfirm "$(mktemp -d)/transfer"`。兩個詞碼各從 128 盤重算、讀相應的開門結果，與收據逐位元組比對。若從資料集重做全部，開啟 `TFCD_DOORS=1 TFCD_TIMING=1 TFCD_RECONFIRM=1` 並提供物件、穿戴、用電及房間套件，主流程會在間隔試驗後執行。
- 在 `實驗證據/reconfirm` 查看保存的局部觀察、動作及提問。每套目錄保留暖身結果、四選一提案、實際觀察、更新和回答。用 `python tools/reconfirm_tables.py research/evidence` 重建[逐組資料](RECONFIRM_TABLES.md)。[解讀與限制](RECONFIRM.md)另列兩個不再符合前提的條件。

## 前端學習、傳送和逐筆確認

已完成編譯時，執行 `python examples/try_onboard.py` 可以跑完本機 1,024 秒的公開穿戴範例並測重開，無需 ARM 工具。安裝套件另有 [tfcd-onboard-send 與 tfcd-onboard-decode](ONBOARD_FORMAT.md)。用 `pytest -q tests/test_onboard.py tests/test_onboard_sender.py tests/test_onboard_clock.py` 測原生輸入、預測、損壞、靜默及回覆時間的檢查。

已有前述 Cortex-M4 工具、Rust 目標和 QEMU 時，用 `bash tools/replay_onboard.sh "$(mktemp -d)/board"` 從空白建立兩種韌體各兩份、原生送端並執行測例。已有新建的 `input`、`pages-compact-1`、`brief-clock-pilot` 和 `brief-clock-quick` 時，可用 `bash tools/onboard_run.sh "$out/listen" quick` 從頭重跑短測和 19 人快速傳送，或一開始改用 `full` 連同 19 人原速。輸入已存在時不要在同一個目錄重做。整套研究流程以 `TFCD_TIMING=1 TFCD_ONBOARD_CLOCK=1` 啟用。原速需要約十五小時，排程與耗時須另測。

本機完整紀錄在 `實驗證據/scout/listen/onboard-*`。兩個測量程式會檢查各區塊和每個後繼，驗證主機狀態與逐秒前端相同。用 `python tools/onboard_tables.py research/evidence` 產生[分段資料](ONBOARD_TABLES.md)。[主結果與限制](ONBOARD.md)說明何時回覆、何時存妥以及哪一種回覆只有測量時才存在。
