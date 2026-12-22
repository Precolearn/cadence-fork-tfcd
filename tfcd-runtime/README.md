# TFCD Runtime 0.3.1+research.1

[本輪實驗與限制](research/RESULTS.md) · [測試、資料與重現](research/REPRODUCE.md) · [研究出處](research/SOURCES.md)

本機研究與影子部署套件。原版 Cadence 與 TCFD-16 封存各自保持獨立。所有命令只在記憶體或本機檔案輸出，未提供實體致動器寫入路徑。此版的硬即時與焦耳資格仍待目標機驗證。

若想從指物和動作示範開始，可執行 `tfcd-home --home --open --port 0`，選[場景學習](research/CLASSROOM.md)。先請它自選示範，再試走沒教過的句子。還可以指給它看兩個名字，查詢同時符合這兩個名字的感測事件。原有的自主學習和感測入口照常可用。

想看它為了一個問題主動學習，開啟「場景學習」的「[用兩段記憶出題](research/JOURNEY.md)」。先按「依序查找」，再按「自選練習再查」。它會找能辨別長短和先後的示範與房間，再試著回答。若懷疑舊答案已過期，按「[用新房間複查](research/RECONFIRM.md)」。另見[推算下一套規則](research/SUCCESSOR.md)。

低資料量的接收可以搭配[感測端分批](research/EDGE.md)、[分頁記憶](research/PAGES.md)及[原速回覆表](research/EDGE_CLOCK.md)。也能直接在[虛擬 Cortex-M4](research/ONBOARD.md)或[本機管線](research/ONBOARD_FORMAT.md)學習預測。請先留意普通觀測刻意延後送出的代價。

直接體驗可用 `tfcd-lab --home --open --port 0`。在[自主學習](research/CROSSING.md)按「自學到試走」。程式會從穿戴記錄發現順序、向模擬教師請教、辨別三燈的接線，最後自己找一句能做的事。選「改接輸出」再試舊句子，檢查它在哪一步停下。沒有瀏覽器也可用 `tfcd-lab --learn 48`，接著用 `tfcd-lab --ask '自主 上次' --ask '自主 代價'`。

想看真實感測資料如何變成記憶，可用 `tfcd-lab --example --open --port 0`，再按「開始範例」。[感測與預測](research/INLET.md)用 MHEALTH 的 1,024 秒公開紀錄。可沿著「自主學習」連結查看同一個學習者的試走。自己的檔案請用另一入口 `tfcd-lab --listen --open --port 0`。前景管線可用 [tfcd-agent](research/AGENT.md)，另可開啟[時間預測](research/TIMING.md)和[延長記憶](research/CHRONICLE.md)。

從「全部實驗」可另選[自主研習](research/LIFE.md)的轉盤、燈組、水槽等模擬器。命令列 `tfcd-life` 可操作同一份記憶。

首頁新增[看動作學詞](research/VISION.md)，可用合成標記、滑鼠或鍵盤教位移。鏡頭預設關閉，影像只在本機頁面處理。開發重播另用 Node.js 22.22.1 及 Pillow 13.0.0。

[自學工坊](research/WORKSHOP.md)能自己找試驗、從回饋推回製作條件、實際在模擬中走到各站。先按「做到一件」，再問缺少某項材料時的做法。「當場驗證」會另做最多八次試驗，有矛盾時更新記憶並停用相依做法。

[動作詞典](research/MOTION.md)把三處加速度轉成相對於四個示範活動的量，每二十秒選一秒來問。可教自己的詞，連到模擬工坊做過的成品，再查其他房間的對應。另有 `tfcd-scout` 接受 25 Hz 資料和明確教學，`tfcd-glimpse` 唯讀辨識。

「[觀察日誌](research/DIARY.md)」按時間學習公開穿戴紀錄，保留提問時的詞典。可以問「哪次猜錯」「為什麼」「如果沒看過那一段呢」。[動作詞典](research/MOTION.md)則能從單秒查票、親自命名和連結做過的成品。

[我的觀測](research/OBSERVER.md)可以匯入自己的三處加速度或先試合成資料。它會自己選擇提問時機，學你給的名字，記住教學前的判斷，並從未命名的訊號[預測下一次變化](research/RHYTHM.md)。直接跑 `python examples/try_observer.py` 使用一次性的練習記憶。

[從觀察到行動](research/ROAM.md)會從活動中自己挑問題，學「歸巢」「折返」等關係，再到三個模擬環境試走。也可用 `tfcd-roam --steps 16` 在已安裝的環境接續記憶，先關閉使用同一記憶的網頁服務。[選題與答錯風險](research/PATTERNS.md)。

[從示範學語](research/UTTER.md)能從模擬路徑學會重複、接續和倒序。可用 `tfcd-say --study 14` 後輸入 `tfcd-say --ask 飛魚接流星兩次`。內建示範不含這句。另有[外部指令集與反例](research/SYNTAX.md)。要在外部接上三處 25 Hz 加速度訊號，請看[逐筆收件和每秒提交](research/LISTEN.md)。

「[主動感知](research/JOINT.md)」讓程式在有限額度內自己選擇要讀哪一路。按「讀到規律改變」，再按「設計辨別試驗」，核對三種預測後試按。可以把規律命名，換到穿戴或家庭紀錄看反例。首頁可問「主動感知 反例」。[觀察和試按能區分什麼](research/CIRCUIT.md)

若要讓它從自己的即時資料開始，用 [`tfcd-agent`](research/AGENT.md) 指定獨立的 `--store`，接收三處 25 Hz 加速度。以 `--practice 24` 授權額外教學與三燈試驗。先試 `python examples/try_agent.py` 可從合成訊號看一次補送與推理。程序結束後能用同一份目錄打開自主學習。

## 起步

使用 Linux x86_64、Python 3.11 以上與 NumPy。從來源編譯另需 Rust 1.95 以上、Cargo、Bash、GCC、binutils 和 glibc 靜態開發檔。此工作區以 Rust 1.95.0 與 Python 3.12 驗證。AArch64 需 LSE 與 Advanced SIMD，應在該機編譯及重新做全部資格測試。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
tfcd-runtime self-test
tfcd-lab --web --port 0
# 結束網頁服務後，可個別試跑下列指令。
tfcd-lab --cycles 3 --ask '如果 右 上'
tfcd-sense --demo --ask '感測活動統計'
tfcd-ground --demo 17
tfcd-field --demo 18
tfcd-evolve "$HOME/change-trial" classes --profile waist
tfcd-runtime stream --mode motion < config/motion.jsonl
tfcd-runtime stream --mode motor < config/motor.jsonl
tfcd-runtime stream --mode imu < config/imu.jsonl
```

每個連線只有一個擁有者和一條時間線。第一筆不合法輸入即停止該串流。JSON Lines 介面僅供離線測試、影子管線和診斷。原生固定緩衝區與計時程式使用 `native/tfcd.h` 和 `agency/tfcd_ans.h`。兩個 Rust crate 均以 `no_std` 建置，無第三方 Cargo 依賴。

要以自己的動作資料分批教學、回訪和回退，可照[持續學習範例](research/REPRODUCE.md#讓新示範和舊記憶競爭)操作。

## 把學過的句型用在穿戴紀錄

先學會「飛魚接流星兩次」。回到「自主研習」用預設選項走到第一次試驗，替 `ABABAB` 取名「交替」。在「用一句話找經驗」輸入「交替兩次」，按「回想與推演」。從空白開始會找到穿戴紀錄第 744 到 798 秒。改查「交替三次」，同一段紀錄裡找不到，轉盤卻能走出來。先核對計畫，再按「確認試走」。[操作與限制](research/RECOLLECTION.md)

## 換一台裝置，舊經驗還可靠嗎

在首頁選「換機推演」，按「學完三台舊裝置」。選轉盤和編碼 240，按「接上新機」和「主動探查」。第一次從三台舊機開始，按八次就會有一張完整推測表，只有八格經過實測。可用先前學過的「交替三次」做推演。換成轉鼓，試著驗證舊規則失效後能否收下新的規則。[換機實驗與誤判](research/RELAY.md)另列使用更多經驗的成本。

[三秒後才教它](research/FLOW.md)測量七人連續串流。這次主動提問比定時提問少答對 120 秒。公開活動記錄的回放和換機試驗是兩組獨立研究。

## 模型與切換

| 需求 | 預設路徑 | 切換 |
|---|---|---|
| 二元記憶選擇 | 4 個活躍輸入、64 聯想、2 運動電位、20 個已驗創始模型 | `--mode motor`，`seed=200` 至 `219` |
| S1 與 S2 | 三槽 SPSC、來源時間、8 ms 切斷、24 槽本地回想 | `tau_us` 控制影子會話，`replay_steps` 控制單次課後重播 0–256 |
| 平面運動 | 位置、速度、前一命令、目前命令的仿射預報 | `--mode motion`，一或兩步計畫 |
| 無動作 IMU | 12 樣本短窗及 12 樣本延遲確認 | `--mode imu`，`max_gap_us=150000` |
| 因果好奇心 | 隔離迷宮模擬、按需新抽鍵與雙步回訪確認 | `--mode simulator`，`spent_pairs` 延續已花證據額度 |
| 離散語義 | 僅開放已驗 WordNet is-a 任務，預設不載入 | `--mode isa --atlas DIR` |
| 情節 | 容量對照使用 `RevisitMemory`，選配公開 L256 唯讀查詢 | `--mode vault --atlas DIR` |
| 影子安全 | 頻率、力矩、速度全為 0，無實體權限 | `--mode shadow --config config/default.toml` |

`motor` 重播前一筆獎勵，時鐘由測試輸入提供。每次 S1 決策後按序跑一次 S2 更新以供核對。原生 `tfcd-probe` 在另一行程執行微步。`simulator` 的持續喚醒是可供主機排程的請求，沒有接到實體裝置。滿載壓測會明確強制重播。各個感測模式有不同觀測型別，不在運動資料上執行語言投射。對外部任務的泛化需另做對照。

## 驗收

```bash
tfcd_sw_certify --output receipts/software
tfcd_hw_certify --preflight --core 2 --background 3 --priority 90 --output receipts/host
tfcd_hw_certify --run --core 2 --background 3 --priority 90 --period-us 1000 --deadline-us 1000 --pairs 2 --output receipts/qualification
```

每次輸出需使用新目錄。原始碼目錄可直接執行 `./tfcd_sw_certify` 或 `./tfcd_hw_certify`。軟體量測需要兩個可用 CPU。`--preflight` 只做檢查，唯有符合實體條件且明確傳入 `--run` 才會啟動硬體負載。若缺少必要權限或計數器，回傳 2 並留下拒絕原因。不得以虛擬機的吞吐量推算實體焦耳或硬期限。

- [資料介面與安全邊界](docs/interfaces.md)
- [部署、實機驗收與倉庫治理](docs/deployment.md)
- [數學契約與測量範圍](docs/contracts.md)
- [授權與資料來源](licenses/NOTICE.txt)

## 開發驗證

```bash
python -m pip install '.[dev]'
bash tools/check.sh
```

`tools/cloud-dev.sh` 專供本專案的 Linux x86_64 雲端開發環境。它在 `/workspace/.cadence-envs/tfcd-runtime` 建立獨立 Python 環境，保留兩個舊版環境。`tools/stage.sh` 安裝至全新本機前綴，會產生 systemd 範本，不會啟動或安裝服務。
