# 從研究報告到可驗證的設計

本地參考檔《TFCD 核心困難解決方案深度研究報告》共 11 頁，SHA-256 為 `ff256da0ba6cda3c83bae53d1489a56dc64a913d2c5f2a757f061a72b24a40f7`。以下按 PDF 連結首次出現的順序編號。已逐一嘗試開啟 69 個不同網址，列出讀取範圍及替代資料。預印本、部落格和論壇提供研究線索。下列實驗結果一律來自本分支執行紀錄。

[跨裝置動作詞實驗](SCOUT.md)進一步測試第 11、13、14 號連結涉及的表示差異。用具有對應名稱的姿勢和活動定義相對量。分開測校正前、只把方向改成相似度、再把活動改成比例，以及完全不沿用舊例。以保留受試者未當作校正參照的三個活動，檢查改善能否離開示範範圍。

[順序詞](PATTERNS.md)沿用 PDF 第 5 頁的跨表示問題，對照[相對表徵](https://arxiv.org/abs/2209.15430)的動機，只保留每段內的相等關係，另用部位辨識測出它丟失的資訊。[跨環境路徑](ROAM.md)結合第 6、17、20 號連結的技能組合、主動選題和未通知改變三個問題，自行設計腳本教師、有限條件和隱藏按鍵反轉。這些研究沒有為本分支提供測量值。

[從穿戴紀錄到分電表](ANALOGY.md)同樣回到第 11、13 號連結的問題。把同一片段中哪些位置重複帶到另一任務，檢查[自己提出的假說](MOTIFS.md)，同時保留完全不借用關係的預測器。另以 [UCI 235 家庭分電表](https://doi.org/10.24432/C58K54) 和 [UCI 849 城市三區用電](https://doi.org/10.24432/C5B034) 做外部資料測試。這兩份是另行選取的公開資料，未列入 PDF 連結數。

[時間預測](TIMING.md)回答 PDF 關於經驗能否隨新資料調整結構的問題。第 3 至 6 號和第 20 號提供可塑性、分支、能力改變及未通知變動等研究背景。此處只在有界的時間估計器新增與撤回判斷條件，沒有宣稱更改收縮核心或實作這些論文的訓練程序。條件、平滑、分段與評分均依[本地方案](TIMING_PROTOCOL.md)制定。

[感測頁](INLET.md)使用 [MHEALTH](https://doi.org/10.24432/C5TW22) 受試者 1 的前 1,024 秒，三處加速度經 25 Hz 重採樣與 1/128 m/s² 量化，重新產生相對時戳。時間預測另用以下 PAMAP2 和家庭電表資料。公開範例與裝置輸入使用相同[接收器](AGENT.md)，範例的授權與轉換見[致謝](../licenses/NOTICE.txt)。

## 具體採用與保留

另以 [gSCAN 論文](https://arxiv.org/abs/2003.05161)和[作者固定版本的原始資料](https://github.com/LauraRuis/groundedSCAN/tree/29d2247dff8f060f81910092a3bc01eef6874ff7/data)檢查語言組合與動作。這是另選的資料來源，未列入 PDF 的 69 個網址。保留物件、座標與動作，指令詞先轉成編號。[學習條件](GROUNDED_PROTOCOL.md)、[主動選題](SCENE_INQUIRY_PROTOCOL.md)與[感測轉換的指物試驗](MEMORY_SCENE_PROTOCOL.md)各自定義可見資料和計分。[場景學習](CLASSROOM.md)使用訓練和開發子集作為互動範例。

| 問題與出處編號 | 本分支如何使用 | 如何推翻當前結論 |
|---|---|---|
| 結構改變 5、6、44 | 先在休眠位置設定稀疏輸入，再接通秩一連線。候選全部重驗收縮、回訪和回退。具體演算法見[配置實驗](DORMANT_PROTOCOL.md)與[分批學習](LINEAGE_PROTOCOL.md)。 | 接通前若動作電位改變、重開後舊反應不同，或新版本只在驗證人群改善，都限制了結論。 |
| 可塑性 3、4、39、40 | 在四組反轉後追加連續 200 輪，並列首末 20 輪。沒有把 ReDo 直接放進熱路徑。 | 比較復甦步數的平均與 p95，檢查後段退化。 |
| 技能結構 6、41 | 先考慮單規則，再嘗試條件分支。保留檢查起點，有矛盾先停用，重複矛盾再撤回。結構和資源上限由程式固定。 | 比較純單規則、未見範圍、反轉前後及錯誤模型。 |
| 老化與意外 7、8、14、20、45 | 區分快照年齡、證據失效和殘差趨勢。將多步策略逐步和回傳觀測核對。保留原始硬過期動作。 | 若殘差誤撤銷或實機採用過期快照，撤回該項主張。未實作 VLA 訓練。 |
| 跨情境意義 11、13、33、49、54、68 | 用可觀察位移解釋示範，轉到另一環境重新選鍵。另報直接沿用舊鍵的成績。 | 改變按鍵映射、邊界及方向，撤去詞義示範。共用座標限制外推。 |
| 探索 16、17、18、56 | 加入隨機長度空白觀測，空白結束後才抽鍵，保留原有兩個精確檢定。 | 延遲回顯、第三方變動和局部可控是不同的對照。實驗不能證明任意感測流的條件獨立。 |
| 記憶 19、20、21、22、23、57、58 | 分離前景記憶、背景重播、交易序號和已結束的樣本。限制相同來源簇的更新，採單寫者檔案提交。未依賴 redb。 | 在相同輸入上關閉保護及重播，做故障注入和凍結回訪。兩組同分不能證明防護有效。 |
| 即時與功耗 24、25、26、47、48、59–63 | 分開 CPU 延遲、快照新鮮度、計量誤差與工作量。三槽維持單讀單寫。RTA 需要額外實機證據。 | 在實體隔離核重跑。缺累計微焦耳電表時不報節能倍率。 |
| 收縮 1、2、27–32、37、38、44、64–67 | 維持既有有理數上界與雙證書。Lean 參考專案只作方法比較，沒有假設它們已證明本分支的離散漂移命題。 | 以超界輸入、獨立重播、精確不等式檢查錯誤接受。 |
| 語言 34–36、46、69 | 先用紀錄查證，再回答。選用的小模型只選意圖類別，無法傳入事實、指令或權限。 | 交換交易、要求未知事實、嘗試改寫設定，統計錯誤意圖和拒答。 |

[自主棲地](HABITAT.md)結合 6 的結構選擇問題、16–18 的探索問題、19–22 的經驗保存問題。實作使用能被單筆回饋否證的有限整數程式、可重播的證據與明列的探索加分。這是針對這些問題所做的獨立設計。以完整計算、取消舊記憶、只看短期收支、隨機選擇做對照。

[自學工坊](WORKSHOP.md)把第 [6 筆程式化技能](https://arxiv.org/abs/2601.03509)連到可重新組合、可按前提停用的製作步驟。第 [20 筆 DCM](https://arxiv.org/pdf/2611.40585)提出讀取記憶時查驗前提。這裡另行設計逐步正證和整組排除試驗，比較只查最後一站的錯誤。第 [22 筆記憶寫入防護](https://arxiv.org/abs/2606.22030)與 [34 筆 MIRROR](https://arxiv.org/abs/2506.00430)引出另外兩個問題。借來的類比能否混入本地證據，能否從經驗回答限制條件。實作分開類比與本地確認，保留來源和撤回紀錄，以窮舉狀態判分。沒有重製四篇的訓練管線或沿用其成績。

[自主學習](CROSSING.md)處理第 6 筆的技能組合、第 16、17 筆的探索與第 22、34 筆的來源和查證問題。決策前分開追溯穿戴或分電表的確認事件、教師給的句型、三燈的相容機制。透過更換詞面、反轉詞義、暗中改接、移除示範來檢查不同層面的失敗。三燈機制、重讀規則、句型與評分工具為本地設計。

[即時研習接收端](AGENT.md)將 19、20、22、57 提出的記憶邊界與順序問題落實為已提交前綴、暫存尾段和補送條件。另依 24、25、26、47、48、59–63 的工程問題，對照每筆與整秒輸入，分開測[運算、轉檔、同步與演練](AGENT_ENERGY_PROTOCOL.md)。資料格式與 112 位元組核心是本地實作，所引來源沒有替本機的功耗或介面背書。

## PDF 原連結

後續實作補充了三組對照。根據 6、33、34 的技能組合和詞義落地問題，[新語](PHRASE_PROTOCOL.md)用已走過的路徑排除不相容解釋。對應 11、13、16、17、18 的相似性與主動詢問問題，[主動選題](FIELD_PROTOCOL.md)與[同步核對](AGREEMENT_PROTOCOL.md)以真實訊號檢查錯配、拒答及成本。對應 7、20、22 的記憶時效問題，[跨模態回應](RESPONSE_PROTOCOL.md)要求兩段連續判斷來自同一份感測記憶，並在環境重新確認後才試走。這些試驗各自設計，沒有宣稱完整重製原論文。

| 編號 | PDF 頁 | 出處 | 查閱範圍 |
|---|---|---|---|
| 1 | 1、2、11 | [Cadence 原始專案](https://github.com/muellerberndt/cadence) | 專案首頁和文件 |
| 2 | 1、2 | [舊收縮證書文件](https://github.com/muellerberndt/cadence/blob/main/docs/certificate.md) | 404，改查 [現行證書段落](https://github.com/muellerberndt/cadence/blob/main/docs/settling.md#the-settling-certificate) |
| 3 | 1、2 | [持續學習的可塑性損失](https://www.nature.com/articles/s41586-024-07711-7) | 出版頁與摘要 |
| 4 | 1、3 | [神經元擴展](https://arxiv.org/abs/2410.07994) | 預印本頁及摘要 |
| 5 | 1、3 | [持續強化學習](https://arxiv.org/abs/2503.05246) | 預印本頁及摘要 |
| 6 | 1、3、10 | [程式化技能網路 PSN](https://arxiv.org/abs/2601.03509) | 預印本頁及摘要 |
| 7 | 1、4、10 | [動作段即時修正 A2C2](https://arxiv.org/abs/2509.23224) | 核對[正文第 4 式](https://arxiv.org/pdf/2509.23224#page=3)，將最新觀測、基礎動作及相對時間用於[二元旁路對照](AGE_PROTOCOL.md) |
| 8 | 1、4 | [訓練時動作條件化](https://arxiv.org/abs/2512.05964) | 核對[正文](https://arxiv.org/pdf/2512.05964)所用的動作前綴。這裡不改寫已發出的動作 |
| 9 | 1、4 | [混合式預測編碼](https://pmc.ncbi.nlm.nih.gov/articles/PMC10395865/) | 原站驗證頁，改查 [Europe PMC](https://europepmc.org/articles/PMC10395865) 和 [DOI](https://doi.org/10.1371/journal.pcbi.1011280) 書目 |
| 10 | 1、4 | [版本年齡與尾端風險](https://arxiv.org/abs/2601.18069) | 摘要。另列落後步數及最慢 1% 的平均時間，未訓練擴散模型 |
| 11 | 1、5、11 | [相似幾何和任務互換性](https://arxiv.org/abs/2610.04130) | 預印本頁及摘要 |
| 12 | 1、5、10 | [Poincaré 表徵](https://arxiv.org/abs/1705.08039) | 預印本頁及摘要 |
| 13 | 1、5 | [相對表徵](https://arxiv.org/abs/2209.15430) | 預印本頁及摘要 |
| 14 | 1、5、10 | [查詢漂移補償](https://arxiv.org/abs/2506.00037) | 預印本頁及摘要 |
| 15 | 1、5 | [LeWorldModel](https://arxiv.org/abs/2603.19312) | 預印本頁及摘要 |
| 16 | 1、6、10 | [因果影響偵測](https://arxiv.org/abs/2106.03443) | 預印本頁及摘要 |
| 17 | 1、6 | [事後好奇心](https://arxiv.org/abs/2211.10515) | 預印本頁及摘要 |
| 18 | 1、6 | [過程賦能與內在動機](https://iopscience.iop.org/article/10.1088/2632-072X/adf2ec) | 原站未讀，改查 [Crossref 摘要](https://api.crossref.org/works/10.1088/2632-072X/adf2ec) |
| 19 | 2、6、10、11 | [生成式重播](https://arxiv.org/abs/2610.37139) | 預印本頁及摘要 |
| 20 | 2、7、10 | [環境靜默改變與 DCM](https://arxiv.org/abs/2611.40585) | 預印本頁及摘要 |
| 21 | 2、6 | [Nested Learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/) | 文章或文件頁 |
| 22 | 2、7 | [可靠度與來源配額防護](https://arxiv.org/abs/2606.22030) | 預印本頁及摘要 |
| 23 | 2、7、10 | [redb 4.5.0](https://crates.io/crates/redb/4.5.0) | 網頁需 JS，改查 [registry](https://index.crates.io/re/db/redb) 版本 |
| 24 | 2、7、11 | [Linux 6.12 即時調校](https://kernelsystems.academy/articles/preempt-rt-latency-tuning) | 文章或文件頁 |
| 25 | 2、7、10、11 | [dy-wcet](https://github.com/DYResearch/dy-wcet) | README、v4.1.6 原始碼 |
| 26 | 2、8、10 | [ferromorphic](https://github.com/dcharlot-physicalai-bmi/ferromorphic) | README |
| 27 | 2、8、11 | [增量穩健性](https://arxiv.org/abs/2609.22576) | 預印本頁及摘要 |
| 28 | 2、9、10、11 | [實用平衡傳播](https://arxiv.org/abs/2508.11659) | 預印本頁及摘要 |
| 29 | 2、9、11 | [預測編碼訓練](https://arxiv.org/abs/2606.03584) | 預印本頁及摘要 |
| 30 | 2、9、10 | [ControlLib](https://github.com/AnandGokhale/ControlLib) | README |
| 31 | 2、8 | [循環平衡網路](https://arxiv.org/abs/2104.05942) | 預印本頁及摘要 |
| 32 | 2、9、10 | [contraction-lean](https://github.com/velvetmonkey/contraction-lean) | README |
| 33 | 2、9、11 | [大型語言模型的範疇分析](https://arxiv.org/abs/2512.09117) | 預印本頁及摘要 |
| 34 | 2、9、10、11 | [MIRROR](https://arxiv.org/abs/2506.00430) | 預印本頁及摘要 |
| 35 | 2、9、11 | [模組化小模型](https://arxiv.org/abs/2511.10277) | 預印本頁及摘要 |
| 36 | 2、9 | [認知語言模型](https://arxiv.org/abs/2408.09176) | 預印本頁及摘要 |
| 37 | 2 | [Cadence 現行收斂與學習說明](https://github.com/muellerberndt/cadence/blob/main/docs/settling.md) | 文件內文 |
| 38 | 2 | [舊學習文件](https://github.com/muellerberndt/cadence/blob/main/docs/learning.md) | 404，改查 [現行學習段落](https://github.com/muellerberndt/cadence/blob/main/docs/settling.md#learning-the-freenudged-rule) |
| 39 | 2 | [可塑性維持](https://arxiv.org/abs/2306.13812) | 預印本頁及摘要 |
| 40 | 3 | [休眠神經元與 ReDo](https://arxiv.org/abs/2302.12902) | 預印本頁及摘要 |
| 41 | 3 | [ShinkaEvolve](https://arxiv.org/abs/2509.19349) | 預印本頁及摘要 |
| 42 | 3 | [可塑性前的推論討論](https://news.ycombinator.com/item?id=42259185) | [討論串資料](https://hacker-news.firebaseio.com/v0/item/42259185.json)，只核題名 |
| 43 | 3 | [小型遞迴推理模型討論](https://news.ycombinator.com/item?id=45506268) | 討論片段 |
| 44 | 3、8、10 | [認證推論及訓練](https://arxiv.org/abs/2609.16485) | [全文第 29 頁](https://arxiv.org/pdf/2609.16485#page=29)式 (7) 及圖 2 的兩個開關。本文演算法的複雜度定理未套用到本程式。 |
| 45 | 4 | [動作段的即時執行](https://arxiv.org/abs/2506.07339) | 預印本頁及摘要 |
| 46 | 4 | [Hume](https://arxiv.org/abs/2505.21432) | 預印本頁及摘要 |
| 47 | 4 | [triple_buffer 8.1.1](https://docs.rs/crate/triple_buffer/8.1.1/source/README.md) | 原始 README |
| 48 | 4 | [多讀者和三緩衝討論](https://users.rust-lang.org/t/spmc-buffer-triple-buffering-for-multiple-consumers/10118) | 討論片段 |
| 49 | 5 | [柏拉圖表徵假說](https://arxiv.org/abs/2405.07987) | 預印本頁及摘要 |
| 50 | 5 | [表徵的普遍性限制](https://www.lesswrong.com/posts/ezdWqXviKmovkvcta/an-ontology-of-representations-limits-of-universality) | 討論片段 |
| 51 | 5 | [關於表徵假說的討論](https://news.ycombinator.com/item?id=50325454) | 討論片段 |
| 52 | 5 | [不同模型相似性的討論](https://news.ycombinator.com/item?id=44595811) | [討論串資料](https://hacker-news.firebaseio.com/v0/item/44595811.json)，只核題名 |
| 53 | 5 | [知識圖譜的局部曲率](https://arxiv.org/abs/2512.07332) | 預印本頁及摘要 |
| 54 | 5 | [注意力與綁定](https://arxiv.org/abs/2512.14709) | 預印本頁及摘要 |
| 55 | 5 | [世界模型綜述](https://www.turingpost.com/p/jepa-world-models-2026) | 文章或文件頁 |
| 56 | 6 | [噪聲電視問題討論](https://www.reddit.com/r/reinforcementlearning/comments/vc0g13/unsupervised_rl_icm_and_the_nosiy_tv_problem/) | 討論片段 |
| 57 | 7 | [Titans 和 MIRAS](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) | 文章或文件頁 |
| 58 | 7 | [T-Mem](https://aclanthology.org/2026.emnlp-main.427/) | ACL 摘要 |
| 59 | 7 | [PREEMPT_RT 入門](https://realtime-linux.org/getting-started-with-preempt_rt-guide/) | 文章或文件頁 |
| 60 | 8 | [即時 Rust 實務](https://tweedegolf.nl/en/blog/198/running-real-time-rust/) | 文章或文件頁 |
| 61 | 8 | [永續機器學習系統](https://mlsysbook.ai/vol2/sustainable_ai/sustainable_ai.html) | 教科書網站 |
| 62 | 8 | [Zeus 能量量測](https://ml.energy/zeus/measure/) | 文章或文件頁 |
| 63 | 8、11 | [Loihi 2 雷達偵測](https://iopscience.iop.org/article/10.1088/2634-4386/ae629d) | 原站未讀，改查 [Crossref 摘要](https://api.crossref.org/works/10.1088/2634-4386/ae629d) |
| 64 | 8 | [單調算子平衡網路](https://arxiv.org/abs/2006.08591) | 預印本頁及摘要 |
| 65 | 9 | [全純平衡傳播](https://arxiv.org/abs/2209.00530) | 預印本頁及摘要 |
| 66 | 9、11 | [平衡傳播的依賴性](https://arxiv.org/abs/2601.21945) | 預印本頁及摘要 |
| 67 | 9 | [收縮理論](https://fbullo.github.io/ctds/) | 書籍網站 |
| 68 | 9 | [符號著地討論](https://www.lesswrong.com/posts/CH3eo4QW9ZA5cWppn/has-the-symbol-grounding-problem-just-gone-away) | 討論片段 |
| 69 | 10 | [雙歷程情感架構](https://aclanthology.org/2026.cas-1.7/) | ACL 摘要 |

## 從語句學習與回到感測

[SCAN 作者資料庫](https://github.com/brendenlake/SCAN/tree/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f)、[Lake 與 Baroni 的論文](https://arxiv.org/abs/1711.00350)及[原授權檔](https://github.com/brendenlake/SCAN/blob/c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f/LICENSE)用於[整段指令的獨立比對](SYNTAX.md)。這是為了核對組合能力而另找的資料，未列在 PDF 內。保留完整封存檔及原有授權聲明。未將 SCAN 訓練檔內建到研究室。中文練習簿、對照教師和三種環境另行建立。[逐筆收件](LISTEN.md)重用以下兩套 UCI 加速度資料。

[用一句話找經驗](RECOLLECTION.md)參考 PDF 第 [6](https://arxiv.org/abs/2601.03509) 個連結關於可重用技能的組合、第 [13](https://arxiv.org/abs/2209.15430) 個連結關於相對表徵，以及第 [34](https://arxiv.org/abs/2506.00430) 個連結關於記憶重建的討論。此處用局部等值關係取代具體標號，從已讀紀錄重建時間，並將句型的參數順序用於模擬試走。三篇論文的架構和實驗並未在此復現。

[換機推演](RELAY.md)延伸 PDF 的[第 11 個連結](https://arxiv.org/abs/2610.04130)所討論的幾何相近與機制能否互換的區別，並參考[第 13 個](https://arxiv.org/abs/2209.15430)相對表徵、[第 20 個](https://arxiv.org/abs/2611.40585)環境改變後的舊證據問題。改用可逐一枚舉的按鍵對應，刻意加入整體改動和局部例外。[三秒後才收到回答](FLOW.md)把 PDF [第 10 個連結](https://arxiv.org/abs/2601.18069)對資訊年齡的關注延伸到觀測與教學先後，分開追蹤發問、等待、收到答案與可開始使用新記憶的時間。未採用這些論文的模型或分數。

## 另用的資料與模型

- Zohar Jackson 等貢獻者的 [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282)，[作者資料](https://zenodo.org/records/1342401)為較早版，實驗依前述固定提交下載。[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。8 kHz 單聲道英語數字錄音轉為時間特徵，在本機重新分割為聲音別名與未教音。只附程式、索引與數值結果，不重發錄音和聲學範本。
- 聲音頁參照 MDN 的 [getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)、[MediaRecorder.stop](https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder/stop) 及 [decodeAudioData](https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/decodeAudioData)。只有使用者點選錄音才向瀏覽器要求許可。合成示範由本機數學函式產生。

### 動作命名、移位與回想

[示範佐證](SUPPORT.md)與[主動選題](ATTENTION.md)沿用 [MHEALTH](https://doi.org/10.24432/C5TW22) 與 [PAMAP2](https://doi.org/10.24432/C5NW2H)。[觀察日誌](DIARY.md)只使用 MHEALTH 開發三人的公開動作經驗及已固定的參照。本機問答的證據是當時的教學歷程。回答框架、選題規則、儲存及重算由本專案實作。PDF 第 34–36、46、69 號連結提供語言與驗證方向，並未報告這批數字。

[REALDISP](https://doi.org/10.24432/C5GP6D) 由 Oresti Baños、Máté Attila Tóth、Oliver Amft 提供，依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。[UCI 網頁](https://archive.ics.uci.edu/dataset/305/realdisp%2Bactivity%2Brecognition%2Bdataset) 和 ZIP 中的 `dataset manual.pdf` 對欄位有出入。[事前保留兩種對照](DISPLACEMENT_LAYOUT.md)。50 Hz 與資料格式依手冊第 2 至 4 頁。活動名稱、取樣及遮蔽方法的選擇與評估責任在本專案。

[預測活動變化](RHYTHM.md)使用上面相同的 MHEALTH 與 PAMAP2 來源，另產生固定的合成序列和隨機對照。[個人觀測的中止測試](OBSERVER.md)只用自行生成的三處交替訊號和指定名稱。兩組預測、失敗及時序數字均來自本機紀錄。

### 物理量與未知系統的預報

[UIUC Bioengineering 第 15 講](https://courses.grainger.illinois.edu/bioe205/sp2023/lectures/lec15/)區分力對電壓與力對電流的對應方式。這裡用第二種，在[模擬介入](PROBE_PROTOCOL.md)逐項寫下假設與方程。從 PDF 連結 11 取用「應以任務檢驗互換性」這個問題，另做基準軌跡相同、試詞結果不同的反例。

PDF 的物理概念建議另外牽涉兩個問題。量測序列可以驗證預報，介入才有條件區分互相混淆的機制。依[官方載入器](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py)核對切分。實際程式只讀取以下檔案中的指定數值欄，不執行壓縮檔裡的程式，也沒有把錄製資料或訓練權重放入本分支。

- M. Schoukens、P. Mattsson、T. Wigren、J. P. Noël，[Cascaded tanks benchmark combining soft and hard nonlinearities](https://doi.org/10.4121/12960104)，4TU.ResearchData，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。讀取 [CascadedTanksFiles.zip](https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5) 內的 dataBenchmark.mat，採用 [泵浦與下槽](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks) 的兩組電壓。
- A. Janot、M. Gautier、M. Brunot，2019，[Data Set and Reference Models of EMPS](https://www.nonlinearbenchmark.org/benchmarks/emps)。[原始壓縮檔](https://drive.google.com/file/d/1zwoXYa9-3f8NQ0ohzmjpF7UxbNgRTHkS/view) 的 EMPS_Description.pdf 與 README 說明了閉迴路、單位和脈衝測試。僅用推力與量得位置。
- T. Wigren、J. Schoukens，ECC 2013，[Silverbox](https://www.nonlinearbenchmark.org/benchmarks/silverbox)。以[官方資料](https://drive.google.com/file/d/17iS-6oBUUgrmiAcrZoG9S5sOaljZnDSy/view)的兩段電路輸出評估新資料上調整模型權重的代價。兩段來自同一裝置。
- J. Schoukens、J. Suykens、L. Ljung，SYSID 2009，[Wiener–Hammerstein Benchmark](https://www.nonlinearbenchmark.org/benchmarks/wiener-hammerstein)。[KTH 原始量測檔](https://people.kth.se/~hjalmars/ifac_tc11_benchmarks/2009_wienerhammerstein/WienerHammerBenchMark.mat) 檔內 fs 為 51,200 Hz。實驗離線處理，未測該頻率的線上時限。

### 原始生活時間線

- Attila Reiss，2012，[PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring)，[DOI](https://doi.org/10.24432/C5NW2H)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。取 [UCI 原始封存檔](https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip) 的 Protocol 加速度及活動名稱，依[時間線方案](NATURAL_PROTOCOL.md)保留過渡與斷訊。

另核對 [UCI 內層存檔](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip)和 [readme.pdf](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/readme.pdf) 第 II 節，說明文件 SHA-256 為 `99a0339f1d754089fc2f7f2c24f5a47888a51dc0646a8b210af60358c00da30d`。作者建議分析時排除編號 0，因為其中包含走到下個場地、等候器材以及不同次錄製的接合處。本試驗只用非零標記評活動分類正確率。為壓測連續使用，另外保留 0 段的訊號，當作不應觸發的時段，教學時可回「其他」。此額外判準不代表人當時完全靜止。100 Hz 是檔案格點，三個無線裝置實際採樣頻率略有差別。原研究為 A. Reiss、D. Stricker 的 *Introducing a New Benchmarked Dataset for Activity Monitoring*（ISWC 2012）和 *Creating and Benchmarking a New Dataset for Physical Activity Monitoring*（PETRA 2012）。

本機第一份外層 ZIP 下載不完整，未參與判分。改用 UCI 直接提供的 `PAMAP2_Dataset.zip`。688,167,640 位元組及 CRC32 `cddb7e68` 符合外層記載，解壓測試通過。SHA-256 為 `6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4`。未發布原始加速度檔，[結果](NATURAL.md)另存按時段彙整的標籤、缺值遮罩及判斷。

### 真實影格和前景位置

- [DAVIS 2016 影像與標註](https://davischallenge.org/davis2016/code.html)及 [Perazzi 等的 CVPR 2016 論文](https://studios.disneyresearch.com/2016/06/27/a-benchmark-dataset-and-evaluation-methodology-for-video-object-segmentation/)。只使用 480p、排除資料包標示的八段另有來源影片。[定位試驗](VISION_PROTOCOL.md)使用首幀聯集外接框做單目標初始化，後續以整個前景的外接框評分。這和論文的分割品質指標不同。依檔內 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 聲明限研究使用，不附影片或遮罩。

### 主機、穿戴式感測、語言與筆跡

- Gary M. Weiss，2019，[WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)，[DOI](https://doi.org/10.24432/C5HK59)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。核對[原始壓縮檔](https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip)內的 WISDM-dataset-description.pdf 表 2、表 3。取手錶加速度原始資料，18 類按 A–S 略過 N，以 9.80665 換算到 g，分段、提取特徵後另存模型與成績。沒有重發原始紀錄。

- 主機能量依 [Microsoft Energy Meter Interface](https://learn.microsoft.com/en-us/windows-hardware/drivers/powermeter/energy-meter-interface) 和 [EMI_CHANNEL_MEASUREMENT_DATA](https://learn.microsoft.com/en-us/windows/win32/api/emi/ns-emi-emi_channel_measurement_data) 確認通道、單位和時間，並與本機 Windows SDK 10.0.26100.0 的 `shared/emi.h` 核對。[Linux 時計](https://man7.org/linux/man-pages/man3/clock_gettime.3.html)用於區分時鐘校正前後的經過時間。讀值與診斷限制見[量測約定](HOST_PROTOCOL.md)和[時鐘補測](HOST_CLOCK.md)。

- [UCI HAR 資料集](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 及 [DOI](https://doi.org/10.24432/C54S4K)。使用官方受試者切分，只取三軸總加速度。模型權重來源與授權見 [NOTICE](../licenses/NOTICE.txt)。
- [Qwen2.5 0.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 和 [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)。實驗載入本地量化權重。未把對話或任何私人倉庫資料交給外部推論服務。
- [MotionSense 固定版本](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) 的 B_Accelerometer_data。使用褲袋加速度資料測試位置改變，[授權](../licenses/MotionSense.txt)和[實驗切分](SENSOR_PROTOCOL.md)一併提供。
- [UCI Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily%2Band%2Bsports%2Bactivities) 及 [DOI](https://doi.org/10.24432/C5C59F)。8 人、19 種活動、5 秒片段。只選軀幹、右臂、右腿加速度，[跨感測器試驗](GROUNDING_PROTOCOL.md)檢查相對表徵、同步配對及詞頻對照。

- [華盛頓大學單筆手勢紀錄](https://depts.washington.edu/acelab/proj/dollar/index.html)。排除試點組，10 人的 4,800 筆軌跡只供外部測試。依[事先列出的實驗設定](STROKE_PROTOCOL.md)測量使用者自訂筆畫與路徑的連結。

[三路抽驗](JOINT.md)與[辨別試驗](CIRCUIT.md)把第 16 號[因果影響](https://arxiv.org/abs/2106.03443)、第 17 號[事後好奇心](https://arxiv.org/abs/2211.10515)和第 20 號[未通知的環境變動](https://arxiv.org/abs/2611.40585)轉成三個可核對的問題。可否預測未讀值，能否用一次干預辨別方向，只有因果方向改變時能否發現。獨立亂數末段檢查第 56 號討論的噪聲問題。真值表、付費讀取、三燈試按和 Lean 推論條件由本分支自訂。

## 補充的外部環境和實作依據

- [BabyAI 論文](https://arxiv.org/abs/1810.08272)及 [Open Doors Order](https://minigrid.farama.org/environments/babyai/OpenDoorsOrder/) 提供對先後順序敏感的環境。[本機試驗](DOORS.md)保留局部視野和成敗。[不預告的詞義改變](DOOR_CHANGE.md)由本專案另行插入。
- [QEMU MPS2 手冊](https://www.qemu.org/docs/master/system/arm/mps2.html)、版本 8.2.2 的 [CMSDK 串列埠](https://raw.githubusercontent.com/qemu/qemu/v8.2.2/hw/char/cmsdk-apb-uart.c)和[字元裝置前端](https://raw.githubusercontent.com/qemu/qemu/v8.2.2/chardev/char-fe.c)，用來確認模擬機板與讀取後如何通知輸入端。[Arm 等待中斷的說明](https://arm-software.github.io/CMSIS_6/latest/Core/group__intrinsic__CPU__gr.html)用於選擇等待方式。這些文件沒有為[本機模擬](SERIAL.md)提供任何耗電數字。

## 複查已經學過的方向

[環境改變後重問](RECONFIRM.md)沿用第 7、8、20 號的經驗時效問題，並以第 17、56 號的探索和噪聲問題為背景。把「舊經驗一致」與「現在仍可靠」拆成兩次可檢查的決定。房間依據是上列 BabyAI。連續誤報、五組解釋、兩種主動選題和跨記憶配對都是這裡提出的測試條件，與論文中使用的訓練法不同。

## 小型前端是否要新增判斷條件

[裝置端學習](ONBOARD.md)回應第 3 至 6 號的可塑性和結構問題，以及第 24 至 26 號的延遲與耗能問題。專用條件由自己的後繼預測錯誤觸發。保留、啟用和停用再與基準逐筆比較。以本機的公開穿戴紀錄測試，量測版額外回覆僅用於界定時間。模擬板依據、CPU 計量及其限制與串列測試分開報告。
