# 低解析度視覺追蹤的試驗約定

於第一次計算訓練集分數前寫下。限制是處理一個由使用者圈選的區域，從下一幀開始看它如何移動。沒有物件名稱、預訓練模型或第二次手動修正。相機預設關閉。此處不做人物辨識、分割排名、實體控制或整機功耗推論。

## 資料與分界

採用 [DAVIS 2016](https://davischallenge.org/davis2016/code.html) 的 480p 影格和標註。F. Perazzi 等，[*A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation*](https://studios.disneyresearch.com/2016/06/27/a-benchmark-dataset-and-evaluation-methodology-for-video-object-segmentation/)，CVPR 2016。原包 README 標示 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限研究用途。排除其中列為另有來源的 dog-agility、breakdance、drift-chicane、drift-turn、drift-straight、motocross-bumps、motocross-jump、parkour。只提供程式、座標摘要、校驗與統計，不發佈影像及遮罩。

* 以 ImageSets/480p 的原順序，train 剩 27 段 1,930 幀可調整，val 剩 15 段 1,050 幀只做固定版評估。先列出檔名、確認完整性，不用 val 成績選參數。先記錄追蹤程式、評估程式及本約定的 SHA-256，再產生 val 預測。每段從空白狀態開始。
* 每幀獨立用 Pillow BOX 縮到 160 × 90、8 位元 RGBA，橫縱分別縮放。交給 Node 的資料只有各段長度、首幀前景聯集的最小外接矩形及依序進來的影格。追蹤器和瀏覽器共用程式，每次只給一幀，不攜帶標註。首幀用來定位，不評分。先交出這一段全部預測才讀其餘遮罩。相機使用瀏覽器的縮圖器，像素可能不同。
* 比較一直停在首框、凍結首幀外觀的搜尋、串流更新外觀的搜尋。主指標是預測矩形與當幀前景外接矩形的交並比達 0.50 的幀數，分母為所有有標註可見前景的後續幀，失追仍算錯。矩形採連續邊界及裁至畫面範圍，另報平均交並比、框心是否落在原始遮罩、框心誤差不超過縮圖對角線 5%、拒答、錯誤出框與逐段結果。沒有前景的幀另計正確沉默及誤報，絕不把整段 OCC 屬性當成逐幀消失標籤。所有數字僅描述這批資料。逐幀相關，另列逐段等權平均及勝負。
* 重複兩次，確定性結果須逐項相同。追蹤所花時間、候選框數為實作參考。電量須另接電表，時間不當作能耗。公開失敗片段名稱。辨別動作、詢問、教詞與模擬轉移須另測，不能從定位分數推論。
