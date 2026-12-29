# Stage 12｜VLM 審查入口

追蹤 #127 · ViT 上游 #126 · 歷史紀錄 #123。這是審查快照，並非獨立執行環境。最新決策以 Issue 與對應結果封存為準。

[2026-12-24 全線複審與核對程式](review_20261224/README.md)　涵蓋 v4 定位重讀、v5 底圖配對重算、v6 疊圖及格轉框反例。

## REL5｜H v1.1 複審與四線視覺審查

[本輪入口](rel5_visual_review_plan/README.md) · [複審](rel5_visual_review_plan/REVIEW.md) · [原機 CPU](rel5_visual_review_plan/CPU.md) · [GPU 題面](rel5_visual_review_plan/GPU.md) · [同額驗收](rel5_visual_review_plan/ACCEPTANCE.md) · [回傳](rel5_visual_review_plan/RETURN.md) · [計畫 ZIP](vlm_rel5_visual_review_plan_v1.zip) · [SHA-256](vlm_rel5_visual_review_plan_v1.zip.sha256)

H v1.1 在已曝光歷史資料的讀格為 101/120。遠距換點新增 7 個單點、丟失 10 個，保留原 CTX。REL5 分開驗候選位置、正常窗拒答、多峰關係與五點精修。這是原機執行計畫，結果待回傳。

## REL4 自主找點 H 與 E0 複審

[詳細審查](rel4_h_review/README.md) · [公開統計重算](rel4_h_review/audit.txt) · [原機 CPU 補查](rel4_h_review/REPLAY.md) · [盲重播](rel4_h_review/replay.py) · [跨面板驗收](rel4_h_review/gate.py)

H v1 維持 TECHNICAL。E0 在每窗一換及 61 點覆蓋保護下，已有真值時最多同時換入 31 個七臂漏點。這是安全上限，模型自主找點成效仍未知。

## REL4 位置續查複審與無候選提示試驗

[詳細審查](rel4_proposal_followup/README.md) · [原機實驗](rel4_proposal_followup/NEXT.md) · [回傳清單](rel4_proposal_followup/RETURN.md) · [重算輸出](rel4_proposal_followup/audit.txt) · [原型與計畫 ZIP](rel4_proposal_plan_v1.zip) · [SHA-256](rel4_proposal_plan_v1.zip.sha256)

七臂漏掉 84 個可個別選入的遠點。模型請求為零，自主尋點未驗。保留 CTX，將歷史開發、未見驗證、提案與採納分開判讀。

## REL4 位置補查 A–C 複審與自主提案試驗

[詳細審查](relation_v4_position_review/README.md) · [下一輪 CPU 與條件式 GPU 計畫](relation_v4_position_review/NEXT.md) · [獨立核對](relation_v4_position_review/audit.py) · [輸出](relation_v4_position_review/audit.txt) · [盲端原型](relation_v4_position_review/controls.py) · [測試](relation_v4_position_review/test_controls.py)

保留 CTX。先核對兩個換入點夾住原峰的損失、遠點是否必要、同額採納。若有合格新題且 CPU 機會通過，再獨立驗證 VLM 全窗提案。

## REL4 結案複審與新位置提案

[審查與文獻補正](relation_v4_review/README.md) · [原機 CPU 任務與後續條件](relation_v4_review/NEXT.md) · [獨立核對](relation_v4_review/audit.py) · [輸出](relation_v4_review/audit.txt)

保留原 CTX，停止整組擴跑。先核對近失、全窗候選與固定名額下的採納上限。REL4 無新 VLM 答卷，現階段只建議歷史 CPU 補查。

## REL4｜真實五窗的同額標點組合

[REL3 複審](relation_v4/REVIEW.md) · [執行入口](relation_v4/README.md) · [原機計畫](relation_v4/PLAN.md) · [驗收](relation_v4/RETURN.md) · [計畫 ZIP](vlm_rel4_plan.zip) · [SHA-256](vlm_rel4_plan.zip.sha256)

REL3 完成歷史 CPU 診斷。停止 H18 擴跑，先查固定五窗下保留舊件與逐窗長件邊後還有多少可行空間。沒有合格的新真實題則只交 CPU 結果。

## REL3｜同額追加點與獨立事件判斷

[執行入口](relation_v3/README.md) · [CPU](relation_v3/CPU.md) · [GPU](relation_v3/GPU.md) · [驗收與回傳](relation_v3/RETURN.md) · [題庫規格](relation_v3/H18.md) · [計畫 ZIP](vlm_rel3_plan.zip) · [SHA-256](vlm_rel3_plan.zip.sha256)

可先開跑舊資料 CPU 核對和合成反例。先量純 ViT 尚有多少可改選空間，再決定是否擴至新資料。保留所有舊警報與定位。

## NIGHT17 後的 VLM 研究方向

[從 ViT 漏失定義 VLM 的任務](VLM_AFTER_NIGHT17.md)。先查 D0 之外的可救空間，再測同額候選中對獨立事件和重複背景的判斷。定位、排名與正式警報分開驗收，保留既有 REL2 判定。

## REL2｜歷史重播、保護敏感度、整框刪除與 CROSSCHECK1

[複審報告](relation_v2_review/README.md) · [獨立核對程式](relation_v2_review/audit.py) · [核對結果](relation_v2_review/public-check.txt)

歷史重播 H_PARTIAL。保留原警報，不放行自動刪框。固定的舊候選與 L61 下已達 4 件單點上限。優先檢查同框多格的候選供給，四視圖 MICRO4 與未見驗證仍待測。

## REL2｜五點精確定位與多峰辨識平行實驗（歷史 CPU 已回傳）

[執行入口](relation_v2/README.md) · [CPU](relation_v2/CPU.md) · [GPU](relation_v2/GPU.md) · [驗收](relation_v2/ACCEPTANCE.md) · [結果回傳](relation_v2/RETURN.md) · [工作表](relation_v2/jobs.csv) · [原型](relation_v2/code/) · [計畫 ZIP](vlm_rel2_plan.zip) · [SHA-256](vlm_rel2_plan.zip.sha256)

先分清 15 個差集單點中已命中與真正漏件的數量，逐框保護原長事件。舊答卷做選框、選格、選點獨立消融。新圖測字母與時間反轉、同峰不同中段，另以自然母框驗證。所有運算與結果回傳由原機執行。

## REL1｜ADD1、U350 歷史重播與四檔 DEV 複審

[審查報告](relation_v1_review/README.md) · [獨立核對程式](relation_v1_review/audit.py) · [核對結果](relation_v1_review/public-check.txt)

維持 LIMITED，保留 M2、母框與 P0。DEV 兩方向補中同一個單點，缺少可評估同框第二件短異常的機會。優先驗證已選格內的 MICRO 與長事件保護，暫不擴大推論。

## REL1｜MULTI1 後的 V1～V4 平行實驗（歷史計畫）

[審查](relation_v1/REVIEW.md) · [執行入口](relation_v1/README.md) · [CPU](relation_v1/CPU.md) · [GPU](relation_v1/GPU.md) · [驗收](relation_v1/ACCEPTANCE.md) · [原型](relation_v1/code/) · [回傳](relation_v1/RETURN.md) · [計畫 ZIP](vlm_rel1_plan.zip)

保留 M2 原分、母框與 P0。先查同額且保有既有長件時，候選能再涵蓋多少短件。新題把主峰與兩個候選放在同圖，另以五點近照驗證單點定位。只研究追加點，不更改既有 ADD1 規約。

## VLM 第二批定位實驗（歷史計畫）

[實驗計畫](localization_plan_20261226/README.md) · [計畫 ZIP](vlm_local2_plan_20261226.zip) · [並行工作表](localization_plan_20261226/jobs.csv) · [CPU 補查及程式修正](localization_plan_20261226/CPU.md) · [新視覺題](localization_plan_20261226/VIEWS.md) · [判定](localization_plan_20261226/ACCEPTANCE.md) · [ZIP 回傳](localization_plan_20261226/RETURN.md)

固定 M2 分數、母框與 P0，先比較每框最多一個第二點的 ADD1 和同額 HEIGHT。單峰試移、密集事件拆分和邊界精修各自驗長事件風險。原機執行，舊 U 只重播，不重問。

## VLM parallel1 結案與外審

[完整審查](parallel1_review_20261226/README.md) · [獨立核對](parallel1_review_20261226/audit.py) · [合成重播](parallel1_review_20261226/synthetic.py) · [彙總表](parallel1_review_20261226/results/)

維持 STOP_UNSAFE 與 M2 原分、母框、P0。U350 原生 VUS-PR 下降 3.06 個百分點。Bi 固定 α=.1 空框減少 110，漏報增加 126。下一步先固定框和定位名額，分開查全檔門檻與近照答點。

### 事前規格

[VLM 中央複查、換參考、區段定位、雙峰與降誤報](parallel_plan_20261224/README.md) · [並行工作表](parallel_plan_20261224/jobs.csv) · [共同評分](parallel_plan_20261224/PROTOCOL.md) · [回傳 ZIP](parallel_plan_20261224/RETURN.md)

## v6 審查背景

1. [交接 v2.0 草案](../vit_vlm/HANDOFF_v2.0-draft.md) → [v6 選格、參考與 Q1/Q2](../vlm_v6/cells6.py) → [格轉框](../vlm_v6/compose6.py) → [固定題](../vlm_v6/fixed6.py)。`99eefa6c` 是探索程式快照，不代表 Q3、整套合成驗收或 U350 已通過。
2. [v5 原始結果](../vlm_parallel_v5/results/gate.json) 與 [失敗紀錄](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-8020729442)：峰錯位 19/64。先比較兩個視圖、時間錯位與 NO_FEATURE，不能把缺少特徵直接等同於正常。合成分數不得代替真實 U350 結果。
3. [ViT 選格診斷](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m3-34-98049b44) 針對草案，並非 v6 程式逐格輸出。核對 `fits`、長框抽樣、缺尾格、部分覆蓋、同格多框，以及 Q2/Q3 保留預算。分別記錄格數、送題與實際模型請求數。

## 歷史版本與停止原因

|版本|計畫、程式|結果與回審|
|---|---|---|
|v1|[計畫](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7919313478) · [程式](../vlm_parallel_v1/code/)|[STOP_R、STOP_P](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939201516) · [複審](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939965997)|
|v2|[計畫](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7941557011) · [程式](../vlm_parallel_v2/)|[Z 通過，無放行方案](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7955350263)|
|v3|[計畫](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7992183221) · [程式](../vlm_parallel_v3/code/)|[STOP_PILOT](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7993874069) · [複審](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7994379403)|
|v4|[批次設計與程式](../reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tsb_ad/vlm_parallel_v4/README.md)|[STOP_SCREEN](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7997960115)|
|v5|[預登記](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-8005753066) · [程式](../vlm_parallel_v5/)|[STOP_NEW](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-8020729442)|

## 來源與邊界

研究分支 `99eefa6c` 的 `vlm_parallel_v1/v2/v3/v5`（各自獨立目錄）、`vlm_v6`、`vit_vlm` 與原審查分支 `15b85000` 的 `tsb_ad/vlm_parallel_v1` 至 `vlm_parallel_v4`，保留既有路徑。後者是計畫、審查與 v4 實作，非重複運行版本。舊文件中的 #123 及跨目錄相對連結屬原始快照，完整依賴和封存請依原研究分支及各輪說明取得。此 PR 不改動偵測器、ViT 的 P0/M2 基準或其封存。
