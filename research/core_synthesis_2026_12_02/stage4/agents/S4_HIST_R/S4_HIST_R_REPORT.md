# S4_HIST_R｜以真實資料重審 R1–R6 與後續證據

## 摘要（11 行）

1. 歷史資料不支持一個跨異常尺度、資料來源與操作點都更好的 ViT4TS 變體。
2. Yahoo A3/A4 是已曝光的合成異常 benchmark，不是自然工業資料；NAB 長事件結果與 Yahoo 短點異常結果不可互換。[1][2]
3. 短點／短弱異常是視覺路徑的高風險區：數值 DIFF／短窗 kNN 常勝；patch 支援機制證據強，但主要來自合成介入。[1][3]
4. ViT4TS 仍可能在長事件、頻率或上下文排序保有範圍價值；此價值不等於事件定位、固定門檻下的召回或全面優越。[2][4]
5. #95 的弱局部恢復伴隨強事件與 joint recall 代價；Reviewer 接受局部訊號，不接受整體候選。[5]
6. #99 P3 的 FREQ/FREQX 是 frozen-CLIP、合成監督 adapter 的窄排序增量；WS 安全門檻未過，也沒有真實頻率異常驗證。[6]
7. #101 目前的 scalar τ(c) 代理未達識別門檻；這不等於所有序列層級校準皆不可能。[7]
8. #103 將已曝光合成 fixture 的 halo 主因指向 query-side 視窗 context；不能直接等同純 self-attention 因果或真實資料效能。[8]
9. Stage 3 的 29 條 UCR 真實異常序列上，原始 LMP 的平均 VUS-PR 高於融合候選；召回與誤報排序則不同。[4]
10. 建議論文以「記憶／視窗／讀出／校準的機制與適用邊界」為主軸，不以單一新 detector 為主張。
11. 本報告只重讀既有產物；沒有新 encode、訓練或重算，也未讀取 Stage 4 封存確認標註。

---

## 1. 範圍與判讀口徑

本報告依 Stage 4 歷史回顧任務，重審 R1–R6、#77、#95、#99、#101、#103 及 Stage 1–3，重點放在「哪些結論有真實資料支撐、支撐到哪個 estimand，以及應停止或重啟什麼」。沒有重新執行模型或 CPU 指標重算；數字沿用有版本與限制記錄的既有結果。

以下資料／指標標籤不可混用：

- **已曝光真實 benchmark**：Yahoo、NAB、NASA、UCR、TSB-AD-U 等都曾被讀取或用於選擇、診斷；不能再稱為本輪新的來源獨立確認。Yahoo A3/A4 是合成異常 benchmark；NAB 含 artificialWithAnomaly 與 realAdExchange 等不同來源／異常性質。[1][2]
- **合成機制 fixture**：適合隔離 patch 支援、尺度轉換、halo 或記憶效應；不能替代自然資料泛化。
- **半合成資料**：在真實正常背景注入合成事件，只能檢驗該背景與注入機制，並非真實異常標註。
- **排序與操作點**：VUS-PR／AP、weak-local AP、masked AP、event recall、point FAR、強事件 coverage、false episodes 回答不同問題。Matched-FP 使用測試標籤，僅作標註輔助診斷，不可當部署門檻。[2][4][5]
- **統計單位**：過往實驗分別以 base、序列、資料集或資料族群為單位；CI 與平均值不能跨報告直接合併比較。

ViT4TS/OEWK 的常見共同錨點為 frozen OpenCLIP ViT-B-16-plus-240、全序列 OWN detrend/min-max、240 點視窗／stride 60、多尺度 L/M/P 讀出與 overlap stitch；OEWK 以同序列非重疊視窗作第 k 鄰參照。各輪另有 M0/FIXED、單尺度、監督 adapter、訓練前綴或跨序列正常校準等差異，必須逐輪標明，不能只以「ViT4TS」概括。[2][3][4]

## 2. R1–R6：假說、資料證據與停止理由

| 路線 | 原假說／方法（依 #91 路線名稱） | 實際證據與真實資料讀法 | 判決 |
|---|---|---|---|
| **R1：時間精緻化** | 以 tile、局部 token、decoder 等提高短異常的時間解析度。 | #97 合成 DEV 中，縮短 token 名義時間支援對短點定位有明顯效果；Yahoo A3/A4 ≤4 點事件上，tile 優於 CLIP 自身對照，但仍低於 DIFF，對短窗數值 kNN 則依 benchmark 而較低或相當。NAB 中 40 條有事件序列以 >64 點長事件為主；LMP VUS-PR 0.453，高於 P-only 0.400、tile 0.275。JOINT 的 DEV 正增量被固定 score-fusion 對照大幅縮小，共同 reference 貢獻仍未識別；另有算術勘誤確認 `INDEP_VIEW` 的 V 格點逐值等於 TINT 與 TILE 兩個 OEWK 格點的平均，因此不可將該格點增益解讀為「全局＋tile 聯合表徵／共同記憶」。[3] | 保留「短 token 支援有助短事件」的受控機制結論；停止把 tile、JOINT、decoder 包裝成跨資料族方法。R5 stride 變體沒有真實資料驗證。 |
| **R2：wavelet／頻率 adapter** | 用頻域或多尺度訊號協助 frozen CLIP；以 adapter 學特徵修正。 | #99 P3 的 R4 adapter 以 896 維 token 產生小型殘差，注入 `x′=x+Δ`；P3 的 R4 訓練將 rank/tail loss、幾何保持與 VAL_BAL 對齊至推論 LMP，而不是 P 尺度 surrogate。這是 frozen CLIP、約 255k 可訓練參數、合成事件監督，不是 zero-shot；P3 實際採 C1=R4@α0.75。H3 新 seed 上 FREQ/FREQX VUS +0.157/+0.155，且勝過該輪自建數值／STFT／頻譜控制；但 WS 對 BASE weak-local AP −0.022、CI 下界 −0.066，未過 −0.05 安全界；BURST 無增量，事件外 FAR 7.1% vs BASE 4.1%。FREQX 仍是同生成器族的合成事件，不是真實頻率異常。[6] | 可保留為「真實頻率異常來源上的可否證假說」；停止宣稱安全替代、通用 adapter 或新穎特徵。不得把 P3 內部 arm 名稱 R4 誤認為 #91 的 R4 路線。 |
| **R3：異常遮蔽／尺度修正** | 強異常經全序列 min–max 壓縮弱異常；測試 robust quantile 等替代正規化。 | #93 在 30 個合成 base 上，強 spike 遠離弱異常時弱事件 ER/AP 下降；oracle 尺度回復約 98%（SPIKE4）／90%（REV16）損失。D1 robust quantile 對數個合成格可回復大部分損失，但 OEWK-REV16 沒過 guard，逐窗 min-max 更差；沒有真實資料結果。[9] 後續 #101 顯示 global renderer 壓縮可反向壓低遠背景，卻不是 halo 必要條件。[7][8] | 接受為合成管線失效與修復線索；拒絕把它擴成真實資料已驗證的 preprocessing 改進，或把 halo 全歸因 min–max。 |
| **R4：Predictive Context Memory** | 以預測／情境訊息改善記憶參照，降低強事件污染。 | 歷史中最接近的實測類比是 H-CM/context-matched donor memory：只在 6 個已曝光合成 DEV base 上重放。XTYPE-P 的 H1 halo uplift 相對 BASE 降 0.465 N0-IQR（6/6 同方向），但 weak recall −0.042、S-only 強覆蓋 −0.038、SHIFT128 中心 64 點 coverage −0.141；不是自然資料驗證，也不是完整 BoundarySupport 復現。[10][11] | 只保留「記憶內容能改變局部 halo」的窄機制證據。不能宣稱 R4 已在真實資料有效，也不能把 H-CM 類比當作與 #91 提案完全相同的方法。 |
| **R5：Anisotropic Overlapping Patch Embedding** | 以 patch embedding 水平 stride 8/4 增加時間欄位，取得重疊時間支援。 | #97 DEV 的 R5S8/R5S4 weak-local AP 相對 BASE_P 約 +0.009/−0.003，weak recall 約 +0.032/+0.033；VUS-PR 約 +0.011/+0.009。但 stride 同時改變位置編碼插值與 token 數。沒有 A3/A4/NAB 真實資料 R5 結果。stride 15 的多相位取樣也有 view coverage／reference 數等混淆；原 stride 60 stitch 已涵蓋四種 patch phase。[3] | 停止把輕微 DEV 增量視為真實短異常改善。若重啟，須用真實短事件 benchmark、同成本控制、固定讀出及合法操作點驗證；不可單靠更密 token 數下結論。 |
| **R6：context rarity／門檻轉移** | 以正常分數分布、phase 或序列情境估計門檻／稀有度，修正誤報。 | #92 normal-only 合成分數顯示 pre-stitch patch phase 差異；四視窗 stitch 後 phase 大致抵消。邊緣超額主要受單一 regime-switch 生成器影響；審查撤回「普遍生成器無關」及以 normal-only 結果推 AP/VUS 的說法。[12][13] #101 修正 fold 後，c1 ratio_q LOBO MAE 0.838，24/30 base 優於訓練均值常數，但 18 組臂／α／目標全未達識別 gate；目前 scalar τ(c) 建議停止，非「所有序列級校準不可能」。[7] | 分開「正常尾端幾何」和「異常排序」；不再 sweep scalar τ(c)。局部 halo 是時間支援問題，不能期待一個全序列純量代理解決。 |

## 3. #77、#95 與真實資料的早期訊號

### #77：凍結表徵含有局部資訊，但不是整體勝出

E-READ 在 Yahoo A3+A4 的內部 HOLD 上，以 B6 中層 token、OEWK、P-only 讀出得到相對現行方法 VUS-PR +0.160 [0.136, 0.186]；其餘 9 benchmark guard −0.066 [−0.092, −0.040]，ALL11 −0.025 [−0.047, −0.003]。把中層局部視角與現行方法融合，ALL11 VUS 僅 +0.009；ALL11 point AP −0.007，且融合算子已有先例。DIFF/Chronos 在 A3+A4 VUS 約 0.803/0.815，遠高於該局部 CLIP 候選。HOLD 是同來源族內切分、所有資料已曝光，不是來源獨立確認。[1]

這支持「凍結 CLIP 的特定中層／P-only 讀出可取用短點異常資訊」，但不支持「更換讀出就解決短事件」；也不應把 VUS 的容忍帶增益寫成 point AP 或可部署事件召回提升。

### #95：弱定位增益伴隨守衛損失，且 AP 名稱需看遮罩口徑

在 #95 Phase 2 DEV，RS_SOFT/OEWKg 相對 D1_SAFE/OEWK 的 weak-local AP +0.0816 [0.0412, 0.1205]，但 halo AP −0.0685、強事件 masked AP −0.0361、joint recall −0.1167。366 條 benchmark 序列的真實事件 AP 相對對照 −0.0407 [−0.0634, −0.0173]；Reviewer 接受局部恢復、否決整體候選。此處部分 REAL AP 是 masked AP，不等同一般 point AP；標籤定義的正常門檻也不能包裝成無標註部署結果。長事件退步或 normal-reference 污染的原因仍未識別。[5]

因此 #95 的正負結果都應保留：它證明局部定位有可量測取捨，不證明「強弱共存已解決」；也不因一輪候選被停就證明所有局部讀出方法無效。

## 4. #99、#101、#103 與 Stage 1–3 的交叉核對

### #99：Adapter 的頻率排序訊號不是自然頻率異常證據

P3 在全新 H3 seed 上，讀出對齊的 C1 相對 P-scale A4 提升 WS weak-local AP +0.084 [0.052, 0.119]；相對原 LMP，WS VUS −0.002 [−0.008, +0.003]，weak-local AP −0.022 [−0.066, +0.019]，安全規則仍失敗。FREQ/FREQX 排序有增量，但相同 FP 預算的 recall 不必然高於自建頻譜融合；FREQX 只是細微載波比外推。訓練、選 α 與 H3 均在合成事件族內。這是「頻率族值得做一次外部驗證」的理由，不是安全替代或真實異常確認。[6]

技術上 P3 不微調 CLIP backbone，也不把原始波形頻譜餵進推論 adapter：其名義數值 guide 在 P3 訓練與推論都置零，C1 是以 frozen CLIP token 為輸入、255,233 個可訓練參數的 CLIP-only 殘差 adapter（896 維 token 經 128 維 bottleneck 後投影回 896 維），以 `x′=x+αΔ(x,0)` 保留 anchor；殘差輸出層零初始化，故初始輸出等於原 token，α 只由 VAL 選擇。P3 R4 的訓練／驗證目標使用 LMP 對齊讀出。P2→P3 還同時更動幾何保持與 validation/readout 契約，故不能把相對 A4 的所有差異當成「純讀出對齊」單因子效果。[6]

### #101 與 #103：halo、renderer、門檻是不同層次

#101 在已曝光合成 DEV 的名目 1% 設定下，BASE_LMP WS ±8 外 FAR 4.84%；遠離強事件 ±240 外的條件 FAR 約 0.027%。誤報集中在強事件 halo，但不同 scorer 也改變 memory/reference/projection，因此 Reviewer 將機制定為 `HALO_DOMINATED / TEMPORAL_SUPPORT_ASSOCIATED / MECHANISM_NOT_FULLY_ISOLATED`。scalar proxy 未識別，不能說遠背景與 halo 是同一種全域尾端位移。[7]

#103 固定 renderer 的反事實分解，在 H1 把原 halo +5.03 N0-IQR 分成 renderer −1.34、query context +6.41、reference +0.08、交互 −0.12；6/6 base 的 query 項同號。WS SAME 的弱事件 hit 從 W 的 0.33 升至 0.92，但局部對比從 4.05 降至 2.27，故「弱 recall 上升」可能只是 halo 加分。這識別的是同視窗 query-side context；不能單獨歸因純 attention，也不能外推自然資料。[8]

Stage 2 另以配對 attention `key_block` 介入，在六個已曝光合成 DEV base 上，像素不變 token 平均距離縮減 71.8%，固定 reference 的 H1 LMP 配對效應縮減 86.0%；但後續可部署修補未證明優於 0-encode view exclusion，且全部資料仍是合成。機制路徑成立，不等於修補方法通過。[2]

### Stage 1–3：從合成方法篩選到真實 UCR 排序反轉

- **Stage 1**：核心是相對 context amplification、已測干預中的 leakage/coverage 取捨、oracle-assisted headroom；reviewer 勘誤明確指出，oracle 使用完美事件移除對照、不能稱部署通過，已測 trade-off 也不是普遍定理。[11]
- **Stage 2**：attention 路徑與部分 view-exclusion 訊號在合成新生成機制上可觀察；主要 H1 在 CONF2 判未重現：長事件 inner64／強覆蓋差各僅 3/9 base 為正、6/9 為零，雖 22 項規則中其餘 20 項通過。主要路線沒有真實／半合成資料驗證；局部增量伴隨長事件 coverage、false episodes 或不同實測 FAR 代價。[2]
- **Stage 3**：OAEF 主假說在以真實正常段注入合成事件的 CONF3_SEMI（6 base）未通過；在 29 條 UCR 真實異常序列上，原始 LMP 平均 VUS-PR 0.617、local AP 0.783，OAEF 為 0.486、0.652。OAEF 的事件召回 0.793 高於 LMP 0.414、FAR 0.018 低於 0.038，但 false episodes 0.670 高於 0.168；排序、召回、FAR 因此給出不同判決。UCR 是凍結後的確認，但樣本依標註選擇／裁切、來源有揭露重疊，不是完整 UCR 或來源完全獨立的泛化結論。[4]

Stage 3 的關鍵轉折不是「簡單數值融合總是好」：數值-only／融合在合成長水準事件上可補回 coverage，卻在真實 UCR 上讓平均排序下降；同時原 LMP 也不是每一操作點最優。方法必須在真實資料與正常校準契約下按資料組評估，而非由合成 fixture 的 VUS 單獨選型。[4]

## 5. 跨路線結論：短弱異常、長事件與 halo

### 短弱／點異常

ViT4TS 的 240×240 圖、15×15 patch token 中，一個 token 約涵蓋 16 點；1–4 點事件只佔 token 一小部分。E-CAUSE 的受控合成對比支持縮短有效時間支援可改善局部定位（確認種子點 AP +0.450），但對比亦改變畫布佔用，應稱為受控路徑上的時間支援證據，而非完全無混淆的純 patch-span 定理。[14] 真實 benchmark 面向，Yahoo A3/A4 短點異常上 DIFF／短窗 kNN 的 AP/VUS 往往勝；#77 中層局部視角只在局部讀出有範圍增益，ALL11／point AP 仍有代價。[1][3]

Q-B 在 65 條已曝光非 Yahoo 序列、109 個事件上支持 frozen CLIP 的限定 VUS/AP 價值，但事件最短 17 點，完全沒有 ≤16 點異常；逐事件 AUC 不優於 DIFF、Chronos 與短窗 kNN。事後 A240_RAW 在整體 VUS/AP 近乎追平，卻失去事件偵測／定位。故 Q-B 不能拿來反駁短點弱點，也不能簡化成「CLIP 沒有價值」。[15]

### 長事件與頻率／上下文

NAB >64 點事件（40 條序列）上，原始 LMP 的 masked AP 高於 tile/P-only；#99 合成 FREQ 顯示 L/M 尺度可幫頻率排序，但 BURST、WS 和事件外 FAR 有代價；Stage 3 更顯示 UCR 真實異常排序可能反轉。合理結論是上下文能提供長事件、頻率或形狀資訊，但同一分數也未必能定位事件、在正常閾值下維持 recall 或低 episodes。[3][4][6]

### Halo 與門檻

halo 的空間支援約跟 240 點視窗／overlap stitch 相關；全序列 renderer 壓縮方向相反，會降低遠背景分數。#103 query-side 分量大於 reference；#101 scalar τ(c) 未識別；Stage 3 的每序列／matched-FP 診斷則顯示工作點改變會翻轉 coverage 與 recall 判讀。[4][7][8] 所以不宜再將「min–max、attention、reference memory、threshold shift」揉成單一因果敘事，也不宜用單一 global τ 修補局部 halo。

## 6. 重啟建議與明確停止條件

1. **唯一值得保留的 adapter 重啟：真實頻率異常的來源獨立檢驗。** 先確認資料標註確實表示頻率／週期異常且有足夠資料組；凍結 P3 R4@0.75，對照 LMP、NUM、STFT／頻譜與同成本控制。主指標用 TSB-AD 官方 VUS-PR，另報逐組 AP、合法正常校準點的 WS recall、strong coverage、point FAR、false episodes。若 WS safety gate 再失敗，停止「安全替代」主張；若只在生成器同源合成有效，停止外推。
2. **Halo 的後續只能是來源獨立的機制／代價聯合驗證。** 固定 renderer、memory、scorer 與校準契約，分開介入 query mixing 與 reference；同時報局部 halo、長事件 inner coverage、弱事件 local contrast/recall、FAR 與 episodes。未拆 attention 與其他全窗運算前，只稱 query-context effect。
3. **短點異常的比較要以強數值基線為預設。** 同座標、同資料、同可用性比較 LMP/P-only、DIFF、raw subsequence kNN、MatrixProfile discord；無來源獨立確認前，把 Yahoo 結果標成已曝光 benchmark 探索。
4. **不建議重啟**固定等權融合、單純再縮小 stride、更多 tile/scale sweep、Morlet/STFT guide sweep、目前 scalar τ(c) 或未鎖定門檻 router。只有在先提出能區分現有強基線的可否證機制，並預先定出資料組級安全 gate 後才考慮新候選。
5. Stage 4 新確認資料應按 Stage 4 brief 封存；候選與程式凍結前不得讀標註、打分或渲染。此報告沒有接觸該確認資料。[16]

## 7. 結論分級

### 【事實】

- #97 的真實 benchmark 結果呈現短點 Yahoo 與長事件 NAB 的相反方向；R5 stride 8/4 只有合成 DEV 小幅增益，沒有真實資料結果。[3]
- #77 B6/OEWK/P 在 A3+A4 內部 HOLD 的 VUS-PR +0.160，但 guard −0.066、ALL11 −0.025；DIFF/Chronos 在 TARGET 顯著更高。[1]
- #95 局部 AP 增益伴隨強事件 masked AP、joint recall 代價；366 序列整體真實事件 AP 相對對照為 −0.0407，Reviewer 停止整體候選。[5]
- #99 P3 FREQ/FREQX VUS 增量為 +0.157/+0.155；WS weak-local safety gate 未過，資料仍為 synthetic-supervised。[6]
- #101 的 c1 scalar proxy 未達預登記識別門檻；#103 I1 合成 H1 halo 分解 query +6.41、renderer −1.34、reference +0.08、interaction −0.12。[7][8]
- Stage 3 UCR 29 條序列上，BASE_LMP VUS-PR 0.617 高於 OAEF 0.486；OAEF 事件 recall/FAR 較高，但 episodes 較多。[4]

### 【推論】

- 現有資料最支持「依異常時間支援、共存情境與工作點而變的能力邊界」，不支持單一跨來源優勝 detector。
- 短弱異常與長事件證據有部分互補；但目前 P-only、融合、context-matched memory、adapter、遮罩等已測方案都沒有同時保住局部弱事件、長事件 coverage、誤報與 episodes。
- Halo 的主導成分在已測合成 fixture 是 query-side 視窗 context；renderer 壓縮抵銷而非產生主要 halo。這仍不是純 attention 因果，也沒有自然資料外部效度。
- 最可辯護的論文主軸是凍結 ViT4TS 記憶／時間支援／query context／讀出／校準的受控分析，以及相對簡單基線的適用邊界。

### 【假說】

- 在來源未曝光、標註可信的真實頻率異常上，P3 readout-aligned adapter 可能保有排序增量；要同時通過弱事件安全與長事件／benign 守衛才有方法價值。
- 在更多、來源分組獨立的真實序列上，固定 renderer 的 query-context halo 可能延續，但效果大小及長事件代價尚未識別。
- 依事件支援或局部證據選擇 P/LMP 或數值路徑，可能比全域均值融合安全；歷史沒有建立可部署的 label-free router。

---

## 來源索引

1. `research/independent_review_2026_11_14/INDEPENDENT_REVIEW.md:6-22, 103-115`；`research/independent_review_2026_11_14/eread/EREAD_RESULT.md:3-5, 14-33`。
2. `research/core_synthesis_2026_12_02/stage2/STAGE2_REPORT.md:12-22, 63-83, 100-123`；`research/core_synthesis_2026_12_02/stage2/ERRATA_STAGE1.md:13-25`。
3. `research/i96_r1_temporal_refinement_2026_11_27/RESULTS.md:3-25, 69-84, 156-193`；`research/i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_1.md:5-30, 71-73`；`research/i96_r1_temporal_refinement_2026_11_27/reviews/R1_REVIEW_ERRATUM_2.md:9-21, 23-40`（INDEP_VIEW 算術勘誤）。
4. `research/core_synthesis_2026_12_02/stage3/STAGE3_REPORT.md:5-18, 103-147, 199-205`。
5. [#95 Phase 2 RESULTS.md @ `7affc7d8f179b61f20b0818812f8fb4d30b0a83f`](https://github.com/kuo1234/time-series-research-discovery/blob/7affc7d8f179b61f20b0818812f8fb4d30b0a83f/research/i94_weak_anomaly_rescue_2026_11_27/phase2/RESULTS.md)；`research/core_synthesis_2026_12_02/agents/A_history/A_HISTORY_REVIEW.md:72-78`（數字摘要與 Reviewer 限定）。
6. [#99 P3_RESULTS.md @ `4feb357`](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_RESULTS.md#L7-L11)（另見 `#L30-L67`、`#L100-L105`）；[p3_train.py](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/code/p3_train.py#L1-L5)（另見 `#L23-L46`、`#L63-L66`、`#L86-L100`）；[p3_score.py](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/p3/code/p3_score.py#L44-L60)；[adapter.py](https://github.com/kuo1234/time-series-research-discovery/blob/4feb357/research/i98_r2_wavelet_temporal_adapter/reviews/adapter_pilot/code/adapter.py#L28-L55)。
7. [#101 R6B reviewer erratum @ `b6bf5a5`](https://github.com/kuo1234/time-series-research-discovery/blob/b6bf5a5/research/i100_r6b_calibration_shift_2026_11_30/reviews/R6B_REVIEW_ERRATUM_1.md#L10-L20)（另見 `#L36-L58`、`#L95-L115`）；`research/core_synthesis_2026_12_02/agents/A_history/A_HISTORY_REVIEW.md:88-90`。
8. [#103 I1 README @ `9f23b91`](https://github.com/kuo1234/time-series-research-discovery/blob/9f23b91/research/i102_temporal_evidence_attribution_2026_12_01/README.md#L13-L23)（另見 `#L100-L141`）。
9. `research/i91_r3_anomaly_masking_2026_11_25/result/R3_RESULT.md:10-22, 28-59, 66-91`。
10. `research/core_synthesis_2026_12_02/agents/H2_ctxmem/H2_CTXMEM_REPORT.md:5-17, 42-54, 58-81, 137-145`。
11. `research/core_synthesis_2026_12_02/stage2/ERRATA_STAGE1.md:13-25`。
12. `research/i91_r6_context_rarity_2026_11_25/result/R6_STEP1_RESULT.md:5-18, 47-76, 90-116`。
13. `research/i91_r6_context_rarity_2026_11_25/reviews/R6_STEP1_REVIEW_ERRATUM_1.md:3-26, 51-55, 57-76`。
14. `research/core_synthesis_2026_12_02/agents/A_history/A_HISTORY_REVIEW.md:58-63`。
15. `research/qb_numeric_baseline_2026_11_21/QB_RESULT.md:8-9, 19-49, 51-82`。
16. `research/core_synthesis_2026_12_02/stage4/STAGE4_BRIEF.md:28-37, 54-59`。
