# I96 R1 — 研究計畫（工作版，隨結果更新）

- Issue：#96（承接 #91 R1；R2/R5 互補探索）。連結 #91、#94、#95。
- 分支：`research/i96-r1-temporal-refinement-2026-11-27`，起點 main `006768f3a4755e1f73277e050c13c026c4649181`。
- 只新增本目錄；#95 分支（`7affc7d`）僅作唯讀證據，重用的 helper 以「原路徑＋原 SHA＋sha256」登記於 `code/PROVENANCE.md`。

## 0. 先前證據對本題的約束

| 來源 | 對 R1 的含意 |
|---|---|
| E-CAUSE（`research/ecause_2026_11_14`） | 點異常增益的主因是 **token 有效時間跨度 16→4 點**（U：時間軸放大 ×4、不新增像素，+0.450 AP）；像素密度、窗口縮短、尺度讀出不是主因。tile 只對 ≤4 點事件有淨增益，64 點事件淨損失。B6 中層 token 與跨度可疊加。→ 高解析度 CLIP 證據**確實存在**，但取得它需要 4× encode 且失去長事件。 |
| ViT4TS 管線事實 | window 240、stride 60（≡12 mod 16）⇒ 每點被 4 個 view 以 4 種 patch 相位 {φ, φ+4, φ+8, φ+12} 覆蓋；stitch 已等效 4 點取樣，但每個 token 的時間支援仍是 16 點。→ R5（stride 8/4）只加密取樣、不縮窄支援；預期增益有限，需實測。 |
| #95 phase2 | OWN/OEWK weak local AP 0.646、point AP 0.828、VUS 0.816；數值 m4 kNN local 0.890 但強事件覆蓋 0.595；多尺度 kNN 局部 0.335。→ 主要指標：weak local AP + 強事件 guard + FAR。 |
| R3 / #95 | 共存遮蔽主要是正規化壓縮（共享視窗局部效應）；本題不再處理正規化（沿用 OWN 與 D1_SAFE 對照）。 |

## 1. 研究問題的可操作化

R1 的核心問題拆成三個可證偽的子問題：

- **Q1（訊號存在性）**：在 #94 夾具（弱事件與長強事件共存）上，真實的高時間解析度 CLIP token（4 點跨度 tile、R5 stride 縮小、相位位移）相對 240 點 token 是否有局部定位增益？代價是什麼？（0 訓練，Stage A）
- **Q2（無訓練精緻化能否取得）**：插值、raw-guided joint bilateral 等 training-free 重取樣能否接近 Q1 的上界？（理論上不能產生新資訊，作為必要控制）
- **Q3（R1 本體）**：以原始序列為 guide 的輕量 decoder，輸入 coarse CLIP token + raw guide，輸出 15×60 時間位置的特徵，以 normal-only 自監督（teacher = 時間對齊的 tile token）訓練，在 memory matching 前替代/補充 coarse token；是否 (i) 接近 teacher 的局部增益、(ii) 保住全局路徑的長事件 guard、(iii) 勝過 guide-only、coarse-only、shuffled/misaligned guide 與插值控制？

## 2. Stage A（0 訓練，探測）

夾具：#94 DEV 30 base（`i94_fixture.py`，DEV 種子 202612010001–10；CONFIRM 202612020001–10 不觸碰）。
條件：4 弱 × {BUMP64_a3, SHIFT128_a3, SPIKE4_a5} × {SAME, NEAR, FAR} + W/S 配對 + N0/N1 + BEN_LVL/BEN_AMP。
正規化：OWN（主），D1_SAFE（若涉及尺度則補）。記憶：OEWK（k=3、|i−j|>3），另報 M0 FIXED。

| 臂 | 定義 | encode 倍數 |
|---|---|---|
| BASE | OWN/OEWK/LMP（與 #95 封存逐值平價） | 1× |
| P | 僅 patch 尺度 | 1× |
| TINT | token 沿時間軸線性插值 15→60 後 OEWK（插值控制） | 1× |
| SHIFT4 | 每個 view 另加 +4/+8/+12 點起點的視窗（等 compute 相位控制） | 4× |
| R5s8 / R5s4 | patch-embed 水平 stride 8/4，位置編碼雙三次內插到 15×29 / 15×57 | ≈1×（token 數 ×2/×4） |
| TILE | 每 view 4 個 60 點 tile，時間軸最近鄰放大 ×4（E-CAUSE U）；15×60 token、4 點跨度 | 4× |
| JOINT(G⊕TILE) | 全局 token 插值到 60 欄與 tile token 串接後共同 kNN（特徵層） | 4× |
| ZFUSE(G,TILE) | 分數層融合對照 | 4× |

## 3. Stage B（R1 decoder，條件於 Stage A 結果）

- 輸入：coarse token（最終層，選配 B6 中層）＋ raw guide（同一畫布座標的 240 點、差分、選配 Haar/undecimated wavelet）。
- 輸出：15×60 精緻化 token（D 維或 PCA 降維），與 teacher tile token 以 cosine 對齊；加 coarse consistency（4 個 fine token 池化 ≈ coarse token）。
- 訓練資料：與評估種子、CONFIRM 種子完全分離的 normal-only 合成序列（新命名空間 `i96:`）與（選配）不參與評估的真實資料正常段；不讀任何異常標籤。
- 控制：guide-only、coarse-only、shuffled guide、misaligned guide（±8 點）、等容量 CNN（同樣 teacher）、TINT。
- 確認：候選凍結後才產生 `i96:` CONFIRM 種子；另做有限真實資料（Yahoo A3/A4、NAB）診斷，明標既有曝光。

## 4. 實際執行與偏離（2026-11-28 補記）

- Stage A 依計畫執行。`SHIFT4` 改成等算力的視窗 stride 15（81 個 view），以避免尾端相位缺漏；`TILE` 採 E-CAUSE U（最近鄰放大，不重繪）。強事件設計加入 `SPIKE4_a5`，位置三種全做。
- Stage B 依計畫執行（FULL/GUIDE/COARSE、MIS8/SHUF）。沒有加 coarse-consistency loss，也沒有用 B6 輸入（列為未測方向）。
- **事後追加**：
  - 只用正常序列訓練的 decoder 在 DEV 失敗（anomaly erasure）後，追加 `_AUG` 訓練資料：通用局部擾動，非 #94 事件庫，無標籤。
  - 收到文獻回報後，追加 Stage D training-free JBU／平滑控制（文獻 C1–C3）。
  - 兩者的超參數都預先固定，沒有用標籤調整。
- 真實資料檢查（Stage C）在候選未凍結時就先執行，作為已曝光資料上的取捨診斷，不作確認。
- CONFIRM 未產生，理由見 README §5。
