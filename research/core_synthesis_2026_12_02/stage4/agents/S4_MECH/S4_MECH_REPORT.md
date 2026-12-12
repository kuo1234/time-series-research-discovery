# S4_MECH｜視圖 nuisance whitening 機制研究

## 摘要
- 【事實】研究只涵蓋已曝光的 Stage-3 CONF2、PROTO/DEV-A 快取，以及受控 toy；**不構成獨立確認**。
- 【事實】CONF2 有 243 筆、9 個 base；LOBO 門檻由其餘 base 的 N0/N1 以 1% point-FAR 校準。
- 【事實】WS 上 NWP(λ=.1) 相對 BASE：VUS-PR −.189（95% base-bootstrap CI [−.237,−.147]）、weak local AP −.361。
- 【事實】同一比較的 point FAR +.100、false episodes/1k +1.524；33–60 與 61–120 點 halo FAR 分別 +.489、+.275。
- 【事實】縮減率 λ=.01/.5 未逆轉方向；λ=.5 提高 weak coverage，但 FAR 與長 halo 更高。
- 【事實】24 條既有 token 快取全命中、0 新 encode；兩組 toy 實驗實際執行 2,520 次 layer-12 CLIP MPS forwards。
- 【事實】toy 中 NWP 對形態／水平位移有時增益，但噪聲爆發及單點尖峰退化；單點尖峰 NWP 比 NW 更差。
- 【推論】本輪不支持「NWP 普遍降低異常周邊 halo」；在這份診斷集上，白化的長距離誤警代價明顯。
- 【假說】位置校正與 nuisance whitening 可能一併抑制有用的週期／形態差異；本研究未建立因果分解。

## 1. 範圍與方法

目的為檢驗相鄰重疊視窗中「同一內容、不同 patch 位置／上下文」的 token 差異能否作為 nuisance 協方差，並以其逆平方根白化改善 OEWK-P 距離。比較方法：

| 名稱 | 定義 |
|---|---|
| BASE / X12 | 原始 layer-12 token |
| W / W12 | 全域總協方差 ZCA |
| PW / PW12 | 先扣除每個 patch 位置平均，再做總協方差 ZCA |
| NW / NW12 | nuisance 協方差白化，不做位置平均校正 |
| NWP / NWP12 | 先做位置平均校正，再以 nuisance 協方差白化 |

CONF2 主比較為 BASE、W、PW、NWP；NWP 的主 shrinkage λ=.1，另測 .01、.5。視窗 240 點、stride 60、21 個 view；同一記錄所有方法使用相同 OEWK-P k=3、重疊排除與 point readout。CONF2 的每筆方法各自以「其他 8 個 base 的 N0/N1」校準 1% point-FAR 門檻，並以 base 為統計單位做 10,000 次 paired bootstrap。該 CONF2 是 Stage-3 已曝光診斷資料，不是新確認集。

Token 機制分析使用 12 條 PROTO-12 與 12 條 DEV-A UCR-linked 記錄的既有 layer-12 快取；沒有 cache miss，未額外 encode。Toy 使用 5 seeds × 4 個相位／振幅背景 × 5 種條件，共 100 組；每組 1,440 點、21 個 view。所有 toy 指標都依注入標籤計算，僅作受控反例／機制診斷。

本機 BASE 點分數與遠端保存的 `p_views` 錨點做 stitch parity：相關係數 .999999999986、MAE 3.63×10⁻⁸、最大絕對差 1.29×10⁻⁷。

## 2. CONF2：NWP 未改善總體操作點

下表為 WS 組 9 個 base 的平均值。weak local AP、weak coverage 衡量弱事件；strong coverage 與 SHIFT128 內部覆蓋衡量強事件；FAR 與 false episodes 是依其他 base 正常資料校準的操作點結果。

| 方法 | weak local AP | weak coverage @1% | strong coverage @1% | SHIFT128 inner64 | point FAR（1% 校準） | false ep./1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE | .4709 | .1678 | .8858 | .6204 | .0199 | .135 | .5505 |
| W | .3592 | .0402 | .9967 | .9867 | .0235 | .084 | .5208 |
| PW | .3325 | .4170 | .9998 | .9991 | .0958 | 1.653 | .5132 |
| NWP (.1) | .1100 | .1846 | .9528 | .9343 | .1201 | 1.659 | .3618 |

WS 中 NWP−BASE 的 base-paired bootstrap：

| 指標 | 差值 | 95% CI |
|---|---:|---:|
| weak local AP | −.3609 | [−.4570, −.2692] |
| VUS-PR | −.1887 | [−.2368, −.1469] |
| point FAR | +.1002 | [+.0738, +.1313] |
| false episodes/1k | +1.5239 | [+1.0545, +2.0769] |
| 33–60 點 halo FAR | +.4891 | [+.4154, +.5578] |
| 61–120 點 halo FAR | +.2748 | [+.2176, +.3327] |
| strong coverage | +.0670 | [−.0186, +.1619] |
| SHIFT128 inner64 coverage | +.3139 | [+.0709, +.5935] |

相對 BASE，WS 的 17–32、33–60、61–120 點 halo FAR 分別為 .2130/.0311/.0028；NWP 為 .8006/.5202/.2776。近端 9–16 點 halo 則由 .9554 降至 .9062，不能抵銷遠端誤警增加。NWP 同時提高 SHIFT128 覆蓋，但其強事件覆蓋差的 CI 跨 0；弱事件排序與校準 FAR 的損失較明確。

Shrinkage 敏感度沒有找到消除代價的 λ：

| NWP λ | weak local AP | weak coverage | point FAR | false ep./1k | 33–60 halo FAR | 61–120 halo FAR | VUS-PR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .01 | .1190 | .1751 | .1267 | 1.781 | .4765 | .3055 | .3627 |
| .1 | .1100 | .1846 | .1201 | 1.659 | .5202 | .2776 | .3618 |
| .5 | .1228 | .3423 | .1599 | 1.685 | .7786 | .4277 | .3235 |

三個 λ 相對 BASE 的 VUS-PR paired CI 均完全低於 0；point FAR、false episodes 在 9/9 base 均增加。λ=.5 的 weak coverage 較高，但不是免費增益，且長 halo 更嚴重。完整結果見 `conf2/summary.csv`、`conf2/metrics.csv`、`conf2/paired_bootstrap.csv`。

## 3. Token 協方差與 patch 最近鄰診斷

### 3.1 協方差成分

| 群組 | 位置平均方差／總 trace 中位數 | raw ΣN／總 trace | 位置校正後 ΣN／位置內殘差 | residual-content proxy／總 trace | nuisance top-5 eigenvalue share |
|---|---:|---:|---:|---:|---:|
| PROTO-12 (n=12) | .387 | .536 | .534 | .274 | .408 |
| DEV-A-UCR-linked (n=12) | .453 | .531 | .529 | .242 | .441 |

`ΣN` 是按重疊視窗同內容差值估計，`residual-content proxy` 是位置內殘差 trace 減去位置校正後 `ΣN` trace。兩者是操作性 proxy，**不是正交或因果方差分解**。在最大 nuisance eigenvector 的投影方向上，位置平均方差／token 投影方差中位數約 .72；該投影與影像 darkness 的 Pearson 中位相關接近 0（PROTO −.005；DEV-A .015），因此結果不支持把估計 nuisance 簡化成單一亮度方向，也不證明它與事件內容可分離。

### 3.2 Patch NN

label-aware patch NN 將 16 點 patch 欄位與標註事件相交定義為正例；每序列最多取 128 個 query views、400 個 reference views。相對 X12 的 patch AP 配對中位數差：

| 群組 | W12 | PW12 | NWP12 |
|---|---:|---:|---:|
| DEV-A-UCR-linked | +.076（12/12 正） | +.086（11/12 正） | +.087（11/12 正） |
| PROTO-12 | +.115（11/11 正） | +.112（11/11 正） | +.091（9/11 正） |

這只表示在抽樣到的 patch、已曝光標註及同序列 reference 下，異常 patch 的距離排序有時提高；不是時間序列檢出效能或獨立泛化證據。PROTO-12 的 HumanActivity 單點標註序列有 1 個標註點，但其 128 個均勻 query views 未抽到涵蓋正例的 view，故 patch AP 無法計算；因此 patch 表是 23 條而非 24 條。完整逐序列資料在 `patch_distance_contrast.csv`。

## 4. 受控 toy 與單點尖峰消融

NWP−BASE 在 20 個 seed×背景配對的平均指標差：

| toy 條件 | Δ AUC-PR | Δ VUS-PR | AUC 正／負配對 |
|---|---:|---:|---:|
| morphology cycle | +.087 | +.051 | 15 / 5 |
| noise burst | −.041 | −.030 | 2 / 18 |
| level shift | +.039 | +.008 | 12 / 8 |
| single spike（1 點） | −.535 | −.406 | 1 / 17 |

作為對照，W/PW 對 morphology cycle 的 AUC-PR 平均增量分別 +.125/+.123，對 level shift 為 +.181/+.198。這些結果呈現事件型態依賴：NWP 的增益並非普遍，單點尖峰是明確反例。

為檢查單點尖峰的差異是否來自位置校正，另以相同 20 組背景比較 NW（不做位置平均校正）與 NWP：

| 方法 | Δ AUC-PR vs BASE | 正／負配對 | Δ VUS-PR vs BASE | 正／負配對 |
|---|---:|---:|---:|---:|
| PW | −.305 | 3 / 11 | −.100 | 3 / 12 |
| NW | −.254 | 3 / 11 | −.085 | 4 / 11 |
| NWP | −.535 | 1 / 17 | −.406 | 1 / 17 |

NW−NWP 的直接差在 AUC-PR 平均 +.280（NW 較高 17/20 組），VUS-PR 平均 +.322（NW 較高 17/20 組）。這支持「位置校正可能加重此 toy 尖峰反例」作為後續可檢假說；樣本只涵蓋此生成器，不能推成真實資料因果結論。逐組數值見 `toy_nw_ablation.csv`。

## 5. 結論分級

- **【事實】** 在既有 Stage-3 CONF2 的 WS 組、base-wise LOBO 1% 操作點下，NWP(.1) 的 VUS-PR、weak local AP 下降，point FAR、false episodes 與 17–120 點遠 halo FAR 上升；9-base bootstrap 支持這些主要差異。
- **【事實】** λ=.01、.1、.5 都未消除上述整體折衷；較強 shrinkage 可以提高 weak coverage，但會伴隨更高 FAR／遠 halo。
- **【事實】** 24 組已快取 token 的 covariance 分析及 23 組可用 patch NN 診斷未額外 encode；受控 toy 共 2,520 次 layer-12 forward，沒有用已曝光資料冒充獨立確認集。
- **【推論】** 「用視窗差值估得的 ΣN 白化可降低週期性異常 halo」不受本次 CONF2 結果支持；對 nuisance 方向做幾何等化，可能把與異常有關的差異也一併放大或抑制。
- **【假說】** NWP 在單點尖峰上的額外損失可能來自位置平均校正與白化的交互作用；NW 對照顯示方向一致，但仍需不同 encoder、序列族群及預先註冊的真實資料測試。

## 6. 限制與重放

1. CONF2、PROTO 與 DEV-A-UCR-linked 均為已曝光研究資料；所有結果都是機制／開發診斷，不能宣稱獨立確認或無偏最終效能。
2. CONF2 只有 9 個 base；bootstrap 以 base 為單位但區間仍不代表跨來源外部泛化。指標和 λ 比較未作多重檢定校正。
3. 變換在每筆完整 token 集上無監督擬合，屬 transductive/self-reference 契約；結果不等於只用獨立正常訓練集時的效能。
4. 相鄰窗差值包含位置、上下文、渲染相位及可能的真實內容變化；故 ΣN 不能直接解讀為純 nuisance。
5. Toy 是刻意控制的週期訊號與少數注入型態；patch NN 另有 query 抽樣對單點事件失明的已知限制。
6. replay 命令、套件版本、權重／程式／輸入與結果雜湊見 `replay_manifest.json`。CONF2 重跑需遠端 Stage-3 快取與指定 CPU 環境；token 機制與 toy encoder 需本機 scratchpad venv、MPS 及已固定權重。
7. encode 配額 20,000 次；本研究 toy encode 共 2,520 次（12.6%），CONF2 為 CPU 快取評分，token 機制分析為 0 encode。兩筆 toy 與一筆 cached-token MPS 計時均已寫入本機及遠端 Stage-4 ledger。

主要重放入口：`conf2_nwp.py --lambda-sensitivity`、`token_mechanism.py`、`toy_nwp.py`、`toy_nw_ablation.py`。結果及逐序列 CSV 均保留於本目錄與 `conf2/` 子目錄。
