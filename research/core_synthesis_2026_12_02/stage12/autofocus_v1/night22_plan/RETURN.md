## 上一輪核對與本機接線

從以下預發布取得原名 ZIP 和外部 .sha256。將 ZIP 置於同一資料夾 prior，不需解壓。核對程式已固定三份外部摘要，直接讀公開匿名表，不載入 ZIP 裡的程式。Python 3.10+、NumPy 1.22+，不得用 -O。兩線共同的舊結果只需查一次。

- [night21_results_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-night21-cc18a6a9)
- [vlm_rel5_visual_review_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-rel5-visual-review-v1-53743b5a)
- [vlm_format_marker_review_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-format-marker-review-v1-53743b5a)

```bash
python3 -IB check.py ./prior > prior_check.txt
python3 -B -m unittest discover -v -p 'test_*.py'
```

上一輪範例輸出見 verified.txt。公開彙總可重算來源區間、配對、幾何及上限加總，無法以此重建私有推論或逐檔見證。若父版不一致，先記錄差異並停受影響項目，其他獨立工作可繼續。

## 新版實作與操作

原機建立與歷史帳冊分離的新目錄。在本計畫目錄執行下列單檔示意，private 與 work 均為原機私有路徑。j14.npy 是完整長度、單軸浮點的原生 NONE 曲線。第一個檔使用 NIGHT21 space21.save 的 t60、w60_l4 等鍵，三寬 4/8/12 層或僅三寬 L4。S22 由新 hook 建同形檔，單獨封模型及描述版本。舊快取不可冒充方向特徵。

```bash
mkdir -p work
python3 -IB background22.py private/energy.npz private/j14.npy work/R22.npz
python3 -IB background22.py private/signed.npz private/j14.npy work/S22.npz
python3 -IB background22.py private/energy.npz private/j14.npy work/R22_tail.npz --metric tail
python3 -IB background22.py private/energy.npz private/j14.npy work/R22_wrong.npz --wrong
```

輸出 both 為主曲線，240、960、no_short 為控制，另有 penalty、view、support 診斷。改用 --cap 16 或 256 補敏感度。原型不含私有轉接、整批排程、GPU 擷取、W22、接標、求解與推論發布。原機須依 PLAN.md 補齊並鎖定指令、臂及資料形狀。

## 盲封、統計與判決

1. S0 鎖版與輸入，S1 封所有 870 檔曲線、候選和實付結果，重播逆序和摘要一致。跨線的 LC1 候選可先單獨封發，不能看隔離端回報改主臂。S2 核時間、軸、鍵、配額及盲端未讀標記後再接標。先宣布缺件，再算已完成臂。所有臂需同樣分母，任何漏檔不得以部分平均冒充正式值。S22 缺件時不得改 R22 多重校正門檻。
2. 逐檔按 NIGHT21 原評分器、原生 NONE 和相同評分窗算 VUS-PR、AP、Standard-F1，檔均。原機 get_metrics 對 generate_curve 的 opt、250 門檻重算，差 ≤10⁻⁹。檢查負分、常數與端點，保留原評分窗。只有真值、窗、評分器、分數軸、dtype 及逐位元內容相同才可沿用舊原生分。報絕對分數與對 J14 差，另對 M2、R_FLOOR、控制臂。按來源排序，PCG64(16) 10,000 次成對整來源等機率有放回，各次總分除重抽檔數。95% 百分位區間，共用權重，雙側中心化檢定含等號與加一修正。兩主臂對 Full822 J14 作 Holm2，未完成臂以 p=1 保留家族。報勝平負、去各來源、去最大兩正來源及失敗檔分布。
3. 排名增量要求 Full822 至少 +.003，New472、New248、去 YAHOO、去 UCR 均正且勝錯欄。穩定另需主差下界 >0、Holm2 <.05、逐一去來源仍正、U350、純長、純短、混合、AP、Standard-F1 不退。Full822、U350 各自另列未四捨五入 >.70 與絕對 95% 下界 >.70。不能以配對顯著宣稱絕對達標。若排名提升但長件內部下降，列代價，不宣稱全面改善。
4. 警報按 Bi/CAP240 × .1/逐檔等 M2 點數四格，另列等框等點回退。每來源按相交邊、空框、漏件算作者 F1，再來源宏平均，重抽來源平均。對 M2 四格差下界均正、正常點嚴格少、空框不增、一對一及逐點不退，逐件接觸、平滑峰及原峰、長件覆蓋、原長邊及密集群零毛失才升級。對 J14 分列。原作無同協議收據記 NOT_RUN。
5. LC1 主定位 Full822 同原 20,550 點，對 O 精確單點淨增 ≥10、至少三來源正、去最大仍正、勝 L0 及同支出負控制，並通過 COMMON 的逐檔保護。正常嚴格減才可稱少付正常點。W22 僅探索。只有同一條主曲線通過排名與警報、且預封定位也過門檻才能聲稱全面改善。其餘按輸出分開保留基準。
6. 負測試至少覆蓋缺鍵、重覆鍵、全同分、尾窗重疊、錯欄、非有限值、錯一格、支持不足、提案重用、消失長邊、以淨增掩蓋毛失、上限拼接、表格分母或 SHA 變造。抽查每種規則至少一份見證，私有解全部獨立驗證。

## 專屬表

- cache.csv、strata.csv、reference.csv 列快取重用／新算／缺件與軸檢查、檔長×事件交集、參考數、零改分、污染、改分檔上限。
- ranking.csv、clusters.csv、paired.csv 列方法與面板、來源檔數、各指標和、絕對與配對區間、Holm、勝平負與去來源。top.csv 列相同前 1% 正常、長件內部與邊界的保留、進出、同分及逆序。
- alarm.csv、f1.csv 每來源逐格列實際支出、相交邊、空框、漏件、一對一與逐點 TP/FP/FN、事件和邊毛失。phase.csv、dense.csv、transfer.csv 分列平台控制、合成壓力、間隔限制與原窗／新窗轉移。所有公開數字可由分組表對帳。
- manifest 的 line 用 night22。打包後交 PR #128，預發布標籤建議 s12-vit-night22-原機提交短碼。

```bash
python3 -IB pack_return.py night22 ./public ./dist
python3 -IB ./public/verify_public.py ./dist/night22_results_v1.zip
(cd dist && sha256sum -c night22_results_v1.zip.sha256)
```

## 交付封包

每個公開資料夾設獨立 staging。只放清單內的匿名檔案。CSV 為 UTF-8、標頭唯一、每列帶 version,panel,arm,scope,units,missing,status。各表明列分母單位，無成績留一列 NA、NOT_RUN、INCOMPLETE、CAPACITY_LIMITED 或 TECHNICAL 並給 reason。不可只交正面結果。所有表先核分母、唯一鍵、同版來源合計和時序。

- 共用表 join.csv、flow.csv、reasons.csv、capacity.csv、paid.csv、guard.csv、source.csv、controls.csv，定義見 [COMMON.md](COMMON.md)。另交 jobs.csv、cost.csv，列每項預定、完成、缺件、跳過原因、CPU/GPU 裝置與用量、峰值記憶體、快取與重算、請求及 tokens、實際牆鐘。這兩張為結果表，不能用計畫工單替代。
- README.md 列入口、表格字典與限制。manifest.json 記 line、版本、父提交、原機提交、程式與資料摘要、預算、觀測數、狀態。deployment 必為 false。人工檢查匿名後才可設 privacy_reviewed 為 true。locks.json 記時區、初封、候選封、答卷／盲預測封、獨立核對、開標和所有變更，有 UTC 與 SHA-256。未封前故障須保留原日誌摘要和修正原因。
- environment.txt、commands.md、tests.txt、decision.md 分別交環境、可重播指令、正反測試與分項判決。另實作本輪 verify_public.py，以 Python 標準庫或列明依賴直接讀 ZIP 檢查 CRC、摘要、成員唯一、範圍、配對、加總和停止條件。check.py 僅重播上一輪，不可當本輪驗收。
- 新私有模型服務、原圖、原序列、個人路徑、權重、逐題原文、答卷、鍵對應、逐點定位座標、逐檔真值與求解見證留原機。公開僅匿名分組、無敏感資訊的驗收器和版本摘要。pack_return.py 只做包裝與基本格式拒收，不能自動判定匿名或科學正確性。
- 在全新目錄重讀成品、跑公開核對及變造拒收，確認完整後建立該線 GitHub Pre-release。上傳 ZIP 與外部 .zip.sha256 兩個資產，回下載逐位元核對，於原 PR 回報提交、連結、位元組、SHA-256、主要分母、通過／失敗／缺件及保留輸出。不要覆蓋歷史包或混用兩線結果。任何私有工件不隨公開 ZIP 上傳。
