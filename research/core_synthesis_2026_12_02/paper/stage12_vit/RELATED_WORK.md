## II.　相關研究

只看前後幾秒的平穩訊號，一個尖峰可能顯得突兀。放回整天的紀錄後，這個尖峰卻可能只是每小時都會出現的正常動作。這個例子涉及兩種不同的資訊，觀察窗決定偵測器能看見多少細節，參考集合決定它把哪些形狀視為常態。即使兩者足以辨識突起，仍須決定何時發出警報，以及將檢查者引導到哪個位置。本節依這三個問題整理時間序列異常偵測（time-series anomaly detection, TSAD）與視覺模型的相關研究。

### A.　子序列比對與異常的時間尺度

子序列比對把「不尋常」定義成相對於其他片段的差異。Yeh 等人提出的 Matrix Profile，為每一個固定長度的子序列記錄它與最近鄰的距離。在同一序列內比對時，查詢片段本身及緊鄰的平移版本往往極為相似，因此須排除這些平凡匹配。距離特別大的片段即使不是全序列振幅最大的部分，也可能因缺乏相似樣本而成為異常候選 [4]。

這個定義把時間長度帶入了異常判斷。視窗太長，短暫偏離只占比較內容的一小部分。視窗太短，緩慢漂移又可能與許多局部平穩片段相似。Nakamura 等人的 MERLIN 在給定長度範圍內搜尋不同長度的異常子序列（discord），將原先必須先選定的長度納入搜尋 [5]。多個長度因此有兩種不同用途，一是找出最異常的片段及其長度，二是讓不同長度的觀察共同決定每個時間點的分數。前者輸出片段，後者還需處理跨尺度分數的可比性，以及同一時間點被多次觀察時的權重。

### B.　學習式偵測與零樣本設定

學習式方法也使用上下文，但對「關係異常」的定義不同。Anomaly Transformer 比較模型從資料學得的時間關聯與偏向鄰近時間點的先驗關聯，利用兩者的差異辨識異常 [6]。此處的參考來自模型學得的關聯結構，並非直接取出另一段最近鄰子序列。這項區別會影響使用者需要提供哪些歷史資料，以及更換資料來源時需要重新估計哪些參數。

預訓練模型則把部分學習移到目標資料集之外。MOMENT 彙整多個來源的時序資料，研究通用時序表徵在不同下游任務中的使用 [7]。TimeRCD 進一步以合成序列建立依賴上下文的異常標記，在預訓練時學習比較查詢片段及其周圍情境 [8]。後者說明，模型即使不使用目標資料集的標記，也可能已在其他資料上接受明確的異常監督。

因此，比較零樣本方法時需要分別說明預訓練時是否接觸異常標記、移轉到目標資料時是否更新權重、推論時能否利用整批測試資料。凍結編碼器只回答第二個問題的一部分。若方法從完整測試序列估計參考分布，某一時刻的分數就可能依賴其後才出現的觀察值。此類離線結果無法直接估計只准使用當下與過去資料的即時偵測表現。

### C.　從一維時間序列到二維表示

時間序列轉為二維資料後，鄰近像素的意義取決於轉換規則。Wang 與 Oates 使用格拉姆角場與馬可夫轉移場，將時間點之間的角度關係或狀態轉移編碼成影像，研究分類與缺值補全 [9]。TimesNet 則依多個週期將一維序列重排為二維張量，使模型能分別處理週期內與週期間的變化 [10]。兩者都建立二維結構，但前者的像素可代表一對時間點的關係，後者的位置取決於週期與相位。兩者都不同於直接以橫軸表示時間、縱軸表示數值的折線圖。

二維表示也使研究者得以重用在自然影像上預訓練的模型。VisionTS 將未來值預測轉為影像重建問題，使用視覺遮罩自編碼器補全未觀察區域 [11]。若要將此策略用於異常偵測，仍須界定何種誤差代表異常，以及如何比較不同時段的誤差。預測準確度本身不能回答異常是否排在正常點之前。

在多變量偵測中，另一項設計選擇是讓變量之間的關係出現在哪裡。VISTA 先分解時間序列，再透過時間自注意力形成二維相關矩陣，最後整合跨變量資訊 [12]。PRISM 則系統性比較多變量序列映射到多通道影像的方式 [13]。這些工作提示，評估視覺表示時，應說明影像的兩個軸與通道各自代表什麼。若像素同時描述多個時間點或變量，從局部影像差異還原到單一時間座標，還需要額外的歸因規則。

### D.　視覺預訓練、局部特徵與參考集合

Vision Transformer（ViT）將影像切成圖塊（patch），經線性投影後加入位置資訊，再以 Transformer 處理圖塊序列 [14]。對比式語言影像預訓練（Contrastive Language–Image Pre-training, CLIP）則以圖文配對作為對比學習的監督訊號，讓影像與文字表徵能在同一空間中比較 [2]。Cherti 等人使用 OpenCLIP 與公開的 LAION 資料研究預訓練規模與移轉表現 [15]。因此，ViT 描述網路如何處理影像，CLIP 描述圖文表徵如何學習，OpenCLIP 則提供可用於不同模型及權重的實作。僅使用影像編碼器取得圖塊特徵，與在推論時提供文字提示或要求模型生成答案，是不同的操作。

工業影像異常偵測提供了三種參考設計。PatchCore 從正常訓練影像擷取局部特徵，選取具代表性的子集建立記憶庫，再以最近鄰距離衡量測試區域的異常程度 [16]。WinCLIP 組合文字提示與影像、視窗及圖塊層級的表徵。其延伸版本 WinCLIP+ 另引入少量正常影像作為視覺參考 [17]。MuSc 則利用未標記測試影像之間的圖塊互評，依據局部樣式能否在其他影像中找到足夠相似的對應來辨識異常 [18]。三者對正常資料能否事先取得，有不同的要求。

將互評移到同一時間序列時，滑動視窗會產生額外的依賴。一個短事件可能隨著視窗移動而在多張圖中重複出現。若查詢與參考共享原始時間點，比對成功的可能是同一個事件，而非獨立出現的正常樣式。排除重疊可減少這類平凡匹配 [4]，卻無法排除相隔很遠但反覆出現的異常。反過來，罕見而正常的操作也可能缺乏近鄰。因此，參考集合的來源及排除規則，與採用何種距離函數同樣需要交代。

### E.　視覺式時間序列異常偵測

ITF-TAD 以連續小波轉換產生時頻圖，將多個表示彙整為影像，再使用 PatchCore 取得局部異常分數並映回時間軸 [19]。此方法不必重新訓練影像網路，但仍從訓練資料選取具代表性的特徵。這個例子說明，省去神經網路訓練並不意味著省去建立參考庫的資料需求。

與折線圖偵測最直接相關的是 He、Alnegheimish 與 Reimherr 的 ViT4TS [1]。該方法將滑動視窗繪成折線圖，從預訓練視覺編碼器取得圖塊特徵，在同一張特徵圖上以不同大小的鄰域進行平均池化。較小鄰域保留局部形狀，較大鄰域則整合相鄰圖塊。論文以調和平均說明融合，並將影像分數還原到時間軸。實作中的回投、融合及欄聚合順序會影響結果。

ViT4TS 的兩種參考策略尤其值得區分。一種先讓查詢圖塊在每個其他視窗內尋找最相似的圖塊，再跨視窗取距離中位數。論文主實驗採用的另一種策略，則先跨視窗建立逐位置的中位數參考圖，再對該圖尋找最佳匹配 [1]。由於最佳匹配位置可能隨參考窗改變，先匹配再彙整與先彙整再匹配通常不等價。重現或延伸此方法時，只說明採用餘弦距離與中位數，仍不足以確定實作。

本文區分論文說明、作者的兩版軟體 [20], [21] 與本地重播。論文的同圖多尺度改變池化鄰域，本文的時間多尺度則改變同一張圖所涵蓋的樣本數。前者保留圖上的時間跨度，後者同時改變局部細節、上下文與可用參考窗。第 IV-D 節交代實際比較的版本。

VETime 從另一方向處理時間對齊。該方法將序列折疊成影像，再將視覺圖塊特徵對齊一維時序表徵，結合異常視窗對比學習與自適應多模態融合。其零樣本評估建立在來源端合成資料的預訓練上 [22]。相較於直接將圖塊分數映回時間軸，這類方法在特徵融合之前就需要建立跨模態對應。因此，對齊方式、是否有獨立時序表徵及異常監督的來源，應分開比較。

上述方法也顯示「多尺度」一詞需要更精確的定義。以固定圖寬的折線圖為例，若將每張圖涵蓋的樣本數加倍，同一段短事件在橫軸所占的寬度約減半。若只把滑動步長減半，事件在每張圖上的寬度不變，改變的是它被觀察的次數與所在位置。圖內池化 [1] 則在既有影像上改變特徵整合範圍。讀取不同深度的網路層又是另一種操作，因為輸入的時間範圍和取樣次數都可以保持不變。要判斷改變時間涵蓋範圍是否有益，可把同樣數量的影像分配給不同窗長，並與只加密單一窗長的配置比較。即便影像數相同，特徵擷取、儲存與比對的成本仍應另計。

### F.　視覺語言模型的判讀、定位與解釋

視覺語言模型（vision-language model, VLM）可以直接搜尋異常，也可以在上游偵測器提出候選後再判讀。VisualTimeAnomaly 將評估區分為點異常、區間異常與變量層級異常，並納入不規則取樣 [23]。對於同一張圖，判斷是否存在異常、指出發生時間及辨認涉及的變量，分別需要不同的輸出。尤其在不規則取樣下，相同的樣本索引差未必對應相同的實際時間差。

同一個「定位」問題可以要求模型回傳新區間、從既有區間選一點，或決定是否保留原點。若原始分數和警報集合固定，後兩種操作的評估單位應是事件是否被指定位置命中。

在候選覆核方面，He 等人的 VLM4TS 同時提供整段序列的圖像與 ViT4TS 提出的文字區間，請模型確認或拒絕候選，也允許補提漏掉的區間 [1]。允許全域搜尋與限定在原候選附近調整，代表兩種不同的召回條件。若所有可選位置都落在事件之外，局部修正即使每次都做出最佳選擇，也無法找回該事件。反之，允許新增候選時，則須同時計入多找回的事件、額外誤報及檢查成本。

不同研究對模型適應的要求也不相同。MLLM4TS 將多通道折線圖納入多模態架構，保留部分網路權重並調整位置嵌入與層正規化參數 [24]。ViTs 則針對長度不同的服務指標序列縮放圖像，並利用生成的圖文對分階段訓練模型 [25]。前者處理跨通道資訊，後者處理變長輸入。兩者都不能直接當作未調整權重、只改提示內容的對照。

解釋品質也必須與時間定位分開評估。VisAnomBench 透過多個模型生成候選解釋並依獎勵選取，再用於 VisAnomReasoner 的微調 [26]。TRACE 則以平行座標表示多變量軌跡，利用正常參考做視覺偵測，並以視覺語言模型對可能涉及的變量排序 [27]。在已知事件位置後排出相關變量，不等於從完整序列中找出事件。文字說明與標記相符，也不能單獨證明所述因素就是異常的因果來源。

近期的 Vista 也將多變量時序的提案與覆核分開。它以統計篩選提出區間及相關通道，再由語言模型檢查候選。作者將第一階段覆蓋視為後續召回的限制 [28]。本文關心的是更窄的問題。即使保留一個足以涵蓋事件的警報，有限的候選位置仍可能全部落在事件外。評估時應分開記錄模型看到的範圍與允許輸出的位置。即使能看到框外，若採納位置限於原框，仍無法命中完全落在框外的事件。

### G.　逐點排名、區間警報與事件定位的評估

若一個長事件被切成多個警報，逐點覆蓋率可能很高，使用者卻必須重複處理同一件事。Tatbul 等人提出的區間精確率與召回率框架，可分別考慮是否偵測到事件、重疊範圍、命中位置，以及一個事件對應多個預測區間的情形 [29]。Huet 等人的 affiliation 指標則以真實事件劃分局部區域，在各區域中評估預測與事件的時間距離，並以隨機預測作為解讀距離的參照 [30]。前者讓應用決定如何重視重疊和碎片化，後者著重預測在事件附近的相對位置。

另一種常見做法是點調整（point adjustment）。當預測碰到一段真實事件時，將該段其餘時間點也視為命中。Kim 等人指出，這種依真值修改預測的計分程序可能大幅高估偵測能力，甚至讓隨機分數得到很高的表現 [31]。若應用只要求每件事件至少告警一次，較直接的方式是明確報告曾被觸及的事件比例，另行列出誤報與事件內實際覆蓋情形，避免將一次觸及解讀為全段定位正確。

Paparrizos 等人提出的曲面下體積（volume under the surface, VUS）指標將不同分數門檻與事件邊界緩衝幅度納入評估。其中 VUS-PR 在精確率與召回率（precision–recall, PR）的關係之外，再整合不同緩衝尺度下的表現，以減少結果對單一容差的依賴 [32]。Liu 與 Paparrizos 建立的 TSB-AD 基準收錄 870 條單變量與 200 條多變量序列，並推薦以 VUS-PR 評估偵測分數。為降低檔案數較多的來源支配整體結果的風險，該基準在建立單變量評估集時另做取樣 [3]。基準庫的規模、實際採用的評估子集，以及曾用於方法選擇的資料範圍，仍須分別報告。

VUS-PR 可以比較連續分數，卻不會替應用選定警報門檻。若兩種後處理保留完全相同的逐點分數，只改變每段警報內的候選位置，兩者的 VUS-PR 必然相同，精確命中的事件卻可能不同。反過來，增加候選位置也可能提高命中數，卻沒有改善每次檢查的效率。因此，逐點排序宜搭配固定操作條件下的空警報數、誤標正常點比例，以及固定候選名額下的事件命中。對全正常序列，沒有正例可供評估排序，仍可直接觀察是否發出警報及其持續時間。

樣本如何構成也會影響比較。Wu 與 Keogh 指出，異常密度與標記品質可能使基準上的差異難以解讀 [33]。Schmidl 等人將合成資料調參與評估分開說明，並依異常類型及資料特性檢視不同方法的表現 [34]。這些研究提示，平均成績需要搭配各類事件的分母。即使兩組檔案數相近，若單點事件集中於其中一組，整體單點命中率就主要反映該組的表現。

Sørbø 與 Ruocco 討論了事件長度和時間容差如何影響評估，其中相同的容差對含有許多短事件的資料可能格外有利 [35]。因此，本文以直接落在事件內為主要定位終點，另定義近命中及建議小窗相交，以免混用不同容差。第 VI-C 節再用既有的兩個子集，檢查檔案、事件和候選名額的分布如何影響結論。

### H.　與既有研究的差異：從候選覆蓋到名額上限

**觀察尺度與觀察次數。** MERLIN [5] 搜尋不同長度的異常子序列，ViT4TS [1] 在一張圖上改變池化鄰域，VETime [22] 將視覺與時序特徵對齊。本文研究的是固定圖片額度如何分配：將圖片用於不同時間跨度，或在同一跨度增加起點。圖塊比對借鑑 MuSc [18] 的未標記樣本互評，並沿用同序列排除平凡匹配的原則 [4]。因此，表 II 的比較對象是兩種分配與讀出配置，不是上述方法在不同資料集上的表列成績。

**提案覆蓋與輸出範圍。** Vista [28] 分別檢查提案和擴大脈絡後的事件覆蓋，並指出上游提案對召回的限制。VLM4TS [1] 允許根據全圖補提區間。本文將觸及限定為事件與原警報相交。擴大可見脈絡可以提供判斷線索，但只有放寬輸出範圍才可能命中框外事件。新增警報後須重建相交關係與名額上限。

**固定數量的選點。** 用全序列中分數最高的 K 個時間點評估精確率（Precision@K）已有先例 [32], [35]。Rewicki 等人的 UCR score 取整條序列的最高分位置，檢查是否落在單一真值事件向兩端放寬的範圍內 [36]。時空異常偵測亦曾以排名前 K 的結果評估精確率和召回率 [37]。影像定位中的 Pointing Game 則取注意力圖最高點，檢查它是否落入指定類別的任一實例 [38]。本文在每個預測框內分配檢查名額，要求選點直接落在事件內，跨框重複命中同一事件只計一次。即使總名額相同，逐框分配仍可能改變可命中的事件數。

**匹配與可達上限。** 區間精確率與召回率可按重疊與多重對應給分 [29]，affiliation 衡量局部時間距離 [30]，事件式評估亦可逐件去重 [3]。在音訊事件評估中，mir_eval 已使用最大匹配，將已報出的時間點與容差內的參考點一對一配對 [39]。本文另問，若尚未指定框內位置，允許依真值在每框任選一個整數點，最多能同時命中多少相異事件？第 V-F 節將此上限連結到區間的一對一配對。

本文的貢獻是在凍結視覺編碼器的時序偵測流程中，先在同一組警報內估計每框任選一點的真值上限、交換選峰曲線，再於另一組逐框名額相同的多峰對照中評估有限位移。這些比較分開量測事件覆蓋、名額限制與選點差距。固定數量選點與最大匹配均沿用既有觀念。

## 全文參考文獻

[1] Z. He, S. Alnegheimish, and M. Reimherr, “Harnessing Vision-Language Models for Time Series Anomaly Detection,” *Proc. AAAI Conf. Artif. Intell.*, vol. 40, no. 26, pp. 21690–21698, 2026, doi: 10.1609/aaai.v40i26.39319. Supplementary material, [arXiv:2506.06836v2](https://arxiv.org/pdf/2506.06836v2).

[2] A. Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” in *Proc. Int. Conf. Mach. Learn.*, PMLR, vol. 139, 2021, pp. 8748–8763. [Online]. Available: <https://proceedings.mlr.press/v139/radford21a.html>

[3] Q. Liu and J. Paparrizos, “The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark,” in *Advances in Neural Information Processing Systems*, vol. 37, 2024, pp. 108231–108261, doi: 10.52202/079017-3437.

[4] C.-C. M. Yeh et al., “Matrix Profile I: All Pairs Similarity Joins for Time Series: A Unifying View That Includes Motifs, Discords and Shapelets,” in *Proc. IEEE 16th Int. Conf. Data Mining (ICDM)*, 2016, pp. 1317–1322, doi: 10.1109/icdm.2016.0179.

[5] T. Nakamura, M. Imamura, R. Mercer, and E. Keogh, “MERLIN: Parameter-Free Discovery of Arbitrary Length Anomalies in Massive Time Series Archives,” in *Proc. IEEE Int. Conf. Data Mining (ICDM)*, 2020, pp. 1190–1195, doi: 10.1109/icdm50108.2020.00147.

[6] J. Xu, H. Wu, J. Wang, and M. Long, “Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy,” in *Proc. Int. Conf. Learn. Represent.*, 2022. [Online]. Available: <https://arxiv.org/abs/2110.02642v5>

[7] M. Goswami, K. Szafer, A. Choudhry, Y. Cai, S. Li, and A. Dubrawski, “MOMENT: A Family of Open Time-series Foundation Models,” in *Proc. Int. Conf. Mach. Learn.*, PMLR, vol. 235, 2024, pp. 16115–16152. [Online]. Available: <https://proceedings.mlr.press/v235/goswami24a.html>

[8] T. Lan et al., “Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy,” in *Proc. Int. Conf. Mach. Learn.*, PMLR, vol. 306, 2026, pp. 62494–62529. [Online]. Available: <https://proceedings.mlr.press/v306/lan26b.html>

[9] Z. Wang and T. Oates, “Imaging Time-Series to Improve Classification and Imputation,” in *Proc. Int. Joint Conf. Artif. Intell.*, 2015. [Online]. Available: <https://arxiv.org/abs/1506.00327v1>

[10] H. Wu, T. Hu, Y. Liu, H. Zhou, J. Wang, and M. Long, “TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis,” in *Proc. Int. Conf. Learn. Represent.*, 2023. [Online]. Available: <https://arxiv.org/abs/2210.02186v3>

[11] M. Chen, L. Shen, Z. Li, X. J. Wang, J. Sun, and C. Liu, “VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters,” in *Proc. Int. Conf. Mach. Learn.*, PMLR, vol. 267, 2025, pp. 8979–9007. [Online]. Available: <https://proceedings.mlr.press/v267/chen25be.html>

[12] S. Chin et al., “VISTA: Unsupervised 2D Temporal Dependency Representations for Time Series Anomaly Detection.” arXiv:2504.02498v1, 2025. [Online]. Available: <https://arxiv.org/abs/2504.02498v1>

[13] M. Smendowski, K. Faber, P. Nawrocki, N. Japkowicz, and R. Corizzo, “PRISM: Powerful Time Series to Image (TS2I) Representations for Multivariate Anomaly Detection.” arXiv:2608.03926v1, 2026. [Online]. Available: <https://arxiv.org/abs/2608.03926v1>

[14] A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” in *Proc. Int. Conf. Learn. Represent.*, 2021. [Online]. Available: <https://arxiv.org/abs/2010.11929v2>

[15] M. Cherti et al., “Reproducible scaling laws for contrastive language-image learning,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.*, 2023, pp. 2818–2829, doi: 10.1109/CVPR52729.2023.00276.

[16] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, “Towards Total Recall in Industrial Anomaly Detection,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.*, 2022. [Online]. Available: <https://arxiv.org/abs/2106.08265v2>

[17] J. Jeong, Y. Zou, T. Kim, D. Zhang, A. Ravichandran, and O. Dabeer, “WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.*, 2023. [Online]. Available: <https://arxiv.org/abs/2303.14814v1>

[18] X. Li, Z. Huang, F. Xue, and Y. Zhou, “MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images,” in *Proc. Int. Conf. Learn. Represent.*, 2024. [Online]. Available: <https://arxiv.org/abs/2401.16753v1>

[19] N. Namura and Y. Ichikawa, “Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models.” arXiv:2408.14756v1, 2024. [Online]. Available: <https://arxiv.org/abs/2408.14756v1>

[20] ZLHe0, “VLM4TS, vision screening and evaluation code, revision 0be0fc5.” GitHub, 2025. Accessed: Dec. 26, 2026. [Online]. Available: <https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa/src>

[21] ZLHe0, “VLM4TS, ViT4TS class and experiment driver, revision 8ab8c16.” GitHub, 2026. Accessed: Dec. 26, 2026. [Online]. Available: <https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879/src>

[22] Y. Yang et al., “VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection,” in *Conf. Neural Inf. Process. Syst.*, 2026. [Online]. Available: <https://arxiv.org/abs/2602.16681v4>

[23] X. Xu, H. Wang, Y. Liang, P. S. Yu, Y. Zhao, and K. Shu, “Can Multimodal LLMs Perform Time Series Anomaly Detection?” in *Proc. ACM Web Conf.*, 2026, pp. 5392–5403, doi: 10.1145/3774904.3792376.

[24] Q. Liu, S. Heshmati, Z. Mai, Z. Abraham, J. Paparrizos, and L. Ren, “MLLM4TS: Leveraging Vision and Multimodal Language Models for General Time-Series Analysis.” arXiv:2510.07513v1, 2025. [Online]. Available: <https://arxiv.org/abs/2510.07513v1>

[25] Z. Wang et al., “ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts.” arXiv:2510.04710v1, 2025. [Online]. Available: <https://arxiv.org/abs/2510.04710v1>

[26] X. Zhou, M. Wahed, T. Yu, C. Brif, and I. Lourentzou, “Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection.” arXiv:2605.30344v3, 2026. [Online]. Available: <https://arxiv.org/abs/2605.30344v3>

[27] S. Mishra, A. Chattopadhyay, H. Schotten, D. Stricker, and J. Rambach, “TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series.” arXiv:2612.10987v1, 2026. [Online]. Available: <https://arxiv.org/abs/2612.10987v1>

[28] Y. Wang et al., “Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection.” arXiv:2612.12423v1, 2026. [Online]. Available: <https://arxiv.org/abs/2612.12423v1>

[29] N. Tatbul, T. J. Lee, S. Zdonik, M. Alam, and J. Gottschlich, “Precision and Recall for Time Series,” in *Advances in Neural Information Processing Systems*, vol. 31, 2018. [Online]. Available: <https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html>

[30] A. Huet, J. M. Navarro, and D. Rossi, “Local Evaluation of Time Series Anomaly Detection Algorithms,” in *Proc. 28th ACM SIGKDD Conf. Knowl. Discov. Data Mining*, 2022, pp. 635–645, doi: 10.1145/3534678.3539339.

[31] S. Kim, K. Choi, H.-S. Choi, B. Lee, and S. Yoon, “Towards a Rigorous Evaluation of Time-Series Anomaly Detection,” *Proc. AAAI Conf. Artif. Intell.*, vol. 36, no. 7, pp. 7194–7201, 2022, doi: 10.1609/aaai.v36i7.20680.

[32] J. Paparrizos, P. Boniol, T. Palpanas, R. S. Tsay, A. Elmore, and M. J. Franklin, “Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection,” *Proc. VLDB Endow.*, vol. 15, no. 11, pp. 2774–2787, 2022, doi: 10.14778/3551793.3551830.

[33] R. Wu and E. J. Keogh, “Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress.” arXiv:2009.13807v5, 2022. [Online]. Available: <https://arxiv.org/abs/2009.13807v5>

[34] S. Schmidl, P. Wenig, and T. Papenbrock, “Anomaly Detection in Time Series: A Comprehensive Evaluation,” *Proc. VLDB Endow.*, vol. 15, no. 9, pp. 1779–1797, 2022, doi: 10.14778/3538598.3538602.

[35] S. Sørbø and M. Ruocco, “Navigating the metric maze: a taxonomy of evaluation metrics for anomaly detection in time series,” *Data Mining and Knowledge Discovery*, vol. 38, no. 3, pp. 1027–1068, 2024, doi: 10.1007/s10618-023-00988-8.

[36] F. Rewicki, J. Denzler, and J. Niebling, “Is It Worth It? Comparing Six Deep and Classical Methods for Unsupervised Anomaly Detection in Time Series.” arXiv:2212.11080v3, 2023. [Online]. Available: <https://arxiv.org/abs/2212.11080v3>

[37] M. Zhang, T. Li, H. Shi, Y. Li, and P. Hui, “A Decomposition Approach for Urban Anomaly Detection Across Spatiotemporal Data,” in *Proc. 28th Int. Joint Conf. Artif. Intell.*, 2019, pp. 6043–6049, doi: 10.24963/ijcai.2019/837.

[38] J. Zhang, Z. Lin, J. Brandt, X. Shen, and S. Sclaroff, “Top-Down Neural Attention by Excitation Backprop,” in *Computer Vision – ECCV 2016*, 2016, pp. 543–559, doi: 10.1007/978-3-319-46493-0_33.

[39] mir_eval contributors, “mir_eval, version 0.8.2, util.match_events.” GitHub, 2025. Accessed: Dec. 26, 2026. [Online]. Available: <https://github.com/mir-evaluation/mir_eval/blob/8db0b3812e2032544c1fc00d02d4256cab043f3d/mir_eval/util.py#L644-L691>

[40] O. Ledoit and M. Wolf, “A well-conditioned estimator for large-dimensional covariance matrices,” *Journal of Multivariate Analysis*, vol. 88, no. 2, pp. 365–411, 2004, doi: 10.1016/S0047-259X(03)00096-4.

[41] A. Kessy, A. Lewin, and K. Strimmer, “Optimal whitening and decorrelation,” *The American Statistician*, vol. 72, no. 4, pp. 309–314, 2018, doi: 10.1080/00031305.2016.1277159.

[42] The DATUM Lab, “TSB-AD leaderboard and evaluation tracks, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/docs/static/leaderboard/TSB-AD-updated.html>

[43] The DATUM Lab, “Univariate benchmark runner, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/Run_Detector_U.py>

[44] The DATUM Lab, “KNN-MeanRef implementation, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/KNN_MeanRef.py>

[45] The DATUM Lab, “DualRefKNN implementation, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DualRefKNN.py>

[46] The DATUM Lab, “DR-kNN implementation, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/DRkNN.py>

[47] The DATUM Lab, “MSGeomAD implementation, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/MSGeomAD.py>

[48] The DATUM Lab, “VETime univariate inference implementation, TSB-AD, revision 4df77fb5.” GitHub, 2026. Accessed: Dec. 29, 2026. [Online]. Available: <https://github.com/thedatumorg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/VETime.py>
