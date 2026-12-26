# 凍結視覺編碼器的多尺度時間序列異常偵測：從逐點排序到事件定位

**Stage 12｜ViT 論文工作稿 v3｜2026-12-26**  
資料範圍：已封存的 M2 對照與並行第一、二批。文中的 E 編號對應[證據索引](EVIDENCE.md)，不代替文獻引用。數字引文對應文末書目。第三批與 VLM 不納入本稿結果。

## 摘要

將時間序列畫成折線圖後，同一段異常在不同視窗中可能呈現為一個突起，也可能只是長期趨勢中的細節。我們研究在不微調視覺編碼器的條件下，能否藉由改變觀察尺度，讓異常時間點在整條序列中的排名更靠前。我們以凍結的 CLIP 視覺編碼器比較同一序列內互不重疊的視窗，並依各尺度分數的集中程度融合逐點證據。在已用於方法開發的 TSB-AD-U 350 檔上，多尺度方法的平均 VUS-PR 為 0.677520，高於逐檔圖片數相同的單尺度對照 0.647338，差值為 3.018 個百分點（來源整群重抽 95% 區間 0.885 至 5.629）。然而，在固定警報規則下，13,640 件短事件中有 1,907 件被警報區間覆蓋，僅 265 件包含區間主峰。固定候選數並只調整附加峰後，短事件命中由 380 件增至 416 件，但兩組合成驗證資料均出現長事件命中損失。結果顯示，多尺度讀出有助於這組資料的逐點排序；事件覆蓋、精確定位和誤報成本則需要各自驗證。［E1–E3、E6］

## 1　研究問題

假設偵測器在一次短暫的尖峰附近產生一段高分區間。如果高分集中在尖峰旁邊，這段警報雖然碰到了事件，檢查者依照最高分的位置放大時卻可能看不到異常。反過來，增加候選點可以提高命中機會，也可能只是讓檢查者承擔更多工作。本文以三項比較區分這些效應。

1. **觀察尺度。** 在編碼相同數量圖片的條件下，把部分視窗改成短或長時間尺度，是否比只加密單一尺度取樣更能改善排名？
2. **從分數到警報。** 在兩方法使用相同平滑與門檻規則時，排名提高是否也減少純空警報，以及被誤標為異常的正常時間點？
3. **從警報到位置。** 固定原始警報框、主峰和候選名額，移動附加峰能救回哪些短事件？原本已命中的長事件是否仍然保留？

這三項比較是事後整理的研究敘事。各批原先指定的主方法和停止條件另列，不將整段研究追溯宣稱為一次事前註冊試驗。

## 2　相關研究

只看前後幾秒的平穩訊號，一個尖峰可能顯得突兀。放回整天的紀錄後，這個尖峰卻可能只是每小時都會出現的正常動作。這個例子涉及兩種不同的資訊：觀察窗決定偵測器能看見多少細節，參考集合決定它把哪些形狀視為常態。即使兩者足以辨識突起，仍須決定何時發出警報，以及將檢查者引導到哪個位置。本章依這三個問題整理時間序列異常偵測（time-series anomaly detection, TSAD）與視覺模型的相關研究。

### 2.1　子序列比對與異常的時間尺度

子序列比對把「不尋常」定義成相對於其他片段的差異。Yeh 等人提出的 Matrix Profile，為每一個固定長度的子序列記錄它與最近鄰的距離。在同一序列內比對時，查詢片段本身及緊鄰的平移版本往往極為相似，因此須排除這些平凡匹配。距離特別大的片段即使不是全序列振幅最大的部分，也可能因缺乏相似樣本而成為異常候選 [1]。

這個定義把時間長度帶入了異常判斷。視窗太長，短暫偏離只占比較內容的一小部分；視窗太短，緩慢漂移又可能與許多局部平穩片段相似。Nakamura 等人的 MERLIN 在給定長度範圍內搜尋不同長度的異常子序列（discord），將原先必須先選定的長度納入搜尋 [2]。多個長度因此有兩種不同用途：一是找出最異常的片段及其長度，二是讓不同長度的觀察共同決定每個時間點的分數。前者輸出片段，後者還需處理跨尺度分數的可比性，以及同一時間點被多次觀察時的權重。

### 2.2　學習式偵測與零樣本設定

學習式方法也使用上下文，但對「關係異常」的定義不同。Anomaly Transformer 比較模型從資料學得的時間關聯與偏向鄰近時間點的先驗關聯，利用兩者的差異辨識異常 [3]。此處的參考來自模型學得的關聯結構，並非直接取出另一段最近鄰子序列。這項區別會影響使用者需要提供哪些歷史資料，以及更換資料來源時需要重新估計哪些參數。

預訓練模型則把部分學習移到目標資料集之外。MOMENT 彙整多個來源的時序資料，研究通用時序表徵在不同下游任務中的使用 [4]。TimeRCD 進一步以合成序列建立依賴上下文的異常標記，在預訓練時學習比較查詢片段及其周圍情境 [5]。後者說明，模型即使不使用目標資料集的標記，也可能已在其他資料上接受明確的異常監督。

因此，比較零樣本方法時需要分別說明三件事：預訓練時是否接觸異常標記、移轉到目標資料時是否更新權重、推論時能否利用整批測試資料。凍結編碼器只回答第二個問題的一部分。若方法從完整測試序列估計參考分布，某一時刻的分數就可能依賴其後才出現的觀察值。此類離線結果無法直接估計只准使用當下與過去資料的即時偵測表現。

### 2.3　從一維時間序列到二維表示

時間序列轉為二維資料後，鄰近像素的意義取決於轉換規則。Wang 與 Oates 使用格拉姆角場與馬可夫轉移場，將時間點之間的角度關係或狀態轉移編碼成影像，研究分類與缺值補全 [6]。TimesNet 則依多個週期將一維序列重排為二維張量，使模型能分別處理週期內與週期間的變化 [7]。兩者都建立二維結構，但前者的像素可代表一對時間點的關係，後者的位置取決於週期與相位。兩者都不同於直接以橫軸表示時間、縱軸表示數值的折線圖。

二維表示也使研究者得以重用在自然影像上預訓練的模型。VisionTS 將未來值預測轉為影像重建問題，使用視覺遮罩自編碼器補全未觀察區域 [8]。若要將此策略用於異常偵測，仍須界定何種誤差代表異常，以及如何比較不同時段的誤差。預測準確度本身不能回答異常是否排在正常點之前。

在多變量偵測中，另一項設計選擇是讓變量之間的關係出現在哪裡。VISTA 先分解時間序列，再透過時間自注意力形成二維相關矩陣，最後整合跨變量資訊 [9]。PRISM 則系統性比較多變量序列映射到多通道影像的方式 [10]。這些工作提示，評估視覺表示時，應說明影像的兩個軸與通道各自代表什麼。若像素同時描述多個時間點或變量，從局部影像差異還原到單一時間座標，還需要額外的歸因規則。

### 2.4　視覺預訓練、局部特徵與參考集合

Vision Transformer（ViT）將影像切成圖塊（patch），經線性投影後加入位置資訊，再以 Transformer 處理圖塊序列 [11]。對比式語言影像預訓練（Contrastive Language–Image Pre-training, CLIP）則以圖文配對作為對比學習的監督訊號，讓影像與文字表徵能在同一空間中比較 [12]。Cherti 等人使用 OpenCLIP 與公開的 LAION 資料研究預訓練規模與移轉表現 [13]。因此，ViT 描述網路如何處理影像，CLIP 描述圖文表徵如何學習，OpenCLIP 則提供可用於不同模型及權重的實作。僅使用影像編碼器取得圖塊特徵，與在推論時提供文字提示或要求模型生成答案，是不同的操作。

工業影像異常偵測提供了三種參考設計。PatchCore 從正常訓練影像擷取局部特徵，選取具代表性的子集建立記憶庫，再以最近鄰距離衡量測試區域的異常程度 [14]。WinCLIP 組合文字提示與影像、視窗及圖塊層級的表徵；其延伸版本 WinCLIP+ 另引入少量正常影像作為視覺參考 [15]。MuSc 則利用未標記測試影像之間的圖塊互評，依據局部樣式能否在其他影像中找到足夠相似的對應來辨識異常 [16]。三者對正常資料能否事先取得，有不同的要求。

將互評移到同一時間序列時，滑動視窗會產生額外的依賴。一個短事件可能隨著視窗移動而在多張圖中重複出現。若查詢與參考共享原始時間點，比對成功的可能是同一個事件，而非獨立出現的正常樣式。排除重疊可減少這類平凡匹配 [1]，卻無法排除相隔很遠但反覆出現的異常。反過來，罕見而正常的操作也可能缺乏近鄰。因此，參考集合的來源及排除規則，與採用何種距離函數同樣需要交代。

### 2.5　視覺式時間序列異常偵測

ITF-TAD 以連續小波轉換產生時頻圖，將多個表示彙整為影像，再使用 PatchCore 取得局部異常分數並映回時間軸 [17]。此方法不必重新訓練影像網路，但仍從訓練資料選取具代表性的特徵。這個例子說明，省去神經網路訓練並不意味著省去建立參考庫的資料需求。

與折線圖偵測最直接相關的是 He、Alnegheimish 與 Reimherr 的 ViT4TS [18]。該方法將滑動視窗繪成折線圖，從預訓練視覺編碼器取得圖塊特徵，在同一張特徵圖上以不同大小的鄰域進行平均池化。較小鄰域保留局部形狀，較大鄰域則整合相鄰圖塊。各尺度異常圖經上採樣後以調和平均融合，最後將圖塊證據還原到時間軸。

ViT4TS 的兩種參考策略尤其值得區分。一種先讓查詢圖塊在每個其他視窗內尋找最相似的圖塊，再跨視窗取距離中位數；論文主實驗採用的另一種策略，則先跨視窗建立逐位置的中位數參考圖，再對該圖尋找最佳匹配 [18]。由於最佳匹配位置可能隨參考窗改變，先匹配再彙整與先彙整再匹配通常不等價。重現或延伸此方法時，只說明採用餘弦距離與中位數，仍不足以確定實作。

VETime 從另一方向處理時間對齊。該方法將序列折疊成影像，再將視覺圖塊特徵對齊一維時序表徵，結合異常視窗對比學習與自適應多模態融合；其零樣本評估建立在來源端合成資料的預訓練上 [19]。相較於直接將圖塊分數映回時間軸，這類方法在特徵融合之前就需要建立跨模態對應。因此，對齊方式、是否有獨立時序表徵及異常監督的來源，應分開比較。

上述方法也顯示「多尺度」一詞需要更精確的定義。以固定圖寬的折線圖為例，若將每張圖涵蓋的樣本數加倍，同一段短事件在橫軸所占的寬度約減半；若只把滑動步長減半，事件在每張圖上的寬度不變，改變的是它被觀察的次數與所在位置。圖內池化 [18] 則在既有影像上改變特徵整合範圍。讀取不同深度的網路層又是另一種操作，因為輸入的時間範圍和取樣次數都可以保持不變。要判斷改變時間涵蓋範圍是否有益，可把同樣數量的影像分配給不同窗長，並與只加密單一窗長的配置比較。即便影像數相同，特徵擷取、儲存與比對的成本仍應另計。

### 2.6　視覺語言模型的判讀、定位與解釋

視覺語言模型（vision-language model, VLM）可以直接搜尋異常，也可以在上游偵測器提出候選後再判讀。VisualTimeAnomaly 將評估區分為點異常、區間異常與變量層級異常，並納入不規則取樣 [20]。對於同一張圖，判斷是否存在異常、指出發生時間及辨認涉及的變量，分別需要不同的輸出。尤其在不規則取樣下，相同的樣本索引差未必對應相同的實際時間差。

在候選覆核方面，He 等人的 VLM4TS 同時提供整段序列的圖像與 ViT4TS 提出的文字區間，請模型確認或拒絕候選，也允許補提漏掉的區間 [18]。允許全域搜尋與限定在原候選附近調整，代表兩種不同的召回條件。若所有可選位置都落在事件之外，局部修正即使每次都做出最佳選擇，也無法找回該事件。反之，允許新增候選時，則須同時計入多找回的事件、額外誤報及檢查成本。

不同研究對模型適應的要求也不相同。MLLM4TS 將多通道折線圖納入多模態架構，保留部分網路權重並調整位置嵌入與層正規化參數 [21]。ViTs 則針對長度不同的服務指標序列縮放圖像，並利用生成的圖文對分階段訓練模型 [22]。前者處理跨通道資訊，後者處理變長輸入；兩者都不能直接當作未調整權重、只改提示內容的對照。

解釋品質也必須與時間定位分開評估。VisAnomBench 透過多個模型生成候選解釋並依獎勵選取，再用於 VisAnomReasoner 的微調 [23]。TRACE 則以平行座標表示多變量軌跡，利用正常參考做視覺偵測，並以視覺語言模型對可能涉及的變量排序 [24]。在已知事件位置後排出相關變量，不等於從完整序列中找出事件；文字說明與標記相符，也不能單獨證明所述因素就是異常的因果來源。

### 2.7　逐點排名、區間警報與事件定位的評估

若一個長事件被切成多個警報，逐點覆蓋率可能很高，使用者卻必須重複處理同一件事。Tatbul 等人提出的區間精確率與召回率框架，可分別考慮是否偵測到事件、重疊範圍、命中位置，以及一個事件對應多個預測區間的情形 [25]。Huet 等人的 affiliation 指標則以真實事件劃分局部區域，在各區域中評估預測與事件的時間距離，並以隨機預測作為解讀距離的參照 [26]。前者讓應用決定如何重視重疊和碎片化，後者著重預測在事件附近的相對位置。

另一種常見做法是點調整（point adjustment）：當預測碰到一段真實事件時，將該段其餘時間點也視為命中。Kim 等人指出，這種依真值修改預測的計分程序可能大幅高估偵測能力，甚至讓隨機分數得到很高的表現 [27]。若應用只要求每件事件至少告警一次，較直接的方式是明確報告曾被觸及的事件比例，另行列出誤報與事件內實際覆蓋情形，避免將一次觸及解讀為全段定位正確。

Paparrizos 等人提出的曲面下體積（volume under the surface, VUS）指標將不同分數門檻與事件邊界緩衝幅度納入評估。其中 VUS-PR 在精確率與召回率（precision–recall, PR）的關係之外，再整合不同緩衝尺度下的表現，以減少結果對單一容差的依賴 [28]。Liu 與 Paparrizos 建立的 TSB-AD 基準收錄 870 條單變量與 200 條多變量序列，並推薦以 VUS-PR 評估偵測分數。為降低檔案數較多的來源支配整體結果的風險，該基準在建立單變量評估集時另做取樣 [29]。基準庫的規模、實際採用的評估子集，以及曾用於方法選擇的資料範圍，仍須分別報告。

VUS-PR 可以比較連續分數，卻不會替應用選定警報門檻。若兩種後處理保留完全相同的逐點分數，只改變每段警報內的候選位置，兩者的 VUS-PR 必然相同，精確命中的事件卻可能不同。反過來，增加候選位置也可能提高命中數，卻沒有改善每次檢查的效率。因此，逐點排序宜搭配固定操作條件下的空警報數、誤標正常點比例，以及固定候選名額下的事件命中。對全正常序列，沒有正例可供評估排序，仍可直接觀察是否發出警報及其持續時間。

### 2.8　小結：如何辨識改善來自哪個步驟

文獻中的視覺偵測方法可以沿三個問題比較。第一，改變觀察窗時，模型取得了不同的時間背景，還是對同一段訊號做了更多次觀察？第二，判斷局部形狀是否罕見時，正常性的依據來自既有正常樣本、同批未標記資料，還是其他來源的監督？第三，改善出現在整條序列的分數排名、門檻形成的警報，還是檢查者最後看到的位置？

這三個問題分別需要控制觀察預算、揭露可用資訊，以及追蹤從分數到事件的得失。當多條序列來自同一資料來源時，整體平均也可能受少數來源主導。因此，除了逐檔平均，還應檢視各來源的差異與移除單一來源後的結論。這些比較可以在不預設特定編碼層、融合規則或下游模型的情況下，檢驗逐點排名的改善能否轉化為較可靠的事件定位。

## 3　問題定義

若一段警報同時涵蓋兩個短事件，檢查者只看最高分的位置，最多能直接找到其中一件。再提供一個位置可能找回另一件，也可能重複指出同一件。這兩種結果不會改變原始分數或警報範圍。為分辨差異來自偵測、選點還是增加檢查次數，本文將逐點分數、警報區間、候選位置與可修正範圍視為四種不同輸出。

### 3.1　資料、時間座標與真實事件

資料集由多條單變量時間序列構成。以下先定義單檔的問題，跨檔加總時才加上檔案下標 i。給定長度 T ≥ 1 的序列 x，樣本索引集合為 Ω = {0, …, T−1}。標記 y(t) ∈ {0,1} 中，1 代表異常，0 代表正常。所有位置、長度及距離都以樣本點為單位，不把不同取樣頻率下的相同點數解讀為相同秒數。

令 I = [a,b) 表示滿足 a ≤ t < b 的整數索引，長度為 b−a。真實事件集合 G 是所有 y(t) = 1 的極大連續區段；一件事件不能再向任一端延伸而仍全為異常。若相鄰兩段之間沒有正常點，兩段視為同一件。兩個半開區間相交的條件為：

$$
[a,b)\cap[u,v)\ne\varnothing\iff\max(a,u)<\min(b,v)\tag{3.1}
$$

因此 [2,5) 包含 2、3、4 三點，不包含 5，也不與 [5,7) 相交。記 N = |G| 為事件數，Y = {t ∈ Ω : y(t) = 1} 為異常點集合。N 與 |Y| 分別是事件與異常時間點的數量；一件持續百點的事件在兩者中分別貢獻 1 與 100。全正常檔允許 G 為空。

### 3.2　可用資訊與視覺觀察預算

本文研究離線偵測。預測端可觀察完整序列，因此可利用待測位置之前及之後的視窗；不要求收到新樣本時即時發出警報。輸入序列經固定的清理、繪圖與座標映射轉成影像，偵測證據來自圖像及凍結視覺編碼器的輸出。本文不以原始數值另外建立並聯的異常偵測器。凍結是指不在目標任務更新編碼器權重，並不表示編碼器未經預訓練。

對第 j 次觀察，記其時間範圍為 Iⱼ，繪圖算子為 R，凍結的影像編碼器為 f，圖像特徵為 Zⱼ。各觀察可重疊。視窗與時間軸的映射必須保存，才能將局部圖塊證據還原到同一條時間軸：

$$
Z_j=f(R(x,I_j)),\quad d=A(\{(I_j,Z_j)\}_j)\in\mathbb R^T\tag{3.2}
$$

A 表示跨視窗比對、對齊及彙整的規則。d(t) 越大代表 t 越值得優先檢查；不假設分數是異常機率，也不假設不同檔案的分數可直接比較。若使用同一待測序列作為參考，參考窗是否正常並非已知條件。標記、事件邊界、來源名稱與事後計算的最佳位置皆不參與預測或選擇候選；評分端才可讀取這些資訊。此限制不能消除歷次開發已看過同一資料的影響。

令 Bᵛ(i) 為方法獨立處理第 i 檔所需的編碼影像張數。同一次前向取多層特徵仍計一張；以不同窗長、偏移或遮蔽產生的新視圖須另計。快取可節省實際運算，但不會讓該方法所需的視圖消失。等圖數比較要求每一檔的 Bᵛ(i) 相等，而不只整個資料集的總和相等。特徵比對次數、記憶體、執行時間及下游模型的輸入張數與呼叫次數分開記錄。

### 3.3　從分數到警報與候選位置

給定逐點分數 d，先依固定規則得到用於切框的曲線 H 和門檻 τ。令 runs 取出布林序列中條件成立的極大連續段，則警報集合 B、其覆蓋聯集 U 及每段主峰 pⱼ 定義為：

$$
B=\operatorname{runs}(H>\tau),\quad U=\bigcup_j B_j,\quad p_j=\min\Big(\arg\max_{t\in B_j} d(t)\Big)\tag{3.3}
$$

其中 Bⱼ 是第 j 個警報區間。主峰依未平滑分數選取；若最大值重複，取最早的時間點。這讓平滑負責決定檢查範圍，原始曲線負責指定其中最值得先看的位置。沒有警報時，U 及所有定位輸出均為空。

每個母框 Bⱼ 分配 kⱼ 個檢查名額，包含一個主峰及 kⱼ−1 個附加峰。每個名額先取得一個種子位置 tⱼᵣ，再輸出一個採納位置 qⱼᵣ。名額依選入順序編號，r = 0 表示主峰，不代表時間最早的位置。在保留主峰、只修正框內附加峰的問題中，要求：

$$
q_{j0}=t_{j0}=p_j,\quad Q_j=\{q_{jr}:0\le r<k_j\}\subseteq B_j,\quad |Q_j|=k_j\tag{3.4}
$$

令 Q = ⋃ⱼ Qⱼ，總名額 K = Σⱼ kⱼ。因警報互斥且每框內採納點彼此不同，|Q| = K。增加一個附加峰只增加檢查位置，不自動產生第二個警報。若方法另行刪框、拆框或提出框外候選，則須重新交代其警報集合、主峰與名額；此時不能沿用固定母框問題的限制來推論效果。

### 3.4　有限修正、建議小窗與可見範圍

對一個種子位置 t，定義 L 為允許自動修正的索引集合。令 D 為該名額在母框內負責的範圍，Jᵥ 為其視覺證據對應的時間範圍，δ 為最大位移，則附加峰的可行集合為：

$$
L=B_j\cap D\cap J_v\cap[t-\delta,t+\delta+1),\qquad t\in L\tag{3.5}
$$

鎖定主峰時直接令 L = {pⱼ}。自動精修只能從 L 選一點；證據不足時維持 t。為避免兩個名額爭用同一個位置，先將同框種子按時間排序，對相鄰的 u < v 以 ⌊(u+v)/2⌋+1 為分界。等距點歸較早種子，兩端裁至母框。責任區在移動前固定，不因其他峰移動而重新分配。

建議小窗 W 是交給檢查者查看的區間，不能把窗內所有點都當成模型選出的座標。若下游實際收到的圖像只涵蓋 V，能夠據圖提出修正的位置還須同時落在 W、V 和 L 內。交接時，只有附加峰可送交下游修正；種子所屬視圖必須獲選，且自動精修的提議點必須落在三者交集內。對符合條件的名額，令 O 為可選集合，F 為納入原位回退後的最終可達集合：

$$
O=W\cap V\cap L,\qquad F=O\cup\{t\}\tag{3.6}
$$

未送題、無可見交集或不開放修正時令 O = ∅。拒答、版本不符、非法位置或衝突均回到種子 t，並非回到精修提議點，不另保留一個額外候選。原位回退是系統能執行的動作，不表示模型看過該位置。這些集合只界定下游能做什麼，並不假設已有下游判讀結果。

### 3.5　研究目標與可識別的比較

本研究的主要排名目標，是在相同評估檔案及指定的視覺預算下，提高未平滑逐點分數的逐檔平均 VUS-PR。令 𝒟* 為兩方法都有定義的共同評估檔案集合，mᵢ 為單檔指標；比較候選方法 a 與對照 b 時，估計量為：

$$
\Delta_{\mathrm{rank}}=\frac{1}{|\mathcal D^*|}\sum_{i\in\mathcal D^*}\big[m_i(a)-m_i(b)\big]\tag{3.7}
$$

警報與定位另設比較，不以任意加權總分抵銷漏報或誤報。在相同操作規則下，比較警報覆蓋和誤報負擔；在相同分數、母框、主峰與逐框名額下，比較精確命中的事件比例。若只研究位移，還須固定原始種子，並逐件追蹤新增和失去的命中。固定名額重新選峰則允許種子不同，回答的是另一個問題。

端到端比較中，每一種方法從自己的分數重新產生警報和候選。若新方法同時增加檢查名額，命中差異包含候選數變化的效果，不能全部歸因於定位精度。反過來，只移峰而未改分數及警報時，排名和警報指標應保持不變。這些不變量也是實驗核對條件。

## 4　方法

### 4.1　以同一序列的其他視窗作參考

給定長度為 T 的單變量序列，我們先去除線性趨勢並做最小最大正規化，再將視窗繪成 240 × 240 像素折線圖。每張圖的 16 × 16 像素圖塊形成 15 × 15 個位置，每個位置由凍結的 OpenCLIP ViT-B-16-plus-240 輸出 896 維表示。M2 使用長度 60、240 的視窗，兩者步長均為 60；當 T ≥ 2,640 時加入長度 480、步長 120 的視窗。末端補齊最後一個完整視窗。模型不讀取真值，不額外訓練直接以原始序列判斷異常的數值偵測器。［E1、E2］

每個尺度分開處理。原生末層圖塊表示先依圖中位置置中，再以該序列該尺度的共變異數做收縮白化（收縮係數 0.1）與 L2 正規化。從同尺度視窗均勻選取至多 1,500 個參考窗。對每個查詢窗排除與其時間重疊的參考窗。對查詢圖塊 p 與每個合法參考窗 j，取該窗全部圖塊中最大的餘弦相似度，距離定義為其與 1 之差的一半。將各參考窗的距離由小至大排列，取最小的 ⌈0.3 × 合法窗數⌉ 個距離之平均。這個讀出記為 x30。每個參考窗只提供一個最佳匹配距離，不能把所有窗的圖塊混在一起取最近 30%。

每個時間欄取 15 個垂直位置中最大的 4 個分數並平均，沿欄中心線性內插回原始時間點，再對重疊視窗平均，得到該尺度的曲線 s。參考窗來自同一條待測序列，未保證為正常樣本。多次出現的相似異常也可能互相匹配。此流程使用整條序列，是離線、非因果的設定。

### 4.2　尺度融合與對照

為使局部高分能與較長時間尺度的證據比較，先將每條尺度曲線高於其中位數的部分記為 v，再定義以下讀出。［E1］

- `k = max(5, floor(T/100))`。`TopMean(s,k)` 是最大的 k 個分數的算術平均。
- `F(s) = min(20, (TopMean(s,k) − median(s)) / max(Q90(s) − Q10(s), 0.005))`。
- `v(t) = max(s(t) − median(s), 0)`，`m(t) = v(t) / (max(v) + 10⁻¹²)`。
- 各尺度以 `F(s)³` 在可用尺度間正規化為權重；若權重總和為零，改用等權。最後將 m 按權重加總，得到 M2 原分 d。

權重對整條序列固定，並非每個時間點自選尺度。分數集中不代表異常機率。為區分尺度與圖片數，我們比較同引擎的單尺度 B0、逐檔同張數但只加密 240 點視窗的 TTA，以及使用同一組尺度但等權的融合。另列原始 ViT4TS 重播 N0，作為整體系統對照，不用 N0 與 M2 的全部差值估計單一元件的貢獻。

### 4.3　警報、候選峰與有限位移

依第 3 章的輸出定義，M2 原分 d 用於排名。主定位比較依第 5.3 節的 Bi、α = 0.1 產生共同母框。P0 每框只輸出式 (3.3) 的主峰。為使不同選峰法具有相同的檢查預算，每框沿用 P2 的實際名額：主峰一個，另從自然局部峰中計入標準化高度至少為 1、突出度至少為 0.25 的峰，最多另計三個。平頂峰取最早位置，突出度取在標準化曲線上向兩側各搜尋最多 30 點、遇較高點停止後的較小有效落差。兩槽敏感度則以 2 與「主峰加其他自然峰數」的較小者為限。［E2、E6］

多峰比較固定主峰，從框內其餘自然峰依序選點。DONLY 給原分秩與位置分散度 0.8、0.2 的權重；L4 選峰改為原分秩 0.5、第四層細尺度證據秩 0.3、分散度 0.2。分散度為與最近已選峰的距離除以 12，最大為 1。分數相同時，先取原分較高者，再取較早者。

LOCK2 對附加峰採用式 (3.5)，δ = 2。取最早覆蓋種子 t 的 60 點視窗，記起點為 s。令 c = s + 4⌊(t−s)/4⌋，則 Jᵥ = [c,c+4)。在合法集合內依凍結第一層卷積對筆畫的投影選取最高負載點；並列時先取位移較小者，再取較早者。證據缺失、非有限或無差異時保留原位。每個名額僅輸出一點。［E6］

為另外評估小窗可見性，對同一母框內的採納點按時間排序，為每點分配寬度 min(5, ⌊框長/名額數⌋) 的小窗。各窗須留在框內、保持先後且互不重疊；在此前提下，使實際左端與理想左端（採納點減去半窗寬向下取整）的絕對差總和最小，同值取左端序列字典序最早者。投影只產生建議窗，不用投影後的中心替換已採納點。［E6、E8］

另有獨立的 W2_L4 排名實驗，以第四層證據更新整條曲線。它與 L4 選峰共用視覺證據，但作用位置不同。第四層分數不直接給出欄內的確切時間點；LOCK2 也不改寫逐點排名。［E5–E6］

## 5　實驗設計與評估指標

### 5.1　比較母體與資料使用

本文以 TSB-AD 的單變量資料為主要評估對象 [29]。U350 包含 23 個來源的 350 份檔案，是本文的主要比較範圍。依既有重疊旗標移除 71 檔後的 U279 用於敏感度分析。New472 含 4 個來源，New248 是排除 YAHOO 後的子集；另外 48 檔僅供調校描述。這些真實資料均已在開發過程中曝光。子集不是獨立複現，也不能與母集合併計算樣本數。合成資料的開發、校準、確認及分布偏移批次各自報告，同一母波衍生的變體維持成組。［E1、E5、E8］

每項比較先固定資料範圍、對照方法、輸出層級及分母。預測完成並封存後才由評分端聯結標記；這可隔離該次推論和計分，不能使先前已曝光的資料恢復為盲測。差值僅在兩方法皆有定義且完整性核對通過的共同樣本上估計。預期不存在的基準標為不適用；應有的輸出若缺漏或出現非有限值，須查明再判定，不可刪去失敗檔後當成完整結果。

### 5.2　逐點排名：原生 VUS-PR 與平均精確率

主要指標為未平滑分數（NONE）的逐檔平均 VUS-PR [28,29]。先對每檔、每方法的分數向量 s 做最小最大正規化。原分評估取 s = d，平滑敏感度分析則取 s = H（第 5.3 節）。若所有值相同，令整條正規化曲線為零。每檔的評分窗長 w 由 TSB-AD 的 find_length_rank 以 rank = 1 對該檔原始輸入決定一次，所有方法共用。w 只供計分，既非模型觀察窗長，也非允許精修的距離。

$$
z(t)=\frac{s(t)-\min(s)}{\max(s)-\min(s)},\qquad \max(s)>\min(s)\tag{5.1}
$$

以下寫出本文採用的 TSB-AD 版本所計算的離散量。令 z↓ 為由大到小排序、從 0 編號的分數。主評估取 J = 250 個排名位置，使用從 0 到 T−1 的等距序列轉整數索引；對 j = 1,…,J，門檻及預測集合為：

$$
\theta_j=z^{\downarrow}\!\left[\left\lfloor\frac{(j-1)(T-1)}{J-1}\right\rfloor\right],\qquad S_j=\{t:z(t)\ge\theta_j\}\tag{5.2}
$$

當 T < J 或分數有並列值時，門檻可重複；同分點須一起納入。式 (5.2) 表示理想等距索引；實作以 NumPy 的 `linspace(0, T−1, J).astype(int)` 為準，避免浮點取整造成重播差異。對每個整數緩衝參數 h = 0,…,w，保留原事件內的單位權重，向事件兩端各延伸 ⌊h/2⌋ 點並裁到檔案邊界。當 h > 0，距該事件最近端點 r 點的外部位置，在延伸範圍內獲得 √(1−r/h) 的權重；不同事件的貢獻相加後截到 1。記所得軟標記為 yₕ。h = 0 時直接使用原標記。

令 Gₕ 為延伸後的事件集合。依原生規則，延伸區間共享至少一個樣本才合併。定義 A₊ = |Y|、命中的原異常點數 uⱼ = |Sⱼ ∩ Y|、緩衝區額外命中權重 vₕⱼ，以及延伸後的事件觸及比例 eₕⱼ：

$$
v_{hj}=\sum_{t\in S_j\setminus Y}y_h(t),\qquad e_{hj}=\frac{|\{g\in G_h:g\cap S_j\ne\varnothing\}|}{|G_h|}\tag{5.3}
$$

原生 opt 實作在原異常點之外只保留預測有命中的緩衝權重。因此修正後的正類基數為 A₊ + vₕⱼ/2，而非整條軟標記的總和。各門檻下的精確率 π 與含事件觸及因子的召回量 ρ 為：

$$
\pi_{hj}=\frac{u_j+v_{hj}}{|S_j|},\qquad \rho_{hj}=e_{hj}\min\left(1,\frac{u_j+v_{hj}}{A_++v_{hj}/2}\right)\tag{5.4}
$$

以 ρₕ₀ = 0 為起點，按召回量的增量乘上當前精確率，再對所有緩衝尺度等權平均：

$$
\text{VUS-PR}=\frac{1}{w+1}\sum_{h=0}^{w}\sum_{j=1}^{J}\big(\rho_{hj}-\rho_{h,j-1}\big)\pi_{hj}\tag{5.5}
$$

主表採 TSB-AD 原生 get_metrics 的 opt 版本、pred = None、thre = 250。將 J 改為 T 的全排名結果只作門檻解析度敏感度分析。快速計分只供交叉核對；若與同設定原生值的絕對差大於 10⁻⁹，先暫停該結果的驗收。不同解析度的分數不可擇優列入主表。

另以所有不同分數值為門檻，依遞減順序計算普通逐點精確率 Prⱼ 與召回率 Reⱼ，令 Re₀ = 0。平均精確率（average precision, AP）為：

$$
\mathrm{AP}=\sum_j(\mathrm{Re}_j-\mathrm{Re}_{j-1})\,\mathrm{Pr}_j\tag{5.6}
$$

AP 不給事件邊界緩衝，也不乘事件觸及比例；即使 h = 0，式 (5.4) 的召回量也可能與普通召回率不同。本文以 average_precision_score 計算 AP，不作梯形插值。若單檔缺少正類或負類，依共同排名協議標作 NO_CLASS，兩項指標都不補零。每一對方法在相同有效檔案上逐檔等權平均，並列出有效檔數。全正常檔仍納入可定義的誤報評估。

### 5.3　固定操作點與警報形成

平滑同時可能影響排名和切框，因此分別報告原分、雙向指數加權平均（Bi）與限制跨度的雙向版本（CAP240）。對長度 T 的檔案，Bi 取跨度 m = max(1,⌊T/100⌋)，CAP240 再取 min(m,240)。令 λ = 1−2/(m+1)，前向平均 H⁺ 為：

$$
H^+(t)=\frac{\sum_{u=0}^{t}\lambda^{t-u}d(u)}{\sum_{u=0}^{t}\lambda^{t-u}}\tag{5.7}
$$

當前點的權重為 1。反向平均 H⁻ 以時間反序套用同一算子後再翻回原序。兩者都依已觀察權重總和正規化（adjust = True）。若 m = 1，輸出就是原分。雙向結果再依每檔平均與母體標準差設定門檻：

$$
H(t)=\frac{H^+(t)+H^-(t)}{2},\qquad \tau(\alpha)=\operatorname{mean}(H)+\Phi^{-1}(1-\alpha)\operatorname{std}_0(H)\tag{5.8}
$$

Φ 是標準常態累積分布函數，std₀ 以 T 為變異數分母。依式 (3.3) 僅取 H(t) > τ(α) 的連續段；恰好等於門檻的點不進警報。這與排名評估的 ≥ 不同。α 取 0.1、0.01、0.001，固定操作點預設為 Bi、α = 0.1。α 是選定門檻的參數，不保證實際誤報率等於 α。［E2、E8］

### 5.4　區間配對、精確率與召回率

令 n 為警報框數，N 為真實事件數。建立二分圖，左側是警報框，右側是真實事件；兩者相交至少一點時連邊。記邊集為 E、無邊的警報框數為 n₀、無邊的事件數為 N₀。本文並列兩種計數，不先依真值把警報延展至整件事件 [25–27]。

$$
\mathrm{TP}=|E|,\qquad \mathrm{FP}=n_0,\qquad \mathrm{FN}=N_0\tag{5.9}
$$

$$
\mathrm{TP}_{11}=\nu,\qquad \mathrm{FP}_{11}=n-\nu,\qquad \mathrm{FN}_{11}=N-\nu\tag{5.10}
$$

式 (5.9) 沿用 ViT4TS 重播協議的全相交配對 [18]。式 (5.10) 的 ν 是二分圖的最大匹配數，每個警報與事件最多使用一次。因此 FP₁₁ 包含碰到事件卻未能取得獨立匹配的警報，不等於純空框數；FN₁₁ 同樣不等於完全未被覆蓋的事件數。

$$
\mathrm{Pr}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\quad \mathrm{Re}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\quad F_1=\frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}\tag{5.11}
$$

將兩組計數分別代入式 (5.11)，得到精確率 Pr、召回率 Re 及 F1。每個來源 g 內先加總各檔計數再計算 F1，不能先平均各檔 F1。若共有 S 個來源，固定操作與來源內擇優分別為：

$$
F_{1,\mathrm{fixed}}=\frac{1}{S}\sum_g F_{1,g}(0.1),\qquad F_{1,\max}=\frac{1}{S}\sum_g\max_{\alpha} F_{1,g}(\alpha)\tag{5.12}
$$

兩個平均都給每個來源 1/S 的權重。每個方法、平滑方向與配對規則各自選擇；若並列，記錄所有最高值，依前述 α 順序取第一個代表值。缺少必要操作點時不報三點擇優值。F1-max 使用真值選擇，不能視為部署時已知的門檻。精確率或召回率分母為零時標示未定義；若三項計數全為零，歷史重播規格將 F1 記為 0 並標旗。其他未定義的比率不補零；原封存版本若回傳缺值，保留原值並說明。［E2、E4、E8］

### 5.5　警報負擔、漏報與風險控制

空框衡量檢查者額外打開了多少個無事件區間；正常點誤標則衡量警報覆蓋了多少正常時間。計算第二項時先取框的聯集，避免重複計點。以下依序列出每萬點空框與正常點誤標率。各和式跨檔加總，比例轉成百分比時再乘 100：

$$
R_{\mathrm{empty}}=10^4\frac{\sum_i n_{0i}}{\sum_i T_i},\qquad R_{\mathrm{normal}}=\frac{\sum_i |U_i\setminus Y_i|}{\sum_i(T_i-|Y_i|)}\tag{5.13}
$$

全正常檔啟動率以 N = 0 的檔案為分母，分子為其中至少發出一個警報的檔案數。全漏檔則指 N > 0 且所有事件都沒有被警報觸及的檔案；即使發出了空警報，也可能是全漏檔。拒報策略應另計被拒絕後失去的原有覆蓋，不能只報成功拒絕正常檔的比例。

等警報點數比較先取對照在同一檔、相同平滑方式和 α = 0.1 下的警報聯集長度，再從待評方法的 H 取等量最高點，同分先取較早位置，將結果重新切成連續段。這只控制被標記的點數，不保證框數、誤報或候選名額相等。

風險上限比較則分別以對照的一項實測風險為上限，在預先列出的操作點中，求不超過上限的最高短事件覆蓋率。空框率和正常點率各自選擇，不將兩個最佳值當成同一操作點。無可行門檻時記為不可達。第二批終版只比較上述三個 α。為區分門檻太疏與方法本身的限制，擴充協議另定義加密分析，使用 log₁₀(α) = −j/20，j = 20,…,80，共 61 點，另表呈現。加密分析同覆蓋時先取風險低者，再取較小 α；若實際風險低於正上限逾 5%，只稱「上限內」而非「同風險」。上限為零時必須同為零。這些事後選擇均不回填式 (5.12)。

### 5.6　事件覆蓋、精確定位與候選成本

以事件長度分成 1、2～5、6～60、超過 60 點四組。前三組合稱短事件，其餘為長事件；單點是短事件的子集。對指定事件群 G′，令 N′ = |G′|。用 η 表示命中事件的計數：對任一索引集合 X，η 在 G′ 上的值是 G′ 中與 X 相交的相異事件數。事件觸及數 C、主峰命中數 P 與所有採納峰命中數 M 分別為：

$$
C=\eta_{G'}(U),\qquad P=\eta_{G'}(\{p_j\}_j),\qquad M=\eta_{G'}(Q)\tag{5.14}
$$

三項比率都以該群全部真實事件為分母，跨檔時先各自加總分子與分母。若主峰保留且所有採納峰均在原警報內，則 P ≤ M ≤ C ≤ N′。未被觸及的事件有 N′−C 件；已被觸及卻沒有任何峰落在其中的有 C−M 件。另報 P/C 可描述已覆蓋事件中的定位成功率，但它會排除框外漏報，不能替代 P/N′。

令 dist(q,[a,b)) = max(a−q, 0, q−b+1)。半徑 r 的近命中指某個採納位置到事件的距離不超過 r，等價於該位置落在 [a−r,b+r) 內。r = 0 才是精確命中，另列 r = 1、2、4、12。每件事件只計一次；容差區域可能重疊，同一位置可使多件事件近命中，故不能將近命中當成一對一匹配。

正常峰是落在 Y 之外的採納峰。若一件事件內有 m 個採納峰，該事件只命中一次，其餘 max(m−1,0) 個記為重複峰。將全部名額依序分為命中短事件、命中長事件、落在正常點、重複命中四種互斥去向，得到下列核對式：

$$
K=M_{\mathrm{short}}+M_{\mathrm{long}}+K_{\mathrm{normal}}+K_{\mathrm{repeat}}\tag{5.15}
$$

對同一批真實事件，兩位數的第一位代表對照、第二位代表候選方法，1 表示命中，0 表示未命中。記 n₁₁ 為保留、n₁₀ 為失去、n₀₁ 為新增、n₀₀ 為皆未中。則：

$$
N'=n_{11}+n_{10}+n_{01}+n_{00},\qquad \Delta_{\mathrm{hit}}=\frac{n_{01}-n_{10}}{N'}\tag{5.16}
$$

長事件的淨命中不減與原命中全數保留是兩個條件。前者只要求 n₀₁ ≥ n₁₀，後者要求 n₁₀ = 0。若新增與失去各一件，淨差雖為零，仍有一件原命中受到損害。

### 5.7　密集事件、長事件破碎與小窗上限

相鄰兩件真實事件若都屬短事件，且其間正常點數在 1 至 239 之間，列為密集短事件對。間隔按 1～4、5～12、13～32、33～59、60～119、120～239 分層。雙中要求兩個不同峰各自精確落在其中一件；分母是全部符合定義的事件對。三件相鄰事件可構成兩對，不把各對視為相互獨立的樣本。

雙中不要求拆框。若主張有效拆分，還需兩個相鄰且互不重疊的子框來自同一母框，兩個採納峰各自留在正確子框內，子框不得碰到另一事件，且兩峰之間至少排除一個標記為正常的點。分別報全部事件對、基準母框可拆對與實際嘗試對的分母。另以被至少兩個警報框觸及的長事件數除以全部長事件數，得到長事件破碎率；同一件被切成三框仍只計一件。對照已經破碎的事件與方法新增的破碎分列。

小窗匹配把每個建議窗與其相交的事件連邊，求最大一對一匹配。若改用式 (3.5) 或 (3.6) 的集合連邊，分別得到局部合法移動或實際交接條件下的可達上限。主峰鎖定時只准連到原座標所在事件；僅考慮已送位置的集合 O 與包含回退點的集合 F 必須分列。小窗匹配不保證某個可見、合法的位置真的會被選中。

令 E(F) 為每個名額到可達事件的邊集，L₀ 為原始種子已命中的長事件集合。保留長事件時的短事件上限，是在 E(F) 的所有一對一匹配中，要求 L₀ 每件都匹配成功，再最大化匹配到的短事件數。由於 F 保留原位，原來的命中提供一組可行解。此上限使用真值，只供診斷搜尋空間；它既不是下游模型的實測值，也不能用來決定要送出哪些候選。［E6、E8］

### 5.8　配對差異與統計判定

本文統一報告「候選方法減對照」的原始差值。兩個比例的差乘 100 後以百分點表示，不除以對照值。排名以檔案等權，事件率以事件數加權，時間點率按相應點數加權，F1 則依式 (5.12) 以來源等權。各種加權方式不可互換。

真實資料以來源為抽樣單位，有放回抽取與原來源數相同的群組，每次兩方法使用同一組索引。令 m、a、b 分別表示抽中次數、分子與分母，以下標 g 標示來源，則每次重抽的比率及來源平均 F1 分別為：

$$
R^*=\frac{\sum_g m_g a_g}{\sum_g m_g b_g},\qquad F_1^*=\frac{\sum_g m_g F_{1,g}}{\sum_g m_g}\tag{5.17}
$$

逐檔平均也可用左式，將各來源的 a 換成來源內有效檔案的分數總和，b 換成有效檔數。被抽中兩次的來源必須保留兩份權重。合成資料則在各波形族內有放回抽取母波，保留同一母波的全部變體；合成 F1 在每次重抽中重新加總族內計數、依規則選操作點，再對族等權平均。［E4、E8］

並行實驗每個面板使用 10,000 次配對重抽，取差值分布的第 2.5 與 97.5 百分位數作為 95% 區間；另逐一移除一個來源或波形族重算差值。第二批的亂數產生器為 PCG64，每個面板重設種子 4218402，真實來源按 UTF-8 位元組順序排列，所有比較共用同一重抽矩陣。對越低越好的指標，僅在判定時反轉差值方向。令 Δ⁺ 為方向統一後的差值，以星號標記重抽結果、Q 表示分位數、(−g) 表示刪除第 g 群。穩定改善須同時滿足：

$$
\Delta^+>0,\qquad Q_{0.025}(\Delta^{+*})>0,\qquad\min_g\Delta^+_{(-g)}>0\tag{5.18}
$$

有效群少於兩個、任一必要重抽或刪群後的分母不存在時，標示證據不足，並報有效次數。若只要求保護項的觀察值不退，區間仍含可能退步的方向時須另註風險未排除。此判準描述結果對來源組成的敏感程度，並未校正反覆選取方法的影響。探索性區間不構成額外的確認性檢定，也不將不同方法各自最好的終點組合成一個系統。

### 5.9　計分示例：一個警報涵蓋兩件事件

設一條長度 12 的示例序列只有 [2,3) 與 [5,7) 兩件事件。直接給定警報與種子，不從特定分數倒推門檻。唯一警報為 [1,8)，主峰在 2，附加峰在 4。警報觸及兩件事件，故 C = 2，但 P = M = 1。假定該檔共有兩個名額，位置 4 落在正常點，距第二件事件僅一點，所以半徑 1 的近命中有兩件。依式 (5.9)，全相交計數為 (2,0,0)，F1 = 1；依式 (5.10)，一對一計數為 (1,0,1)，F1 = 2/3。

例如，兩個種子 2 與 4 的責任區分界為 4。若附加峰的視覺範圍是 [4,8)，且 δ = 2，則其合法位置為 4、5、6。僅把附加峰由 4 移到 5，M 由 1 升至 2，兩件事件也由未雙中變為雙中。然而警報仍只有一個，原有的 4 個誤標正常點仍在框內，兩種區間 F1 與逐點排名均不變。這是說明計分規則的構造例，不是資料集成績。

## 6　結果

### 表 1　逐檔同圖片數的多尺度比較［E1］

|方法|U350 VUS-PR|U279 VUS-PR|U350：M2 減該法，百分點［95% 區間］|
|---|---:|---:|---|
|B0，單尺度|0.641778|0.620101|+3.574［1.418, 6.108］|
|TTA，單尺度加密|0.647338|0.626149|+3.018［0.885, 5.629］|
|多尺度等權|0.661342|0.631381|+1.618［0.009, 3.152］|
|M2，多尺度加權|0.677520|0.650503|參考|

U350 上 M2 與 TTA 各編碼 754,509 張圖。U279 上兩者仍相差 +2.435 個百分點［0.783, 4.480］。因此，在本次取樣和讀出條件下，增加單尺度圖片數不能完全解釋 M2 的優勢。不過，U279 上 M2 相對多尺度等權的差值區間為［−0.155, 3.769］個百分點，尚無法將整體收益歸因於三次方權重。等圖片數也不代表推論時間或記憶體消耗相同。

### 表 2　排名、警報與定位的差異［E2、E3］

|U350 指標|原始重播 N0|M2 / P0|
|---|---:|---:|
|未平滑 VUS-PR|0.519128|0.677520|
|Bi 作者式 F1-max|0.512821|0.582613|
|Bi 固定 α 的作者式 F1|0.447859|0.514672|
|每萬點純空警報|0.854058|0.528624|
|正常點誤標率|8.0360%|8.5806%|
|短事件覆蓋／13,640|1,609|1,907|
|短事件主峰命中／13,640|135|265|
|單點事件主峰命中／11,536|11|17|

除原分與 F1-max 外，以上警報和事件比較均固定 Bi、α = 0.1。純空警報從 1,551 降至 960，但被標記的正常點從 1,394,394 增至 1,488,905。固定 α 的 F1 差值區間亦跨零。因此，排名優勢不能直接解讀為全面降低誤報。短事件中還有 11,733 件完全落在 M2 警報框外；只在既有框內精修，無法救回這些事件。

### 表 3　固定 5,551 個候選位置，分離選峰與精修［E6］

|U350／Bi 0.1|短事件命中|單點命中|長事件命中|正常峰|重複峰|
|---|---:|---:|---:|---:|---:|
|A：DONLY，原位|380|38|571|3,604|996|
|B：L4，原位|396|38|619|3,678|858|
|C：DONLY，LOCK2|416|62|572|3,565|998|
|D：L4，LOCK2|449|72|619|3,619|864|

C 相對 A 新命中 42 件、失去 6 件，短事件命中率由 2.786% 升至 3.050%，差 0.264 個百分點［0.168, 1.010］。其中 28 件淨增來自 Stock、TAO、TODS。D 比 C 多命中 33 件短事件，但差值區間跨零，且多 54 個正常峰。表 2 的單一主峰沒有相同數量的名額，不用它來估計 LOCK2 的作用。

第二批合成確認集 CHECK2 上，C 對 A 的短事件命中由 1,522 增至 1,552；長事件新增命中 3 件、失去 4 件。SHIFT2 上短事件由 708 增至 732，長事件失去 2 件且沒有新增。因此，雖然短事件改善，仍未滿足長事件保護條件。［E6］

### 6.1　額外消融與失敗案例

**第四層重排。** 第二批探索臂 W2_L4 的 U350 VUS-PR 為 0.682104，比 M2 高 0.004584，配對區間［−0.002196, 0.012209］。全排名差為 +0.005214，區間亦跨零。New472 平均差為 +0.023009，約 82.7% 的總增益來自 YAHOO。這是來源異質性的證據，不能宣稱已穩定刷新基準。表 3 的 449 件也不能與 0.682104 合稱同一條端到端方法的成績。［E5、E7］

**多峰是否應拆成多框？** 第一批在 U350 將不拆框對照改為完整方法後，短事件多峰命中仍為 388 件，密集雙中仍為 80 對；純空框卻由 946 增至 1,687，長事件碎片數由 12 增至 128。這支持把「檢查位置」和「獨立警報」分開表示。［E4］

**全正常序列。** 第二批的整檔拒報候選在 CHECK2 將 1,088 份含事件序列中的 1,031 份拒報。只看全正常檔案的拒報比例，會隱藏這項代價。［E5］

## 7　討論與限制

本研究最清楚的結果是：在相同圖片數下，改變觀察尺度比只加密 240 點視窗得到更好的平均排名。資料也顯示兩個不同的定位瓶頸：事件完全不在警報框內，以及事件雖在框內、最高分卻落在其他位置。前者需要提高候選覆蓋，後者才適合有限位移。這兩個問題若只用一個 VUS-PR 或命中總數表示，就難以判斷改善來自哪個步驟。

目前的證據來自已曝光的真實序列及特定生成規則下的合成測試。整檔處理會用到未來視窗，不能直接推及串流偵測；參考集合也可能包含異常。額外層、分數更新、選峰與精修都是不同的介入，尚不能由它們的共同變化推論神經網路機制。候選小窗即使幾何上可修正，也不等於下游模型能做出正確選擇。本文不主張跨領域泛化、即時部署、優於所有既有方法，或已取得 ViT 與 VLM 聯合收益。

## 參考文獻

[1] Chin-Chia Michael Yeh; Yan Zhu; Liudmila Ulanova; Nurjahan Begum; Yifei Ding; Hoang Anh Dau; Diego Furtado Silva; Abdullah Mueen; Eamonn Keogh (2016). Matrix Profile I: All Pairs Similarity Joins for Time Series: A Unifying View That Includes Motifs, Discords and Shapelets. 2016 IEEE 16th International Conference on Data Mining (ICDM), 1317–1322. https://doi.org/10.1109/icdm.2016.0179

[2] Takaaki Nakamura; Makoto Imamura; Ryan Mercer; Eamonn Keogh (2020). MERLIN: Parameter-Free Discovery of Arbitrary Length Anomalies in Massive Time Series Archives. 2020 IEEE International Conference on Data Mining (ICDM), 1190–1195. https://doi.org/10.1109/icdm50108.2020.00147

[3] Jiehui Xu; Haixu Wu; Jianmin Wang; Mingsheng Long (2022). Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy. International Conference on Learning Representations. https://arxiv.org/abs/2110.02642v5

[4] Mononito Goswami; Konrad Szafer; Arjun Choudhry; Yifu Cai; Shuo Li; Artur Dubrawski (2024). MOMENT: A Family of Open Time-series Foundation Models. Proceedings of the International Conference on Machine Learning, PMLR 235, 16115–16152. https://proceedings.mlr.press/v235/goswami24a.html

[5] Tian Lan; Hao Duong Le; Jinbo Li; Wenjun He; Meng Wang; Chenghao Liu; Chen Zhang (2026). Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy. Proceedings of the International Conference on Machine Learning, PMLR 306, 62494–62529. https://proceedings.mlr.press/v306/lan26b.html

[6] Zhiguang Wang; Tim Oates (2015). Imaging Time-Series to Improve Classification and Imputation. International Joint Conference on Artificial Intelligence. https://arxiv.org/abs/1506.00327v1

[7] Haixu Wu; Tengge Hu; Yong Liu; Hang Zhou; Jianmin Wang; Mingsheng Long (2023). TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. International Conference on Learning Representations. https://arxiv.org/abs/2210.02186v3

[8] Mouxiang Chen; Lefei Shen; Zhuo Li; Xiaoyun Joy Wang; Jianling Sun; Chenghao Liu (2025). VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters. Proceedings of the International Conference on Machine Learning, PMLR 267, 8979–9007. https://proceedings.mlr.press/v267/chen25be.html

[9] Sinchee Chin; Fan Zhang; Xiaochen Yang; Jing-Hao Xue; Wenming Yang; Peng Jia; Guijin Wang; Luo Yingqun (2025). VISTA: Unsupervised 2D Temporal Dependency Representations for Time Series Anomaly Detection. arXiv:2504.02498v1. https://arxiv.org/abs/2504.02498v1

[10] Mateusz Smendowski; Kamil Faber; Piotr Nawrocki; Nathalie Japkowicz; Roberto Corizzo (2026). PRISM: Powerful Time Series to Image (TS2I) Representations for Multivariate Anomaly Detection. arXiv:2608.03926v1. https://arxiv.org/abs/2608.03926v1

[11] Alexey Dosovitskiy; Lucas Beyer; Alexander Kolesnikov; Dirk Weissenborn; Xiaohua Zhai; Thomas Unterthiner; Mostafa Dehghani; Matthias Minderer; Georg Heigold; Sylvain Gelly; Jakob Uszkoreit; Neil Houlsby (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. International Conference on Learning Representations. https://arxiv.org/abs/2010.11929v2

[12] Alec Radford; Jong Wook Kim; Chris Hallacy; Aditya Ramesh; Gabriel Goh; Sandhini Agarwal; Girish Sastry; Amanda Askell; Pamela Mishkin; Jack Clark; Gretchen Krueger; Ilya Sutskever (2021). Learning Transferable Visual Models From Natural Language Supervision. Proceedings of the International Conference on Machine Learning, PMLR 139, 8748–8763. https://proceedings.mlr.press/v139/radford21a.html

[13] Mehdi Cherti; Romain Beaumont; Ross Wightman; Mitchell Wortsman; Gabriel Ilharco; Cade Gordon; Christoph Schuhmann; Ludwig Schmidt; Jenia Jitsev (2023). Reproducible scaling laws for contrastive language-image learning. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2818–2829. https://doi.org/10.1109/CVPR52729.2023.00276

[14] Karsten Roth; Latha Pemula; Joaquin Zepeda; Bernhard Schölkopf; Thomas Brox; Peter Gehler (2022). Towards Total Recall in Industrial Anomaly Detection. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. https://arxiv.org/abs/2106.08265v2

[15] Jongheon Jeong; Yang Zou; Taewan Kim; Dongqing Zhang; Avinash Ravichandran; Onkar Dabeer (2023). WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. https://arxiv.org/abs/2303.14814v1

[16] Xurui Li; Ziming Huang; Feng Xue; Yu Zhou (2024). MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images. International Conference on Learning Representations. https://arxiv.org/abs/2401.16753v1

[17] Nobuo Namura; Yuma Ichikawa (2024). Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models. arXiv:2408.14756v1. https://arxiv.org/abs/2408.14756v1

[18] Zelin He; Sarah Alnegheimish; Matthew Reimherr (2026). Harnessing Vision-Language Models for Time Series Anomaly Detection. Proceedings of the AAAI Conference on Artificial Intelligence 40(26), 21690–21698. https://doi.org/10.1609/aaai.v40i26.39319

[19] Yingyuan Yang; Tian Lan; Yifei Gao; Yimeng Lu; Xuming An; Wenjun He; Meng Wang; Chenghao Liu; Chen Zhang (2026). VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection. Conference on Neural Information Processing Systems (Poster). https://arxiv.org/abs/2602.16681v4

[20] Xiongxiao Xu; Haoran Wang; Yueqing Liang; Philip S. Yu; Yue Zhao; Kai Shu (2026). Can Multimodal LLMs Perform Time Series Anomaly Detection? Proceedings of the ACM Web Conference 2026, 5392–5403. https://doi.org/10.1145/3774904.3792376

[21] Qinghua Liu; Sam Heshmati; Zheda Mai; Zubin Abraham; John Paparrizos; Liu Ren (2025). MLLM4TS: Leveraging Vision and Multimodal Language Models for General Time-Series Analysis. arXiv:2510.07513v1. https://arxiv.org/abs/2510.07513v1

[22] Zexin Wang; Changhua Pei; Yang Liu; Hengyue Jiang; Quan Zhou; Haotian Si; Hang Cui; Jianhui Li; Gaogang Xie; Jingjing Li; Dan Pei (2025). ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts. arXiv:2510.04710v1. https://arxiv.org/abs/2510.04710v1

[23] Xiaona Zhou; Muntasir Wahed; Tianjiao Yu; Constantin Brif; Ismini Lourentzou (2026). Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection. arXiv:2605.30344v3. https://arxiv.org/abs/2605.30344v3

[24] Shashank Mishra; Anasuya Chattopadhyay; Hans Schotten; Didier Stricker; Jason Rambach (2026). TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series. arXiv:2612.10987v1. https://arxiv.org/abs/2612.10987v1

[25] Nesime Tatbul; Tae Jun Lee; Stan Zdonik; Mejbah Alam; Justin Gottschlich (2018). Precision and Recall for Time Series. Advances in Neural Information Processing Systems 31. https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html

[26] Alexis Huet; Jose Manuel Navarro; Dario Rossi (2022). Local Evaluation of Time Series Anomaly Detection Algorithms. Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 635–645. https://doi.org/10.1145/3534678.3539339

[27] Siwon Kim; Kukjin Choi; Hyun-Soo Choi; Byunghan Lee; Sungroh Yoon (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. Proceedings of the AAAI Conference on Artificial Intelligence 36(7), 7194–7201. https://doi.org/10.1609/aaai.v36i7.20680

[28] John Paparrizos; Paul Boniol; Themis Palpanas; Ruey S. Tsay; Aaron Elmore; Michael J. Franklin (2022). Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. Proceedings of the VLDB Endowment 15(11), 2774–2787. https://doi.org/10.14778/3551793.3551830

[29] Qinghua Liu; John Paparrizos (2024). The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark. Advances in Neural Information Processing Systems 37, 108231–108261. https://doi.org/10.52202/079017-3437
