# IGAD G0 source audit

查核日期：2026-10-22。查核對象固定為官方 repository
`ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD` 的 commit
`3ea3abe94e8a5e498108a9e00e6f79b0f901b884`。本文件只做來源與機制查核，沒有
訓練模型、沒有下載資料集，也沒有把任何推論當成效果結論。

證據標記：

- **OBSERVED-CODE**：直接由 pinned README 的程式碼讀到的行為。
- **OBSERVED-PAPER**：由論文正文或 Appendix E.8 pseudo-code 讀到的描述。
- **DERIVED**：由上述程式或方程推導出的數學結果。
- **CAVEAT**：需要在實驗或明確版本資訊下再驗證的事項。

## 來源與完整性

主要來源：

- pinned raw README：<https://raw.githubusercontent.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/3ea3abe94e8a5e498108a9e00e6f79b0f901b884/README.md>
- pinned commit page：<https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/commit/3ea3abe94e8a5e498108a9e00e6f79b0f901b884>
- pinned Git tree API：<https://api.github.com/repos/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/git/trees/3ea3abe94e8a5e498108a9e00e6f79b0f901b884?recursive=1>
- NeurIPS paper PDF：<https://proceedings.neurips.cc/paper_files/paper/2025/file/ebba26f4dbcfe7318e4a263c54e9cf42-Paper-Conference.pdf>
- NeurIPS record：<https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html>

**OBSERVED-CODE / repository tree**：pinned tree 沒有 Python source、`train.sh`、
`requirements.txt`、設定檔或 checkpoint。可見檔案只有 `README.md`、`LICENSE`、
`figures/Architecture.jpg`、三個 `.gitignore` 與空的 `Datasets/`、
`evaluation/`、`models/` 目錄。README 要使用者把程式碼另存為
`igad_module.py`，並把執行範例標為 `Uploading....`；README 內提到的
`IGN_Ordinary.py`、`FITS_IGAD.py` 也不在 pinned tree。

因此，這個 commit 提供的是整合說明與程式片段，不是可直接重跑論文主表的
完整實作。若 G0 只檢驗 sampler，可以依 README 明確片段重建最小函式；若宣稱
「重現官方 IGAD 訓練結果」，目前證據不足，應標為
`G0_IMPLEMENTATION_BLOCKED` 或另行取得作者程式。

論文相關數學段落是 Section 3.3.2--3.3.4（頻域取樣、idempotent、tightness）與
Appendix E.8（pseudo-code）。論文 Equation (11) 將
`lambda_rec L_recon + lambda_idem L_idem + lambda_tight L*_tight` 都列入總損失；
這和 README 的整合片段有差異，詳見下文。

## FFT 軸向與統計估計

README 的 `IdempotentLoss.forward` 對輸入形狀的註解是
`(Batch, Length, Feature)`。程式先做：

```python
idem_data = input_data.permute(0, 2, 1)  # (B, F, L)
freq = torch.fft.fft(x, dim=-1)
```

**OBSERVED-CODE**：FFT 的最後一軸是時間長度 `L`，每一個通道各自做完整
complex FFT；沒有使用 `rfft`。`get_freq_means_and_stds` 接著做：

```python
real_mean = freq.real.mean(dim=0)
real_std  = freq.real.std(dim=0)
imag_mean = freq.imag.mean(dim=0)
imag_std  = freq.imag.std(dim=0)
```

所以，在 `freq.shape == (B, F, L)` 時，四個統計量的形狀都是 `(F, L)`，只沿
當前 mini-batch `B` 聚合；每個通道、每個頻率 bin 的 real/imag 部分各自估計
平均與標準差。`stack(...).unsqueeze(0).repeat(B, ...).unbind(dim=1)` 只是把
同一份 `(F, L)` 統計複製給 B 個輸出樣本。

**OBSERVED-CODE**：

```python
freq_real = torch.normal(real_mean, real_std)
freq_imag = torch.normal(imag_mean, imag_std)
freq = freq_real + 1j * freq_imag
noise = torch.fft.ifft(freq, dim=-1)
return noise.real
```

在這個呼叫形狀下，各 batch row、各 channel、各頻率 bin 的 real/imag 是
element-wise Gaussian draw。程式沒有估計或使用 channel 間 covariance，也沒有
估計不同 frequency bin 間 covariance；M0 是獨立的 scalar Gaussian sampler。

**CAVEAT（PyTorch 版本）**：`std(dim=0)` 沒有傳 `correction`。依目前 PyTorch
API，預設 `correction=1`（sample standard deviation）；當 `B=1` 時自由度不足，
可能得到 `NaN`。此 repository 沒有版本鎖定檔，因此 G0 應記錄實際 PyTorch 版本，
並至少用 `B>1`；不要把 tiny-batch 的數值行為推廣成方法性質。

官方 API：<https://pytorch.org/docs/stable/generated/torch.std.html>。

**DERIVED**：batch 統計是 conditional on the current mini-batch，而非全訓練集
或每個樣本自己的頻譜。換 batch composition、`B` 或窗口混合方式，都可能改變
抽樣分布。論文 Section 3.3.2 只寫「計算 Re/Im 的 mean and standard deviation」，
沒有明確寫出 reduction axis；pinned README 的 `mean(dim=0)` 才給出可執行的
mini-batch 定義。

## `ifft(...).real` 的有效頻譜

設 sampler 產生的完整頻譜為 `Z[k]`，`k=0,...,L-1`，而程式回傳

```text
y[n] = Re(IDFT(Z)[n]).
```

**DERIVED**：`y` 的實數 DFT 並不是原樣的 `Z`，而是 Hermitian projection：

```text
Y[k] = ( Z[k] + conj(Z[-k mod L]) ) / 2.
```

因此：

- `k=0` 的有效係數是 `Re Z[0]`；
- `L` 為偶數時，Nyquist bin `k=L/2` 的有效係數是 `Re Z[L/2]`；
- 其他正負 bin 成為共軛對 `Y[-k] = conj(Y[k])`。

**OBSERVED-CODE**：README 直接對完整 FFT 的任意 `freq_real + i*freq_imag` 做
`ifft`，最後只取 `.real`；沒有在頻域先建立 conjugate symmetry，也沒有說明
DC/Nyquist 的特殊處理。

**CAVEAT**：獨立抽樣的 `Z` 一般不是實數序列的合法 DFT；`.real` 會把它投影到
可由實數時間序列表示的子空間，並改變原本抽出的係數、相位、能量與跨通道關係。
因此，直接把 sampler 換成 `rfft` 或只抽正頻率，會同時改變有效分布，不能把
差異單獨歸因於 covariance。G0 應以生成後 `y` 的 `rfft(y)` 作為有效頻譜檢查，
分開報告 DC、Nyquist 與正頻率 bin。

## Loss wiring 與可重現性 caveat

### README 整合片段的實際路徑

**OBSERVED-CODE**：`forward` 先算：

```python
loss_rec = F.mse_loss(input_data, output_data, reduction='none') \\
    .reshape(cur_batch_size, -1).mean(dim=-1)
```

這份 `loss_rec` 後來被用來形成
`loss_tight_clamp = alpha * loss_rec`，再參與
`torch.tanh(loss_tight / loss_tight_clamp) * loss_tight_clamp`；最後的
`loss_rec = loss_rec.mean()` 沒有進入 return。故註解所說「for thresholding (not
for optimization)」並不完全符合 autograd 行為：若 `output_data` 帶有 gradient，
clamp 路徑仍會把 `loss_rec` 的梯度傳回 `output_data`。這是由程式圖推導的
**DERIVED** 結果，需用小型 autograd probe 才能量化其大小。

**OBSERVED-CODE**：README training loop 的主重建損失是外部的
`main_loss = self.rec_criterion(output, target_data)`，總損失為
`main_loss + igad_loss_value`。`IdempotentLoss.forward` 本身只 return
`idem_weight * loss_idem + tight_weight * loss_tight`，沒有 return 或加總上面
那個 `loss_rec.mean()`。

**OBSERVED-PAPER**：論文 Equation (11) 把 `lambda_rec L_recon` 作為正式總目標的
一部分；Appendix E.8 pseudo-code 也以 `(recon_data - data).pow(2)` 示意
`loss_rec`，再加上 idempotent 與 tightness loss。README 的整合範例改成外部
`rec_criterion(output, target_data)` 並固定係數 1，並不是一段可直接聲稱與論文
實驗完全相同的 reference implementation。

### frozen copy、模式與梯度

**OBSERVED-CODE**：每次 `forward` 先執行
`self.training_model_copy.load_state_dict(training_model.state_dict())`。
copy 的參數被設為 `requires_grad=False`；但 README 沒有呼叫
`self.training_model_copy.eval()`。因此若底層 model 含 Dropout 或 BatchNorm，
copy 的 train/eval mode 與 running-buffer 行為取決於呼叫者，不能從片段推得
「frozen copy 等於 deterministic target」。

`fz = training_model(z)`、`f_z = fz.detach()`、`ff_z = training_model(f_z)`、
`f_fz = self.training_model_copy(fz)` 的路徑符合論文把現行模型與 frozen copy
分成兩個 instantiation 的描述；參數 frozen 不等於對 `fz` 的梯度被切斷。

**CAVEAT**：README 的 validation 範例只呼叫 `self.model.eval()`，沒有明確把
`self.ign.training_model_copy` 設成 eval。要聲稱 validation loss 可比較，需先
固定 model mode、BN buffer 與 stochastic layer 的處理。

## M3 shared-phase prior art

M3 的想法已有明確的 multivariate surrogate 先例，不能當成新的核心方法。

### 經典 primary source

Prichard & Theiler, *Generating surrogate data for time series with several
simultaneously measured variables*（1994）：

- arXiv record：<https://arxiv.org/abs/comp-gas/9405002>
- raw PDF：<https://arxiv.org/pdf/comp-gas/9405002>
- related Physical Review Letters DOI：<https://doi.org/10.1103/PhysRevLett.73.951>

其 multivariate construction 可寫為：對每個通道
`X_j(f)=A_j(f) exp(i phi_j(f))`，對每個頻率抽一個 random phase
`varphi(f)`，再對所有通道使用同一個 phase：

```text
X_tilde_j(f) = X_j(f) exp(i varphi(f)),
x_tilde_j = IDFT(X_tilde_j).
```

**OBSERVED-PAPER**：論文指出同一 `varphi(f)` 加到所有 `j`，可保留所有 pairwise
cross-spectrum，因為

```text
X_tilde_j(f)^* X_tilde_k(f) = X_j(f)^* X_k(f).
```

這也保留線性 cross-correlation；相位差 `phi_j(f)-phi_k(f)` 不變。
對實數時間序列，實作仍需對正負頻率維持 conjugate symmetry。

### 近年 primary usage

2024 年 *Linear and nonlinear causality in financial markets*（Chaos 34,
113125）在 surrogate realization 中也明確使用同一 random phase 於兩條序列，
以保留 phase difference：<https://doi.org/10.1063/5.0184267>。

### 與本 G0 M3 的關係

`experiments/igad_g0/README.md` 將 M3 定義為：從單一真實樣本開始，在每個正頻率
對所有通道乘同一隨機 phase，負頻率取共軛。這個定義比 IGAD M0 的獨立 Gaussian
real/imag sampler 更接近上述 canonical shared-phase surrogate，而且保留該樣本
的跨通道 phase difference。

但 M3 與 M0/M1/M2 的條件化單位不同：M0/M1/M2 從 mini-batch 統計抽新頻譜，M3
以單一真實樣本的幅度為條件。故 M3 的結果只能回答「共享 phase 的既有 surrogate
在這個機制測試中保留了多少跨通道關係」，不能直接當成同一 covariance family
裡的公平容量比較。這也是 README 要求分開解讀的理由。

shared-phase surrogate 的經典 null 假設是線性、Gaussian、stationary process；
它不保證保留非線性、非平穩或高階相位耦合。若 G0 觀察到 M3 的 cross-spectrum
較好，這只能支持其保留二階線性關係，不能宣稱它恢復了完整 causal/dynamic
structure。

## 對 G0 的直接影響

1. M0 的「跨通道獨立」是 pinned README 明確實作事實；不是由論文摘要推測。
2. `ifft(...).real` 必須視為一個額外的 Hermitian projection；檢驗應以輸出
   `rfft` 為準，不能把未投影的 sampled full FFT 當成有效頻譜。
3. 論文只說 mean/std，README 才把它落成 mini-batch `dim=0`；batch size、
   PyTorch `std` correction 與 mode 要列入 protocol caveat。
4. M3 是已有 1994 multivariate shared-phase surrogate 的重現型 baseline；若
   M3 勝出，結果首先代表 baseline 的條件與 M0 不同，不能直接構成新方法貢獻。
5. 官方 pinned commit 缺少可執行完整程式，G0 可以做 sampler-only mechanism
   audit，但不得把結果寫成已重跑 IGAD paper benchmark。
