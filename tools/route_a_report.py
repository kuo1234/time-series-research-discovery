"""Post-primary descriptive report; never changes scores/thresholds/terminal."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from tools.swat_p2_metrics import ranking


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'experiments/routes_review'
    evidence=json.loads((out/'metrics.json').read_text())
    runtime=json.loads((out/'runtime.json').read_text())
    manifest=json.loads((out/'manifest.json').read_text())
    with (out/'scores.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    with (out/'private/test2.csv').open(newline='',encoding='utf-8-sig') as stream:
        labels=np.array([int(r['Attack']) for r in csv.DictReader(stream)])
    endpoints=np.array(manifest['test_starts'])+223
    test=[r for r in rows if r['role']=='test']
    stats={name:ranking(labels[endpoints],np.array([float(r[name]) for r in test])) for name in evidence['metrics']}
    (out/'ranking.json').write_text(json.dumps({'scope':'post-primary descriptive endpoint-window ranking; overlapping windows and event-length weighting; not used for selection or terminal', 'arms':stats},indent=2),encoding='utf-8')
    lines=['# #16–#18 審查及一次 HAI GPU 驗證結果','',
        '**唯一最終判定：`'+evidence['terminal']+'`。**',
        '', '三條低成本審查完成後，依最新聊天授權只執行 A。A1 未顯示獨特配對關係增益；本次停止，不訓練 adapter、不追加 B/C GPU、不調整已觀察結果。', '',
        '| 路線 | 低成本審查 gate | 決策 |','|---|---|---|',
        '| #16 A | `A_DATA_AND_NOVELTY_RESEARCHABLE` | 選入一次預先鎖定的否證 pilot；以下結果不支持推進 |',
        '| #17 B | `B_DATA_OR_BUDGET_BLOCKED` | 針對審查中的小時區塊設計；300 小時是可修改的設計選擇，不是 Issue 的必要條件 |',
        '| #18 C | `C_RELATION_DATA_OR_NEGATIVES_INVALID` | 缺少已驗證的同模式 donor 條件，且廣泛機制已與文獻重疊 |','',
        '完整文獻、官方程式碼與八個歷史案例的審查見各路線 REVIEW.md。原 SWaT 48 案例僅作開發診斷，未用於此測試；歷史 P2 STOP 不變。', '',
        '## 固定閾值下的結果','',
        '各臂使用同一批 300 個不重疊正常校準視窗，各自取第 286 個排序值，嚴格大於才告警；名目 5% 視窗上尾不是經證明的部署 FAR。測試為完整 HAI 22.04 test2，1,475 個 224 秒視窗、步長 56 秒。決策僅在視窗末秒可用，末秒落在攻擊內才算命中；沒有 point adjustment 或事後閾值選擇。','',
        '| 固定評分器 | 事件命中 / 17 | 正常告警視窗 % | 正常告警決策 / 小時 | 合併正常告警段 / 小時 |','|---|---:|---:|---:|---:|']
    for name,m in evidence['metrics'].items():
        lines.append(f"| {name} | {m['event_hits']} / 17 | {100*m['normal_decision_fraction']:.2f} | {m['normal_alarm_decisions_per_hour']:.3f} | {m['merged_normal_alarm_episodes_per_hour']:.3f} |")
    a=evidence['metrics']['A1']
    lines += ['', 'A1 比 A0 多命中 5 個事件，但 A-ind 命中完全相同的 5 個事件；打亂參考配對的 donor 控制反而命中 6 個。數值 AR1/ARX、既有同列 patch NN 及 I-half 各命中 7 個。A1 也未降低相對主要控制的正常告警段率。這些結果足以否證本次預設的獨特關係增益門檻；不能把 A0 改善解讀成新關係機制成立。', '',
        f"A1 為 {a['event_hits']}/17（{a['event_recall']:.1%}），正常告警決策 {a['normal_alarm_decisions']} 次，合併為 {a['merged_normal_alarm_episodes']} 段。正常機會曝露為 {a['normal_exposure_hours']:.4f} 小時（1,356 個完整正常支援視窗 × 56 秒）；這是抽樣決策機會的分母，**不是**完整 23 小時的物理正常時間。119 個含攻擊支援的視窗不計正常分母。最早決策在第 223 秒，最後 32 秒無完整視窗決策。", '',
        'A1 五次命中的延遲為 42、50、103、113、81 秒；條件中位數 81 秒，另 12 次漏報的延遲為 null，不能用命中延遲掩蓋漏報。','',
        '## 預設推進門檻逐項核對','', '| 對照／限制 | 通過 |','|---|---|']
    for name,passed in evidence['conditions'].items(): lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} |")
    lines += ['', '所有條件須同時成立。A1 未比 A-ind、donor、AR1/ARX 各多至少兩個事件，也劣於 I-half；即使低於四段／小時的單項限制，仍必須 STOP。', '',
        '## 不確定性與次要排序','',
        '一段正常錄製與一段測試錄製，沒有獨立 episode 重複，因此無法估計跨 episode 信賴區間。以下是固定 17 個事件的配對 bootstrap（seed 20261024，2,000 次）描述區間；不能當作獨立樣本的統計顯著性或泛化證據。', '',
        '| A1 減對照的召回率差 | 點估計 | 描述性 95% 區間 |','|---|---:|---|']
    for name in ['A0','A_ind','ARX','I_half','native_core']:
        c=evidence['paired_event_contrasts'][name]; lo,hi=c['descriptive_iid_event_bootstrap_95ci']
        lines.append(f"| A1 − {name} | {c['recall_contrast_left_minus_right']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', 'A-ind 的 [0,0] 只反映本次命中向量相同，不證明等效。下表排序在主要結果封存後才產生，使用決策末秒的 Attack 標籤；視窗重疊且長事件權重較高，只作描述。沒有用它重選方法、閾值或 terminal。', '',
        '| 評分器 | endpoint-window AUROC | AP |','|---|---:|---:|']
    for name,s in stats.items(): lines.append(f"| {name} | {s['AUROC']:.4f} | {s['AP']:.4f} |")
    lines += ['', '## 逐事件延遲（秒；— 為漏報）','',
        '起迄均為 test2 起點後的秒數，含端點；以實際 CSV Attack 的連續區段定義，不以手冊計畫時間猜測一秒邊界。', '',
        '| 事件 | 起–迄 | A1 | A-ind | donor | ARX | patch NN | I-half | native core |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,e in enumerate(a['events']):
        ds=[evidence['metrics'][name]['events'][i]['delay_seconds'] for name in ['A1','A_ind','A_donor','ARX','patch_column','I_half','native_core']]
        lines.append(f"| {i+1} | {e['start']}–{e['end']} | "+' | '.join('—' if d is None else str(d) for d in ds)+' |')
    lines += ['', '## 成本、來源與可重現性','',
        f"- `kuo` / {runtime['device']}，float32 eval、無訓練。1,839 個視窗，全部 {runtime['forward_invocations']} 次 batch forward 成功，9,201 image equivalents：joint 1,841，I-half 3,680，I-full 3,680，包含六次暖機影像。上限 12,000 / 外部 1,200 秒 timeout。",
        f"- 整段 acquisition {runtime['elapsed_seconds']:.3f} 秒；CUDA 最大配置 {runtime['max_cuda_memory_bytes']/1024**2:.1f} MiB。編碼計時 joint {runtime['timings']['joint']['encode']:.3f}、I-half {runtime['timings']['independent_half']['encode']:.3f}、I-full {runtime['timings']['independent_full']['encode']:.3f} 秒。這是一次交錯批次觀察，不是穩定的吞吐或速度提升保證。",
        f"- 原始 token 快取上的 CPU 評分／評估 {evidence['cpu_scoring_seconds']:.3f} 秒（此計時不含較早的 numeric_scores 呼叫）。數值方法與各種快取控制不需要新增 encoder；未量測可泛化的端到端數值速度比。",
        '- 執行前 seal：`fdfd3b89d546a07dee0f3ba22c1f41570982f5ba`；sealed.tar SHA256 `3aa1e25aea75e3976aa8d92a59e8673c1e53829fb65592fb8d677d1fe2fbef1b`；remote manifest SHA256 `2c794ab71727b92a93e5095eff4d1d1b8b1b7eb757be535c42e68f96de8f12c3`。PR 分支僅將相同程式碼 cherry-pick 到目前 main；實驗沒有重跑。',
        '- `runtime.json`、`encode_ledger.json`、`scores.csv`、`metrics.json`、`native_parity_sealed.json` 保留執行／數據／快取 SHA 與完整數字。測試標籤在全部分數落盤後才用於主要評估。原始 CSV、prepared arrays、token caches 留在 ignored private 目錄與隔離遠端目錄，不提交。',
        '- 直接呼叫官方 pinned functions 的 CPU parity 通過，最大 map/vector 誤差 < 8.4e−17；最初 NaN 邊界移植失敗與修正均保留，修正在首個 GPU forward 前完成。', '',
        '## 解讀限制與較低成本方向','',
        'P1_FT03（回水流量）與 P1_PIT01（熱交換器出口壓力）同屬 P1，但手冊未提供兩者的直接因果／鄰接真值。全部 17 個一般攻擊事件都保留，包括可能未作用於此 pair 的事件。本次既不能否證所有關係型異常方法，也不能聲稱有 relation-only GT 或普遍超越 ViT4TS。', '',
        '`native_core` 忠實涵蓋官方 median-memory、多尺度 patch 比對、harmonic map 與上採樣聚合，但沿用本研究 renderer、train-only bank 與固定校準，且為因果末秒決策移除離線未來視窗 stitching；屬原方法 score-core 對照，不是完整官方 benchmark 重現。', '',
        '較簡單的對照是數值 ARX，或同樣只需一張影像的既有 patch NN；尚未比較完整評分成本，不能宣稱 patch NN 比 A1 更省。兩者事件召回均未低於 A1。ARX 的正常告警段率亦較低，但仍漏掉 10/17 事件，故不能直接當作可部署偵測器。沒有證據支持在此基礎上追加 adapter 訓練或選擇性第二編碼。若未來重啟，須先建立真正獨立的 episode 與可信模式／target 覆蓋，再提出新假說；本次不自動追加執行。', '',
        '官方來源：[HAI pinned README](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/README.md)、[HAI technical manual](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf)、[ViT4TS native code](https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models)。HAI 的 README/manual CC BY-SA 4.0 與 metadata CC BY 4.0 衝突保留，不重新散布 raw data。','']
    (root/'research/proposal_a_time_aligned_relation/PILOT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Report and descriptive ranking generated; primary metrics unchanged:', hashlib.sha256((out/'metrics.json').read_bytes()).hexdigest())


if __name__=='__main__': main()
