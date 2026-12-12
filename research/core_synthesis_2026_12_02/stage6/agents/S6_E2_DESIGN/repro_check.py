"""可重現性檢查：以目前程式碼重跑早期條件 structured_f0.5_iso，與先前 results/cond_structured_f0.5_iso.json 比較。"""
import json
import run_final as F
if __name__ == "__main__":
    new = F.run_cond("repro_structured_f0.5_iso", "structured", 0.5, "iso")
    old = json.load(open("results/cond_structured_f0.5_iso.json"))
    for k in ("prereg|LR", "prereg|GBM", "dprof|LR", "colrr|LR", "pool|LR"):
        print(k, "old", [round(x[0], 3) for x in old["auc_raw"][k]], "new", [round(x[0], 3) for x in new["auc_raw"][k]])
