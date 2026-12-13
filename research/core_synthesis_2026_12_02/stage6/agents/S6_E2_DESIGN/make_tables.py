"""由 JSON 產生備忘錄用的 markdown 表（避免手抄）。python3 make_tables.py [proxy|clip|audit|align]"""
import glob, json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
def f2(x): return f"{x:.2f}"
def pair(g, k): return f"{g[k]['id'][0]:.2f}／{g[k]['ho'][0]:.2f}"
def proxy():
    print("| 條件 | α／κ | `prereg` LR | `prereg` GBM | `ext` LR | `ext` GBM | `pool_px` | `sdiff_px` | oracle primary | oracle aligned |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    order = ["alpha_f0.75_raw","alpha_f0.75_null","alpha_f1.0_raw","alpha_f1.0_null","alpha_f0.5_null","naive_f0.75_raw","naive_f0.75_null",
             "decoy_f0.5_raw","decoy_f0.75_raw","decoy_f1.0_raw","decoy_f0.5_null","decoy_f0.75_null","decoy_f1.0_null"]
    for nm in order:
        p = H / f"results2/proxy_{nm}.json"
        if not p.exists(): continue
        d = json.load(open(p)); r = d["frozen"]; g = r["g2"]; o = r["g1"]
        print(f"| {nm} | {d['cfg']['alpha_adj']:.2f} | {pair(g,'prereg|lr')} | {pair(g,'prereg|gbm')} | {pair(g,'ext|lr')} | {pair(g,'ext|gbm')} | {pair(g,'pool_px|lr')} | {pair(g,'sdiff_px|lr')} | {o['primary']['id'][0]:.2f}／{o['primary']['ho'][0]:.2f} | {o['aligned']['id'][0]:.2f}／{o['aligned']['ho'][0]:.2f} |")
def clip():
    print("| 條件 | κ | 空間 | primary 同分布 [95% CI] | primary 留出 [95% CI] | 配對 AUC（id／ho） | aligned（id／ho） | energy（id／ho） | 打亂參考（id／ho） | gate 1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(str(H / "results2_lab/clip_*_eval*.json"))):
        d = json.load(open(f)); nm = Path(f).stem.replace("clip_", "")
        for sp in ("raw", "frozen"):
            g = d[sp]["g1"]; s = d[sp]["g3"]["oracle_primary_shuffled_refs"]; p = g["primary"]
            ok = p["id"][0] >= .75 and p["ho"][0] >= .75
            print(f"| {nm} | {d['cfg']['alpha_adj']:.2f} | {sp} | {p['id'][0]:.3f} [{p['id'][1]:.2f},{p['id'][2]:.2f}] | {p['ho'][0]:.3f} [{p['ho'][1]:.2f},{p['ho'][2]:.2f}] | {p['id_paired']:.2f}／{p['ho_paired']:.2f} | {g['aligned']['id'][0]:.3f}／{g['aligned']['ho'][0]:.3f} | {g['energy']['id'][0]:.3f}／{g['energy']['ho'][0]:.3f} | {s['id'][0]:.3f}／{s['ho'][0]:.3f} | {'通過' if ok else '未過'} |")
def audit():
    d = json.load(open(H / "results2_lab/eval_only_audit.json"))
    print("| 條件 | 空間 | `prereg` LR | `prereg` GBM | `tscal` LR | `pool_px` LR | `ext` LR | `ext` GBM |")
    print("|---|---|---|---|---|---|---|---|")
    for nm, sps in d.items():
        for sp, r in sps.items():
            def q(k): return f"{r[k]['cv_id'][0]:.2f}／{r[k]['ho'][0]:.2f}"
            print(f"| {nm.replace('clip_','').replace('_eval','')} | {sp} | {q('prereg|lr')} | {q('prereg|gbm')} | {q('tscal|lr')} | {q('pool_px|lr')} | {q('ext|lr')} | {q('ext|gbm')} |")
if __name__ == "__main__":
    {"proxy": proxy, "clip": clip, "audit": audit}[sys.argv[1]]()
