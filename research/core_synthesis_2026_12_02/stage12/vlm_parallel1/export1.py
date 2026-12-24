"""Requests of a stage as a folder that another host can send without this code: export1.py SET STAGE OUT [N]"""
import json, shutil, sys
from pathlib import Path
import flow as F, round3, round2
K = F.K; st, stage, out, *n = sys.argv[1:]; out = Path(out); (out / "png").mkdir(parents=True); q, a = F.load(st, stage); todo = {v["body"]: v for x in q for v in x["views"]}
todo = {b: v for b, v in todo.items() if (b in a) == bool(n)}; keep = sorted(todo)[:int(n[0])] if n else sorted(todo)
for b in keep: shutil.copy(F.ROOT / st / stage / "png" / f"{todo[b]['png']}.png", out / "png")
c = K.B4.CFG; names = {todo[b]["prompt"] for b in keep}
(out / "requests.json").write_text(json.dumps(dict(cfg=dict(model=c["model"], served=c["served"], system=c["system"], prompts={k: c["prompts"][k] for k in names}), items=[dict(body=b, png=todo[b]["png"], prompt=todo[b]["prompt"], known=a.get(b)) for b in keep]))); print("EXPORTED", len(keep))
