"""freeze1.py write | verify. Digests of every program, prompt and setting the confirmation uses."""
import json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import flow as F, judge as J, core as C1, synth1 as S, ro5
W = F.K.C.WORK; HERE = W / "p1"; P = HERE / "freeze.json"
P1 = ("core.py", "flow.py", "judge.py", "design1.py", "synth1.py", "run_batch.sh", "night.sh", "freeze1.py", "serve.env"); CODE = ("cells6.py", "compose6.py", "combine6.py", "round2.py", "round3.py", "ro5.py", "propose.py", "vp_common.py", "n0.py", "gen_synth.py")
def now():
    h = {f"p1/{f}": ro5.sha((HERE / f).read_bytes()) for f in P1} | {f"code/{f}": ro5.sha((W / "code" / f).read_bytes()) for f in CODE} | {"serve5.sh": ro5.sha((W / "serve5.sh").read_bytes())}
    for n, k in (("v3", "V3CODE"), ("v4", "V4PLAN")): h |= {f"{n}/{f.name}": ro5.sha(f.read_bytes()) for f in sorted(Path(os.environ[k]).glob("*")) if f.suffix in (".py", ".json")}
    c = F.K.B4.CFG; used = ("odd", "center", "first", "micro")
    return dict(files=h, prompts={k: c["prompts"][k] for k in used}, system=c["system"], model=c["model"], served=c["served"], image="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286", revision="4d35041fcd017a5608bd83bb65388757919d029c", serve=(HERE / "serve.env").read_text().split(),
                caps=F.CAP, views=F.VIEWS, up=2, down=.5, confirm_same="veto", boxes="Bi .1 of the changed curve", peak="micro, else highest original point of the agreed section, else highest original point of the box", batches={k: list(v) for k, v in S.BATCH.items()}, fixed_root={k: v[0] + 100 for k, v in S.BATCH.items()},
                bootstrap=dict(seed=4218402, draws=10000), safety_for_shift=list(J.SAFETY), packages=subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True).stdout.split())
if sys.argv[1] == "write":
    assert not any((W / f"private/synth/p1{b}").exists() for b in ("check", "shift")) and not P.exists(); P.write_text(json.dumps(dict(status="FROZEN", utc=datetime.now(timezone.utc).isoformat(), protocol="parallel-20261224.1, line VLM, amended", **now()), indent=1, sort_keys=True)); print("FREEZE", ro5.sha(P.read_bytes()))
else:
    a, b = json.loads(P.read_text()), json.loads(json.dumps(now())); bad = [k for k in b if a[k] != b[k]]; assert not bad, bad; print("VERIFIED", ro5.sha(P.read_bytes()))
