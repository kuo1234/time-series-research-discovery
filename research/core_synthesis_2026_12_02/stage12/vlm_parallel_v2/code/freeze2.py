"""Freeze everything that can influence the confirmation, before that split exists.

    $PY -B freeze2.py freeze --lines R,P     writes public/freeze.json once (refuses if confirm data exist)
    $PY -B freeze2.py verify                 recomputes every digest; logs and Markdown may only grow
"""
import argparse, importlib.metadata as md, json, os, platform, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, ask_local as A, gen_synth as G, zoom as Z, apply as V1

ROOT = C.WORK
CAPS = dict(confirm=dict(R1=1024, R2=4096, G=2048, L=2048, fixed=2624, audit=96), U=dict(R2=2800, G=1400, L=1400))


def code():
    return {p.relative_to(ROOT).as_posix(): dict(sha256=C.sha_file(p), bytes=p.stat().st_size) for p in sorted((ROOT / "code").rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.name[:2] != "._"}


def seals(stage="dev"):
    out = {}
    for d in ("n0", "pseg", "zoom", "cands", "queue", "answers", "pred_r", "pred_p"):
        for p in sorted((ROOT / "private" / d / stage).glob("*SEAL.json")):
            out[p.relative_to(ROOT).as_posix()] = C.sha_file(p)
    for n in ("agg.json", "zgate.json"):
        p = ROOT / "private/eval" / stage / n
        if p.exists():
            out[p.relative_to(ROOT).as_posix()] = C.sha_file(p)
    out[f"private/synth/{stage}/generator.json"] = C.sha_file(ROOT / "private/synth" / stage / "generator.json")
    return out


def model_files():
    d = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" / A.REVISION
    return {p.name: C.sha_file(p) for p in sorted(d.iterdir()) if p.is_file()}


def outside():
    e = {"tri_predict": C.env("TRI") / "predict.py", "nf": C.env("NF_DRIVER") / "nf.py", "evaluator": C.env("NF_EU"), "clip_weights": C.env("VIT_MODEL"), "protocol": C.env("VPLAN") / "protocol.json"}
    e.update({"plan_" + n: C.env("VPLAN") / (n + ".md") for n in ("README", "RUN", "PEAKS", "SYNTH", "PROMPTS", "RETURN")})
    e.update({"zoom_" + n: C.env("ZOOM_CODE") / n for n in Z.PINNED})
    return {k: C.sha_file(v) for k, v in e.items()}


def freeze(lines):
    for d in ("inputs/synth/confirm", "private/synth/confirm", "private/n0/confirm", "private/answers/confirm", "private/n0/U"):
        if (ROOT / d).exists():
            raise SystemExit("exists before the freeze: " + d)
    out = ROOT / "public/freeze.json"
    if out.exists():
        raise FileExistsError("already frozen")
    img = json.loads(subprocess.check_output(["docker", "image", "inspect", "vllm/vllm-openai:qwen4"]))[0]["Id"]
    f = dict(id="vlm-parallel-v2", utc=C.utc(), plan="ebc827ce03060f880c5267e7b29f04c4da36a66a", v1_code="fedc70079da8cd5a378d6e7858b2fd6aa1acf839", lines=lines, caps=CAPS,
             code=code(), dev=seals(), outside=outside(), serving=dict(image=img, vllm=json.loads((ROOT / "logs/vllm_version.json").read_text()), args=(ROOT / "logs/serve_args.txt").read_text().split("\n"), settings=A.SETTINGS, revision=A.REVISION, files=model_files()),
             parameters=dict(roots=G.ROOTS, bases=G.BASES, r1_bases=G.R1_BASES, lam=V1.LAM, ramp=V1.RAMP, widths=Z.WS, step=Z.STEP, references=Z.NREF, radius=Z.RADIUS, bootstrap_seed=6222103, U_seed=4218402),
             software=dict(python=platform.python_version(), machine=platform.machine(), **{p: md.version(p) for p in ("numpy", "scipy", "pandas", "torch", "matplotlib", "pillow", "scikit-learn")}),
             seen=["the complete published v1 results and their review", "v2 DEV results", "a historical v1 replay with old alarms and peak rules", "TSB-AD-U labels and N0 results from earlier rounds; no v2 output has been scored on U"],
             confirm_exists=False)
    out.parent.mkdir(exist_ok=True); C.atomic_bytes(out, C.dump(f)); os.chmod(out, 0o400)
    print("FROZEN", C.sha_file(out), len(f["code"]), "files; lines", lines)


def verify():
    f, bad = json.loads((ROOT / "public/freeze.json").read_text()), []
    for n, v in f["code"].items():
        p = ROOT / n; b = p.read_bytes() if p.exists() else b""
        if C.sha(b[:v["bytes"]] if n.endswith(".md") else b) != v["sha256"]:
            bad.append(n)
    bad += [n for n in code() if n not in f["code"]] + [n for n, h in f["dev"].items() if C.sha_file(ROOT / n) != h]
    bad += [k for k, h in outside().items() if h != f["outside"][k]]
    if bad:
        raise SystemExit("changed after the freeze: " + ", ".join(bad))
    print("FREEZE_OK", C.sha_file(ROOT / "public/freeze.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=("freeze", "verify")); ap.add_argument("--lines", default="R,P"); a = ap.parse_args()
    freeze(a.lines.split(",")) if a.step == "freeze" else verify()
