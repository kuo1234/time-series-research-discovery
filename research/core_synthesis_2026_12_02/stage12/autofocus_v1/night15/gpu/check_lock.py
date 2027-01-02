"""Reconstruct the lock digest locally from public source files and public metadata."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebuild(here, base):
    dependencies = {name: digest(base/d/name)
                    for d, names in (("night13_plan", "rank13 shared12 branches13 seal13 cf13"),
                                     ("night14_plan", "gpu14 deps14"))
                    for name in (k+".py" for k in names.split())}
    prototype = {p.name: digest(p) for p in (base/"night15_plan").iterdir() if p.suffix in (".py", ".md")}
    env = dict(os="Windows", arch="AMD64", python="3.12.0", gpu="NVIDIA GeForce RTX 3070",
               cuda="12.8", driver="621.47", threads=1, tf32=False, batch=8,
               inference=True, precision="fp32", storage="fp16",
               packages=dict(torch="2.8.0+cu128", torchvision="0.23.0+cu128", open_clip_torch="3.2.0",
                             numpy="1.26.4", scipy="1.16.3", pandas="2.3.3", safetensors="0.8.0", timm="1.0.22"))
    pins = {"eng.py": "e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee",
            "frame.npy": "276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9",
            "weights": "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"}
    engineering = dict(smoke="177fd8c60343dcd29b8333e04866b7c10dba24fcccba4ebb82d10858d11fd66b",
                       dev="df512d955b8386b291deda1d1618bcb95b19ac12d42c770528e7ff0d978a05e5")
    cfg = dict(analysis={p: digest(here/p) for p in ("audit.py", "test_gpu.py", "controls.py")},
               launcher=digest(here/"launch.py"), prototype=prototype, protocol=digest(here/"protocol.md"),
               seeds=dict(smoke=[15000], dev=list(range(15001, 15009)), holdout=list(range(15101, 15121)),
                          g2=list(range(15201, 15221))), pins=pins, dependencies=dependencies,
               engineering=engineering, locked_utc="2026-12-27T15:11:02.067184+00:00", env=env)
    result = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if result != "df6616ed9a3c04e5651b900e9eb14f0fc1c0156650c90b7a7eac9c19d9dd14a0":
        raise ValueError("NIGHT15 G lock mismatch")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    print("LOCK VERIFIED", rebuild(root, next(d for d in root.parents if (d/"night15_plan").is_dir())))
