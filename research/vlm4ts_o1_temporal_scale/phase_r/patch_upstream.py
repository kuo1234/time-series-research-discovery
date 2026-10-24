"""Apply the pre-registered neutral patches B1, B2, B6 (Amendment 1) to the 0be0fc5 checkout.

Each patch is an exact-once string replacement; any mismatch aborts. Unified diffs and SHA-256 are written
to <run>/patches/. No upstream code is copied into this repository.
Usage: python patch_upstream.py <checkout> <run_dir>
"""
import hashlib, json, pathlib, subprocess, sys

SHA = "0be0fc57112debc488b646202884547465d4a0fa"
PATCHES = [
    ("B1", "src/models/vision_inference.py",
     '            "--n_shot",           args.n_shot,\n', ''),
    ("B2", "src/models/vision_inference_subproc.py",
     '    semi_supervised = args.semi_supervised,\n', ''),
    ("B6", "src/evaluation/evaluation.py",
     'f"{file_name}_agg_allshot.npy"', 'f"{file_name}_agg.npy"'),
]

def main(checkout, run):
    co, run = pathlib.Path(checkout), pathlib.Path(run)
    head = subprocess.check_output(["git", "-C", str(co), "rev-parse", "HEAD"], text=True).strip()
    assert head == SHA, f"HEAD {head} != {SHA}"
    dirty = subprocess.check_output(["git", "-C", str(co), "status", "--porcelain", "--untracked-files=no"], text=True)
    assert dirty.strip() == "", "checkout not clean before patching"
    out = run / "patches"; out.mkdir(parents=True, exist_ok=True)
    manifest = {"upstream_commit": SHA, "patches": []}
    for pid, rel, old, new in PATCHES:
        p = co / rel; txt = p.read_text()
        n = txt.count(old)
        assert n == 1, f"{pid}: expected exactly 1 match in {rel}, found {n}"
        p.write_text(txt.replace(old, new))
        diff = subprocess.check_output(["git", "-C", str(co), "diff", "--", rel], text=True)
        (out / f"{pid}.diff").write_text(diff)
        manifest["patches"].append({"id": pid, "file": rel, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
                                    "patched_file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    names = subprocess.check_output(["git", "-C", str(co), "diff", "--name-only"], text=True).split()
    assert sorted(names) == sorted(r for _, r, _, _ in PATCHES), names
    (out / "patches_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("PATCH_OK", json.dumps(manifest))

if __name__ == "__main__":
    main(*sys.argv[1:3])
