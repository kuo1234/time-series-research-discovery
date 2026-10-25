"""Verify/copy the explicit original P0.5 artifacts; never deserialize a model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

MODEL_SHA = "68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483"
SCORES_SHA = "7055e95367525cf3d53eae549bbb723fd1875c53ae3a690ce8e29e5a35da4961"
FILES = ("heads.pkl", "scores_and_labels.json", "scores_manifest.json",
         "pre_run_manifest.json", "metrics.json", "evaluation_repair.json", "environment.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(source):
    source = Path(source)
    missing = [name for name in FILES if not (source / name).is_file()]
    if missing:
        raise ValueError("ARTIFACT_UNAVAILABLE: " + ", ".join(missing))
    manifest = json.loads((source / "scores_manifest.json").read_text(encoding="utf-8-sig"))
    repair = json.loads((source / "evaluation_repair.json").read_text(encoding="utf-8-sig"))
    hashes = {name: digest(source / name) for name in FILES}
    if hashes["heads.pkl"] != MODEL_SHA or manifest["model_sha256"] != MODEL_SHA:
        raise ValueError("ARTIFACT_HASH_MISMATCH: original model")
    if hashes["scores_and_labels.json"] != SCORES_SHA or manifest["scores_sha256"] != SCORES_SHA:
        raise ValueError("ARTIFACT_HASH_MISMATCH: original scores")
    for name, key in (("heads.pkl", "model_sha256"), ("scores_and_labels.json", "scores_sha256"),
                      ("metrics.json", "metrics_sha256")):
        if repair[key] != hashes[name]:
            raise ValueError("ARTIFACT_HASH_MISMATCH: repair receipt " + name)
    if repair["training_rerun"] or repair["scoring_rerun"]:
        raise ValueError("Unexpected retraining/rescoring in original receipt")
    return {"status": "ORIGINAL_ARTIFACTS_VERIFIED", "hashes": hashes,
            "model_deserialized": False,
            "limit": "Consistency check only; not proof against all external label access."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--copy-to", type=Path)
    args = parser.parse_args()
    report = verify(args.source)
    if args.copy_to:
        if args.copy_to.exists() and any(args.copy_to.iterdir()):
            raise ValueError("Copy destination must be empty")
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copyfile(args.source / name, args.copy_to / name)
        if verify(args.copy_to)["hashes"] != report["hashes"]:
            raise ValueError("Copied artifact verification failed")
        report["copy_verified"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
