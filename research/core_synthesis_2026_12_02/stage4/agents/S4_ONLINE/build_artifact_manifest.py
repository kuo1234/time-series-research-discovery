#!/usr/bin/env python3
"""Build a deterministic SHA-256 inventory for the local S4_ONLINE deliverables."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifact_manifest.json"
LEGACY_OUTPUT = ROOT / "local_artifact_manifest.json"


def main() -> None:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path in {OUTPUT, LEGACY_OUTPUT}:
            continue
        relative = path.relative_to(ROOT)
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        data = path.read_bytes()
        files.append({
            "path": relative.as_posix(),
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "all regular local deliverable files under this directory, excluding both manifest files and Python caches",
        "file_count": len(files),
        "files": files,
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    OUTPUT.write_text(payload)
    legacy = {
        "created_utc": manifest["created_utc"],
        "scope": "Compatibility pointer; artifact_manifest.json is the canonical complete inventory.",
        "canonical_manifest": OUTPUT.name,
        "canonical_manifest_sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }
    LEGACY_OUTPUT.write_text(json.dumps(legacy, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {len(files)} file hashes to {OUTPUT}")


if __name__ == "__main__":
    main()
