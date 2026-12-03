"""Private artifact inventory. Never includes file contents or signed download URLs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_manifest(paths, output_path, *, storage_root, run_id, dataset_kind="official"):
    files = []
    for path in sorted({Path(p).resolve() for p in paths}):
        if path.is_file():
            files.append({"path": str(path), "size_bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
    result = {"schema_version": 1, "run_id": run_id, "dataset_kind": dataset_kind,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "storage_root": str(Path(storage_root).resolve()),
              "autodl_persistent_disk": str(Path(storage_root).resolve()).startswith("/root/autodl-tmp/"),
              "files": files}
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
