#!/usr/bin/env python3
"""Acquire reviewed private inputs, with bounded memory and verified checksums.

This performs no canonicalization, training, Kaggle submission or shutdown.
Kaggle authentication is read from an environment variable or a mode-0600 file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.runtime import redact_sensitive


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        before, after = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if before.scheme == "https" and after.scheme != "https":
            raise ValueError("Refusing insecure download redirect")
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        def origin(url):
            return (url.scheme.lower(), url.hostname, url.port or (443 if url.scheme == "https" else 80))
        if result and origin(before) != origin(after):
            result.remove_header("Authorization")
        return result


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _verify(path, source):
    if source.get("max_bytes") is not None and Path(path).stat().st_size > int(source["max_bytes"]):
        raise ValueError("Download exceeds size budget")
    expected = source.get("sha256")
    sha = digest(path)
    if expected and sha != expected:
        raise ValueError("SHA-256 mismatch for " + source["name"])
    if source.get("md5") and digest(path, "md5") != source["md5"]:
        raise ValueError("Provider MD5 mismatch for " + source["name"])
    return sha


def fetch(source, directory, *, token=""):
    filename = source["filename"]
    if not isinstance(filename, str) or filename in {"", ".", ".."} or Path(filename).name != filename:
        raise ValueError("Download filename must be a single basename")
    target = directory / filename
    directory.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    cached = False
    if target.exists():
        try:
            _verify(target, source)
            cached = True
        except ValueError:
            pass
    if not cached:
        request = urllib.request.Request(source["url"], headers={"User-Agent": "CASMI26-Stage3/1"})
        if token:
            request.add_header("Authorization", "Bearer " + token)
        opener = urllib.request.build_opener(SafeRedirect())
        try:
            with opener.open(request, timeout=60) as response, temporary.open("wb") as handle:
                received = 0
                while chunk := response.read(4 * 1024 * 1024):
                    received += len(chunk)
                    if source.get("max_bytes") is not None and received > int(source["max_bytes"]):
                        raise ValueError("Download exceeds size budget")
                    handle.write(chunk)
            _verify(temporary, source)
            temporary.replace(target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    sha = _verify(target, source)
    return {"source": source["name"], "path": str(target), "size_bytes": target.stat().st_size,
            "sha256": sha, "provider_checksum_verified": bool(source.get("sha256") or source.get("md5")),
            "license_id": source["license_id"], "provenance_url": source["url"]}


def fetch_license_sidecars(source, directory):
    """Snapshot provider license/provenance independently; never forward API credentials."""
    records = []
    for sidecar in source.get("license_sidecars", []):
        spec = {**sidecar, "name": source["name"] + ":" + sidecar["name"],
                "license_id": source["license_id"], "max_bytes": sidecar.get("max_bytes", 2 * 1024 * 1024)}
        records.append(fetch(spec, directory))
    return records


def extract_official(archive, root, expected_manifest):
    expected = {Path(row["path"]).name: row["sha256"] for row in expected_manifest["files"]
                if Path(row["path"]).name in {"train.parquet", "test.parquet", "sample_submission.csv"}}
    if set(expected) != {"train.parquet", "test.parquet", "sample_submission.csv"}:
        raise ValueError("Official manifest must contain all three raw inputs")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        members = {}
        for item in handle.infolist():
            name = Path(item.filename).name
            if item.is_dir() or name not in expected:
                continue
            if name in members:
                raise ValueError("Official archive has ambiguous duplicate raw input: " + name)
            members[name] = item
        for name, sha in expected.items():
            if name not in members:
                raise ValueError("Official archive missing " + name)
            target = root / name
            if not target.exists() or digest(target) != sha:
                temporary = target.with_suffix(target.suffix + ".partial")
                try:
                    with handle.open(members[name]) as src, temporary.open("wb") as dst:
                        while chunk := src.read(4 * 1024 * 1024):
                            dst.write(chunk)
                    if digest(temporary) != sha:
                        raise ValueError("Official raw input hash mismatch: " + name)
                    temporary.replace(target)
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
            actual = digest(target)
            if actual != sha:
                raise ValueError("Official raw input hash mismatch: " + name)
    return [{"path": str(root / name), "sha256": sha, "size_bytes": (root / name).stat().st_size}
            for name, sha in expected.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--official-manifest", type=Path)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "sources": [], "errors": [],
              "stage1_ready": False, "candidate_index_built": False}
    token = os.environ.get("KAGGLE_API_TOKEN", "")
    try:
        if args.token_file:
            if args.token_file.stat().st_mode & 0o077:
                raise ValueError("Credential file permissions must be 0600")
            token = args.token_file.read_text().strip()
        plan_sources = json.loads(args.plan.read_text())["sources"]
        report["requested_sources"] = [source["name"] for source in plan_sources]
        for source in plan_sources:
            row = None
            try:
                print(json.dumps({"source": source["name"], "event": "download_start"}), flush=True)
                auth = token if source["name"] == "official" else ""
                if source["name"] == "official" and not auth:
                    raise ValueError("Kaggle token unavailable")
                row = fetch(source, args.root / "downloads", token=auth)
                row["status"] = "data_verified"
                report["sources"].append(row)
                row["license_sidecars"] = fetch_license_sidecars(source, args.root / "downloads" / "provenance" / source["name"])
                if source["name"] == "official":
                    if not args.official_manifest:
                        raise ValueError("Official manifest required before extraction")
                    report["official_raw_files"] = extract_official(row["path"], args.root / "raw",
                                                                   json.loads(args.official_manifest.read_text()))
                row["status"] = "complete"
                print(json.dumps({"source": source["name"], "event": "download_verified", "sha256": row["sha256"]}), flush=True)
            except Exception as error:
                # HTTP exceptions contain signed redirect URLs; archive only category/status.
                failure = {"source": source["name"], "error_class": type(error).__name__}
                if isinstance(error, urllib.error.HTTPError):
                    failure["http_status"] = error.code
                if row is not None:
                    row["status"] = "partial"
                    row["error_class"] = failure["error_class"]
                report["errors"].append(failure)
                print(json.dumps(failure), flush=True)
            report["completed_sources"] = [item["source"] for item in report["sources"] if item["status"] == "complete"]
            report["all_sources_completed"] = len(report["completed_sources"]) == len(plan_sources) and not report["errors"]
            (args.root / "acquisition_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if args.token_file:
            args.token_file.unlink(missing_ok=True)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(redact_sensitive(type(error).__name__), file=sys.stderr)
        raise SystemExit(1)
