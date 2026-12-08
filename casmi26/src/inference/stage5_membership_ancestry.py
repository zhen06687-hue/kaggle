"""Historical supervised membership for same-fold Stage5 warm starts.

The old union's manifest, keys and NN source rows remain unchanged. A producer
rebuilds the actual parent/child pools from audited public training rows once.
Runtime rehashes the materialized pool witnesses, checks per-key row subsets,
then validates the old union against its actual historical parent reports. New
weights and embeddings retain their complete current Stage5 provenance.
"""
from __future__ import annotations
from dataclasses import asdict
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil

FORMAT = "casmi26-stage5-historical-membership-ancestry-v1"
MAX_POOL_BYTES = 512 * 1024 * 1024
POOL_FIELDS = {"key", "smiles", "row_ids", "domain_row_ids", "natural_row_ids", "formula", "exact_mass"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def asset(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str):
        raise ValueError("Safe ancestry asset path required")
    p = PurePosixPath(name)
    if not isinstance(name, str) or not name or p.is_absolute() or p.as_posix() != name or "\\" in name or any(x in {".", ".."} for x in p.parts):
        raise ValueError("Safe ancestry asset path required")
    target = root.joinpath(*p.parts)
    current = root
    for part in p.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Symlink ancestry assets are prohibited")
    if not target.resolve().is_relative_to(root) or not target.is_file():
        raise ValueError("Missing ancestry asset")
    return target


def canonical_pool(rows, *, child=False):
    """Canonical digest input used by the actual Stage4/5 training producer."""
    output, keys, seen_rows = [], set(), set()
    for source in rows:
        row = asdict(source) if hasattr(source, "__dataclass_fields__") else dict(source)
        if set(row) != POOL_FIELDS or re.fullmatch(r"[A-Z]{14}", str(row["key"])) is None or row["key"] in keys:
            raise ValueError("Training pool requires distinct actual official molecular identities")
        keys.add(row["key"])
        if not isinstance(row["smiles"], str) or not row["smiles"] or not isinstance(row["formula"], str) or not row["formula"]:
            raise ValueError("Training pool mechanical attributes are incomplete")
        if not isinstance(row["exact_mass"], (float, int)) or not math.isfinite(row["exact_mass"]) or row["exact_mass"] <= 0:
            raise ValueError("Training pool mass is invalid")
        for key in ("row_ids", "domain_row_ids", "natural_row_ids"):
            if not isinstance(row[key], list) or any(type(v) is not int or v < 0 for v in row[key]) or len(row[key]) != len(set(row[key])):
                raise ValueError("Training rowsets must contain unique nonnegative integer observations")
            row[key] = sorted(row[key])
        ids = set(row["row_ids"])
        if not ids or seen_rows.intersection(ids) or not set(row["domain_row_ids"]) <= ids or not set(row["natural_row_ids"]) <= ids:
            raise ValueError("Training pool row identities overlap or changed group membership")
        if child and (set(row["domain_row_ids"]) & set(row["natural_row_ids"]) or ids != set(row["domain_row_ids"]) | set(row["natural_row_ids"])):
            raise ValueError("Stage5 selected rows differ from the actual two source domains")
        seen_rows.update(ids); output.append(row)
    return sorted(output, key=lambda row: row["key"])


def pool_digest(rows):
    result = hashlib.sha256()
    for row in rows:
        result.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()); result.update(b"\n")
    return result.hexdigest()


def verify_subset(parent_rows, child_rows, *, parent_digest, child_digest):
    parent = canonical_pool(parent_rows)
    child = canonical_pool(child_rows, child=True)
    if not parent or not child or pool_digest(parent) != parent_digest or pool_digest(child) != child_digest:
        raise ValueError("Actual materialized parent/child molecule-pool digest changed")
    table = {row["key"]: row for row in parent}
    for row in child:
        ancestor = table.get(row["key"])
        if ancestor is None or any(row[k] != ancestor[k] for k in ("smiles", "formula", "exact_mass")):
            raise ValueError("Stage5 selected identity/attributes are not inherited from the actual parent pool")
        if not set(row["row_ids"]) <= set(ancestor["row_ids"]):
            raise ValueError("Stage5 selected observations are not a subset of actual parent rows")
    return {"parent_keys": frozenset(table), "child_keys": frozenset(r["key"] for r in child),
        "parent_molecules": len(parent), "child_molecules": len(child),
        "parent_spectra": sum(len(r["row_ids"]) for r in parent), "child_spectra": sum(len(r["row_ids"]) for r in child)}


def write_pool(path, rows):
    data = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with Path(path).open("xb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
            zipped.write(data)


def read_pool(path):
    with gzip.open(path, "rb") as stream:
        body = stream.read(MAX_POOL_BYTES + 1)
    if len(body) > MAX_POOL_BYTES:
        raise ValueError("Training-pool witness exceeds its bounded decoded size")
    value = json.loads(body)
    if not isinstance(value, list):
        raise ValueError("Training-pool witness must be a concrete row list")
    return value


def validate_child_parent(child_report, parent_report, child_payload_binding, *, fold, child_sha, parent_sha,
        child_report_sha, parent_report_sha, child_audit_sha, parent_audit_sha):
    """Bind both actual report bytes and checkpoint-embedded child ancestry."""
    child = child_report.get("training_provenance", {})
    parent = parent_report.get("training_provenance", {})
    if (child_report.get("checkpoint_sha256") != child_sha or parent_report.get("checkpoint_sha256") != parent_sha
            or child_report.get("formal_training_completed") is not True or parent_report.get("formal_training_completed") is not True
            or child.get("stage") != 5 or child.get("excluded_training_folds") != [fold]
            or parent.get("excluded_training_folds") != [fold]
            or child.get("training_audit_sha256") != child_audit_sha or parent.get("training_audit_sha256") != parent_audit_sha
            or child_payload_binding.get("checkpoint_sha256") != child_sha
            or child_payload_binding.get("report_sha256") != child_report_sha
            or child_payload_binding.get("training_provenance") != child
            or child_payload_binding.get("initialization") != child_report.get("initialization")
            or child_report.get("initialization", {}).get("parent_checkpoint_sha256") != parent_sha
            or child_report.get("pool_selection_audit_sha256") != digest(child_report.get("pool_selection_audit"))
            or child_payload_binding.get("pool_selection_audit_sha256") != child_report.get("pool_selection_audit_sha256")
            or any(child.get(key) != parent.get(key) for key in ("metadata_sha256", "raw_train_sha256",
                "observed_cache_manifest_sha256", "train_indices_sha256"))):
        raise ValueError("Actual Stage5 child/parent/report/audit initialization binding changed")
    return {"checkpoint_sha256": parent_sha, "source_report_sha256": parent_report_sha,
        "training_provenance": deepcopy(parent), "molecule_pool_sha256": parent_report["molecule_pool_sha256"],
        "training_pool_verification": deepcopy(parent_report["training_pool_verification"])}


def load_inherited_membership(root, layout, provenance, library_manifest, *, reference_rows, verifier, child_bindings):
    """Call the unchanged Stage4 verifier with *historical parent* provenance."""
    import numpy as np
    from src.inference.stage4_bundle import _load_membership_context
    root = Path(root).resolve()
    description = layout["training_membership_ancestry"]
    directory = (root / description["root"]).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Ancestry directory leaves the bundle")
    document, manifest_sha = verifier.manifest(asset(directory, "manifest.json"), description["manifest_sha256"])
    if document.get("format") != FORMAT or document.get("producer_source_sha256") != sha(__file__):
        raise ValueError("Ancestry producer source/version is unbound")
    files = document["files"]
    def checked(name):
        path = asset(directory, name)
        row = files[name]
        verifier.verify(path, row["sha256"], expected_bytes=row["size_bytes"])
        return path
    old_desc = layout["public_train_membership"]
    if (document["old_membership_manifest_sha256"] != old_desc["manifest_sha256"]
            or document["old_membership_keys_sha256"] != old_desc["keys_sha256"]):
        raise ValueError("Historical membership bytes were changed or relabelled")
    old_root = root / old_desc["root"]
    old, _ = verifier.manifest(asset(old_root, "manifest.json"), old_desc["manifest_sha256"])
    verifier.verify(asset(old_root, "keys.npy"), old_desc["keys_sha256"], expected_bytes=old["keys_size_bytes"])
    old_keys = set(np.load(asset(old_root, "keys.npy"), mmap_mode="r", allow_pickle=False).astype("U14"))
    reference_path = checked(document["reference_official_keys"])
    reference_keys = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if reference_keys.dtype != np.dtype("S14") or reference_keys.shape != (reference_rows,):
        raise ValueError("Actual historical reference identity order/count changed")
    current_reference = asset(root, layout["reference_official_keys"])
    verifier.verify(current_reference, files[document["reference_official_keys"]]["sha256"], expected_bytes=reference_path.stat().st_size)
    if (document["metadata_sha256"] != old["metadata_sha256"]
            or document["identity_cache_manifest_sha256"] != old["identity_cache_manifest_sha256"]
            or document["identity_records_sha256"] != old["identity_records_sha256"]
            or document["baseline_reference_manifest_sha256"] != old["reference_index_manifest_sha256"]
            or document["baseline_reference_metadata_sha256"] != old["reference_metadata_sha256"]):
        raise ValueError("Actual ancestry metadata/identity cache changed")
    rows = document.get("folds", [])
    if sorted(row["fold"] for row in rows) != list(range(5)):
        raise ValueError("Five actual historical-parent/Stage5-child pairs required")
    historical = deepcopy(provenance)
    current = {row["fold"]: row for row in provenance["folds"]}
    parents, summaries = {}, []
    union = set(reference_keys.astype("U14"))
    for row in rows:
        fold = row["fold"]
        parent_report_path, child_report_path = checked(row["parent_report"]), checked(row["child_report"])
        parent_report, child_report = json.loads(parent_report_path.read_text()), json.loads(child_report_path.read_text())
        parent_audit, child_audit = checked(row["parent_audit"]), checked(row["child_audit"])
        historical_proof = validate_child_parent(child_report, parent_report, child_bindings[fold], fold=fold,
            child_sha=row["child_checkpoint_sha256"], parent_sha=row["parent_checkpoint_sha256"],
            child_report_sha=files[row["child_report"]]["sha256"], parent_report_sha=files[row["parent_report"]]["sha256"],
            child_audit_sha=files[row["child_audit"]]["sha256"], parent_audit_sha=files[row["parent_audit"]]["sha256"])
        if current[fold]["retriever"]["checkpoint_sha256"] != row["child_checkpoint_sha256"]:
            raise ValueError("Ancestry proof refers to another current Stage5 NN")
        declared_report = current[fold]["retriever"].get("source_report_sha256", child_bindings[fold]["report_sha256"])
        if declared_report != files[row["child_report"]]["sha256"]:
            raise ValueError("Current Stage5 NN report declaration differs from the actual child report")
        if (child_report["pool_selection_audit"]["np_membership"]["candidate_manifest_sha256"] != document["np_selector_catalog_manifest_sha256"]
                or row.get("parent_checkpoint_actual_sha_verified_by_producer") is not True):
            raise ValueError("Actual historical parent checkpoint or Stage5 source selector producer proof changed")
        witness = verify_subset(read_pool(checked(row["parent_pool"])), read_pool(checked(row["child_pool"])),
            parent_digest=parent_report["molecule_pool_sha256"], child_digest=child_report["molecule_pool_sha256"])
        if (witness["parent_molecules"] != parent_report["training_molecules"]
                or witness["child_molecules"] != child_report["training_molecules"]
                or witness["child_molecules"] != child_report["pool_selection_audit"]["eligible_molecules"]
                or witness["parent_spectra"] != parent_report["training_pool_verification"]["audited_spectra"]
                or witness["child_spectra"] != child_report["pool_selection_audit"]["eligible_spectra"]):
            raise ValueError("Actual parent/child pool counts changed")
        if not witness["parent_keys"] <= old_keys:
            raise ValueError("Historical membership omits actual parent-supervised identities")
        union.update(witness["parent_keys"])
        parents[fold] = historical_proof
        summaries.append({"fold": fold, "child_checkpoint_sha256": row["child_checkpoint_sha256"],
            "parent_checkpoint_sha256": row["parent_checkpoint_sha256"], "parent_pool_sha256": parent_report["molecule_pool_sha256"],
            "child_pool_sha256": child_report["molecule_pool_sha256"],
            **{k: witness[k] for k in ("parent_molecules", "child_molecules", "parent_spectra", "child_spectra")}})
    if union != old_keys:
        raise ValueError("Historical key union differs from actual parent pools plus references")
    for row in historical["folds"]:
        row["retriever"] = parents[row["fold"]]
    context = _load_membership_context(root, layout, historical, library_manifest, reference_rows=reference_rows, verifier=verifier)
    context.provenance.update(stage5_inherited_membership={"format": FORMAT, "ancestry_manifest_sha256": manifest_sha,
        "old_membership_manifest_sha256": old_desc["manifest_sha256"], "old_keys_sha256": old_desc["keys_sha256"],
        "old_nn_source_rows_relabelled": False, "old_membership_files_modified": False,
        "current_stage5_weights_still_loaded_separately": True, "historical_parent_pool_union_contains_current_selected_pools": True,
        "parent_checkpoint_bytes_rehashed_by_producer_not_duplicated_at_runtime": True, "folds": summaries})
    return context


def rebuild_parent_molecules(frame, train_indices, report, *, fold):
    """Actual public-metadata/rowset join, reproducing the old trainer digest."""
    import polars as pl
    from src.pipeline.stage3 import TrainingMolecule
    from src.pipeline.stage4_evaluation import _audited_training_keys
    keys, _ = _audited_training_keys(frame, train_indices, report, expected_fold=fold)
    selected = frame.join(pl.read_parquet(train_indices, columns=["row_id"]), on="row_id", how="semi", maintain_order="left")
    lib = pl.col("ingest_lib").cast(pl.String).fill_null("").str.to_lowercase()
    domain = lib.str.starts_with("enveda") & pl.col("instrument_type").cast(pl.String).fill_null("").str.contains(r"(?i)tims[\s_-]*tof")
    grouped = selected.group_by("official_key", maintain_order=True).agg(pl.col("normalized_smiles").first().alias("smiles"),
        pl.col("row_id").sort().alias("row_ids"), pl.col("row_id").filter(domain).sort().alias("domain_row_ids"),
        pl.col("row_id").filter(lib.is_in(["riken", "gnps"])).sort().alias("natural_row_ids"),
        pl.col("formula").first(), pl.col("exact_mass").first()).sort("official_key")
    molecules = [TrainingMolecule(r["official_key"], r["smiles"], r["row_ids"], r["domain_row_ids"], r["natural_row_ids"], r["exact_mass"], r["formula"])
        for r in grouped.iter_rows(named=True)]
    if pool_digest(canonical_pool(molecules)) != report["molecule_pool_sha256"]:
        raise ValueError("Metadata-derived parent row/key digest changed on reconstruction")
    return molecules, keys


def build_ancestry(spec, output, *, base_directory):
    """Root-only producer: actual metadata/rowset/pool rebuild, never model fit."""
    import numpy as np
    import polars as pl
    import torch
    from src.pipeline.stage3 import TrainingMolecule
    from src.pipeline.stage3_evaluation import VerifiedEvaluationIdentityCache, validate_checkpoint_provenance
    from src.pipeline.stage4_evaluation import _clean_official_metadata, _audited_training_keys, load_public_training_membership
    from src.pipeline.stage5_training import build_stage5_pool, load_np_membership, validate_stage5_checkpoint, validate_stage5_parent
    from src.inference.stage4_bundle import _validate_membership_sources
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    def path(value):
        p = Path(value)
        return p if p.is_absolute() else Path(base_directory) / p
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preserve previously produced ancestry evidence")
    output.mkdir(parents=True, exist_ok=True)
    if sorted(row["fold"] for row in spec["folds"]) != list(range(5)):
        raise ValueError("Actual producer requires all five original fold pairs")
    metadata, identity = path(spec["metadata"]), path(spec["identity_cache"])
    verifier = OnceSHA256Verifier()
    cache = VerifiedEvaluationIdentityCache(identity, metadata)
    identity_proof = cache.report()
    if identity_proof["identity_cache_manifest_sha256"] != spec["identity_cache_manifest_sha256"]:
        raise ValueError("Actual producer identity cache pin changed")
    frame = _clean_official_metadata(metadata, cache, identity_cache_dir=identity)
    metadata_sha, raw_sha = sha(metadata), sha(path(spec["raw_train"]))
    old_root = path(spec["old_membership_root"])
    old_manifest_sha, old = sha(old_root / "manifest.json"), json.loads((old_root / "manifest.json").read_text())
    if (old["identity_cache_manifest_sha256"] != identity_proof["identity_cache_manifest_sha256"]
            or old["identity_records_sha256"] != identity_proof["identities_sha256"]):
        raise ValueError("Historical membership uses a different actual identity-cache snapshot")
    load_public_training_membership(old_root, reference_rows=old["reference_rows"], expected_manifest_sha256=old_manifest_sha, verifier=verifier)
    index_root = path(spec["stage2_index"])
    index, index_sha = verifier.manifest(index_root / "manifest.json")
    records = index["files"] if isinstance(index["files"], dict) else {r["name"]: r for r in index["files"]}
    ref_path = index_root / "metadata.parquet"
    verifier.verify(ref_path, records["metadata.parquet"]["sha256"], expected_bytes=records["metadata.parquet"].get("size_bytes", records["metadata.parquet"].get("bytes")))
    if old["metadata_sha256"] != metadata_sha or old["reference_index_manifest_sha256"] != index_sha or old["reference_metadata_sha256"] != sha(ref_path):
        raise ValueError("Historical union metadata/reference sources differ from actual producer inputs")
    references = pl.read_parquet(ref_path, columns=["row_id", "normalized_smiles"]).with_row_index("_reference_order")
    joined = references.join(frame.select("row_id", "normalized_smiles", "official_key"), on="row_id", how="left",
        maintain_order="left", suffix="_source", validate="1:1").sort("_reference_order")
    if joined["official_key"].null_count() or joined.filter(pl.col("normalized_smiles") != pl.col("normalized_smiles_source")).height:
        raise ValueError("Actual historical reference rows do not match verified public identity metadata")
    np.save(output / "reference_official_keys.npy", np.asarray(joined["official_key"].to_list(), dtype="S14"), allow_pickle=False)
    stored = []; parents = {}; all_keys = set()
    for entry in sorted(spec["folds"], key=lambda row: row["fold"]):
        fold = entry["fold"]
        reports = {kind: json.loads(path(entry[kind + "_report"]).read_text()) for kind in ("parent", "child")}
        payloads = {}
        for kind in ("parent", "child"):
            p = path(entry[kind + "_checkpoint"])
            payloads[kind] = torch.load(p, map_location="cpu", weights_only=True)
            actual = validate_checkpoint_provenance(p, path(entry[kind + "_audit"]), cv_root=path(spec["cv_root"]),
                excluded_folds=[fold], metadata_path=metadata, raw_train_path=path(spec["raw_train"]),
                train_indices_path=path(entry["train_indices"]), observed_cache_manifest_path=path(spec["observed_cache_manifest"]),
                known_metadata_sha256=metadata_sha, known_raw_sha256=raw_sha)
            if actual["checkpoint_sha256"] != reports[kind]["checkpoint_sha256"]:
                raise ValueError("Actual model bytes and training report differ")
        validate_stage5_checkpoint(payloads["child"], reports["child"], checkpoint_sha256=sha(path(entry["child_checkpoint"])), fold=fold)
        validate_stage5_parent(payloads["parent"], reports["parent"], json.loads(path(entry["parent_audit"]).read_text()),
            parent_sha256=sha(path(entry["parent_checkpoint"])), fold=fold,
            provenance=payloads["child"]["training_provenance"], source_root=path(spec["parent_source_root"]))
        ids = path(entry["train_indices"])
        molecules, keys = rebuild_parent_molecules(frame, ids, reports["parent"], fold=fold)
        parents[fold] = molecules; all_keys.update(keys)
        child_binding = {"checkpoint_sha256": sha(path(entry["child_checkpoint"])), "report_sha256": sha(path(entry["child_report"])),
            "training_provenance": payloads["child"]["training_provenance"], "initialization": payloads["child"]["initialization"],
            "pool_selection_audit_sha256": payloads["child"]["pool_selection_audit_sha256"]}
        stored.append((entry, reports, child_binding))
        del payloads
    np_keys, np_proof = load_np_membership(path(spec["np_selector_catalog_root"]), all_keys)
    fold_rows, historical, rebuilt_union = [], [], set(joined["official_key"].to_list())
    metadata_rows = frame.select("row_id", "ingest_lib", "instrument_type", "is_clean").to_dicts()
    for entry, reports, child_binding in stored:
        fold = entry["fold"]; molecules = parents[fold]
        found = np_keys.intersection(m.key for m in molecules)
        audit = reports["child"]["pool_selection_audit"]
        expected_np = audit["np_membership"]
        if (expected_np["candidate_manifest_sha256"] != np_proof["candidate_manifest_sha256"]
                or expected_np["selected_keys_sha256"] != digest(sorted(found)) or expected_np["selected_keys"] != len(found)):
            raise ValueError("Actual original Stage5 NP-selector source/key observations changed")
        child, selection = build_stage5_pool(molecules, metadata_rows, np_membership_keys=found)
        for name, value in selection.items():
            if audit.get(name) != value:
                raise ValueError("Actual Stage5 source selection differs from the trained selection audit")
        parent_pool, child_pool = canonical_pool(molecules), canonical_pool(child, child=True)
        summary = verify_subset(parent_pool, child_pool, parent_digest=reports["parent"]["molecule_pool_sha256"], child_digest=reports["child"]["molecule_pool_sha256"])
        rebuilt_union.update(summary["parent_keys"])
        folder = output / f"fold_{fold}"; folder.mkdir()
        row = {"fold": fold, "parent_checkpoint_sha256": reports["parent"]["checkpoint_sha256"],
            "child_checkpoint_sha256": reports["child"]["checkpoint_sha256"],
            "parent_checkpoint_actual_sha_verified_by_producer": True,
            "parent_pool": f"fold_{fold}/parent_pool.json.gz", "child_pool": f"fold_{fold}/child_pool.json.gz"}
        write_pool(output / row["parent_pool"], parent_pool); write_pool(output / row["child_pool"], child_pool)
        for kind in ("parent", "child"):
            for category in ("report", "audit"):
                name = f"fold_{fold}/{kind}_{category}.json"
                shutil.copyfile(path(entry[kind + "_" + category]), output / name)
                row[kind + "_" + category] = name
        historical_proof = validate_child_parent(reports["child"], reports["parent"], child_binding, fold=fold,
            child_sha=row["child_checkpoint_sha256"], parent_sha=row["parent_checkpoint_sha256"],
            child_report_sha=sha(path(entry["child_report"])), parent_report_sha=sha(path(entry["parent_report"])),
            child_audit_sha=sha(path(entry["child_audit"])), parent_audit_sha=sha(path(entry["parent_audit"])))
        historical.append({"fold": fold, "retriever": historical_proof})
        fold_rows.append(row)
    old_keys = set(np.load(old_root / "keys.npy", mmap_mode="r", allow_pickle=False).astype("U14"))
    if rebuilt_union != old_keys:
        raise ValueError("Original old union does not equal actual parent pools plus actual baseline references")
    _validate_membership_sources(old, {"folds": historical}, stage2_manifest_sha256=index_sha,
        reference_metadata_sha256=sha(ref_path))
    files = {p.relative_to(output).as_posix(): {"sha256": sha(p), "size_bytes": p.stat().st_size}
        for p in sorted(output.rglob("*")) if p.is_file()}
    result = {"format": FORMAT, "producer_source_sha256": sha(__file__),
        "old_membership_manifest_sha256": old_manifest_sha, "old_membership_keys_sha256": old["keys_sha256"],
        "metadata_sha256": metadata_sha, "identity_cache_manifest_sha256": identity_proof["identity_cache_manifest_sha256"],
        "identity_records_sha256": identity_proof["identities_sha256"], "reference_official_keys": "reference_official_keys.npy",
        "baseline_reference_manifest_sha256": index_sha, "baseline_reference_metadata_sha256": sha(ref_path),
        "metadata_join_passes": 1, "training_rowsets_recomputed": 5, "query_labels_or_ground_truth_read": False,
        "old_membership_files_modified": False, "old_nn_source_rows_relabelled": False,
        "np_selector_catalog_manifest_sha256": np_proof["candidate_manifest_sha256"], "folds": fold_rows, "files": files}
    (output / "manifest.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return {"status": "STAGE5_HISTORICAL_MEMBERSHIP_ANCESTRY_REBUILT", "manifest_sha256": sha(output / "manifest.json"),
        "files": len(files), "folds": 5, "old_membership_files_modified": False, "query_labels_read": False}
