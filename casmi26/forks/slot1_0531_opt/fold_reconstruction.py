"""Recover original molecular folds from verified Stage5 membership witnesses.

This fork-only helper never defines a new split.  Absence from one pool is an
inference, not a proof: every inferred fold must also match the independently
archived original validation-key digest.  Query labels stay in this module's
private return object; the public receipt contains counts and commitments only.
Imports do not read files, authenticate, run models, or write anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict, deque
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
from typing import Callable, Iterable, Mapping


FORMAT = "casmi26-stage6b-original-fold-reconstruction-v1"
MAX_POOL_BYTES = 512 * 1024 * 1024
POOL_FIELDS = {"key", "smiles", "row_ids", "domain_row_ids", "natural_row_ids", "formula", "exact_mass"}
KEY = re.compile(r"[A-Z]{14}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
QUERY_LIBRARIES = frozenset({"enveda-np-examples", "enveda-180"})
TIMSTOF = re.compile(r"tims[\s_-]*tof", re.I)


class ReconstructionBlocked(ValueError):
    """A missing or changed source proof prevents an evaluation claim."""


def require(condition, reason):
    if not condition:
        raise ReconstructionBlocked(reason)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_strings(values):
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def canonical_pool(rows, *, child=False):
    result, keys, seen_rows = [], set(), set()
    for source in rows:
        row = dict(source)
        require(set(row) == POOL_FIELDS and isinstance(row["key"], str)
                and KEY.fullmatch(row["key"]) and row["key"] not in keys,
                "pool_identity_or_schema_changed")
        keys.add(row["key"])
        require(isinstance(row["smiles"], str) and bool(row["smiles"])
                and isinstance(row["formula"], str) and bool(row["formula"]), "pool_attributes_missing")
        require(type(row["exact_mass"]) in (int, float) and math.isfinite(row["exact_mass"])
                and row["exact_mass"] > 0, "pool_mass_invalid")
        for field in ("row_ids", "domain_row_ids", "natural_row_ids"):
            values = row[field]
            require(isinstance(values, list) and all(type(v) is int and v >= 0 for v in values)
                    and len(values) == len(set(values)), "pool_observation_rows_invalid")
            row[field] = sorted(values)
        ids = set(row["row_ids"])
        require(ids and not ids.intersection(seen_rows)
                and set(row["domain_row_ids"]) <= ids and set(row["natural_row_ids"]) <= ids,
                "pool_observation_membership_changed")
        if child:
            require(not set(row["domain_row_ids"]).intersection(row["natural_row_ids"])
                    and ids == set(row["domain_row_ids"]) | set(row["natural_row_ids"]),
                    "child_pool_source_union_changed")
        seen_rows.update(ids)
        result.append(row)
    return sorted(result, key=lambda row: row["key"])


def pool_digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def read_pool(path):
    """The gzip magic is used for both .gz and opaque .gz.bin transport names."""
    with gzip.open(path, "rb") as stream:
        body = stream.read(MAX_POOL_BYTES + 1)
    require(len(body) <= MAX_POOL_BYTES, "decoded_pool_exceeds_bound")
    value = json.loads(body)
    require(isinstance(value, list), "pool_is_not_a_row_list")
    return value


def verify_pool_pair(parent_rows, child_rows, parent_report, child_report):
    parent = canonical_pool(parent_rows)
    child = canonical_pool(child_rows, child=True)
    require(parent and child, "empty_training_pool_witness")
    require(pool_digest(parent) == parent_report.get("molecule_pool_sha256"), "parent_pool_digest_mismatch")
    require(pool_digest(child) == child_report.get("molecule_pool_sha256"), "child_pool_digest_mismatch")
    table = {row["key"]: row for row in parent}
    for row in child:
        original = table.get(row["key"])
        require(original is not None and all(row[k] == original[k] for k in ("smiles", "formula", "exact_mass"))
                and set(row["row_ids"]) <= set(original["row_ids"]), "child_pool_is_not_parent_subset")
    return parent, child


def verify_training_provenance(*, fold, parent_report, child_report, parent_audit,
                               child_audit, formula_report, formula_audit,
                               asset_sha256, retriever_payload, formula_payload):
    """Match actual checkpoint-embedded provenance, reports, audits and ancestry."""
    require(type(fold) is int and fold in range(5), "invalid_original_fold")
    reports = {"parent": parent_report, "child": child_report, "formula": formula_report}
    audits = {"parent": parent_audit, "child": child_audit, "formula": formula_audit}
    required = ("raw_train_sha256", "metadata_sha256", "train_indices_sha256", "observed_cache_manifest_sha256")
    parent = parent_report.get("training_provenance", {})
    for role, report in reports.items():
        provenance, audit = report.get("training_provenance", {}), audits[role]
        require(report.get("formal_training_completed") is True, "formal_training_completion_missing")
        require(provenance.get("excluded_training_folds") == [fold]
                and provenance.get("purpose") != "production_all_clean"
                and provenance.get("training_scope") != "all_clean_release", "weight_not_heldout_for_original_fold")
        require(all(isinstance(provenance.get(k), str) and HEX.fullmatch(provenance[k]) for k in required),
                "training_source_commitments_missing")
        require(all(provenance[k] == parent[k] for k in required), "fold_training_sources_differ")
        require(provenance.get("training_audit_sha256") == asset_sha256[role + "_audit"],
                "checkpoint_report_audit_binding_changed")
        require(audit.get("excluded_training_folds") == [fold]
                and audit.get("train_indices_sha256") == parent["train_indices_sha256"]
                and audit.get("metadata_sha256") == parent["metadata_sha256"], "training_audit_source_binding_changed")
        require(all(audit.get(k) == 0 for k in ("official_identity_overlap", "legacy_identity_overlap", "exact_spectrum_overlap")),
                "historical_training_overlap_audit_failed")
    require(child_report.get("initialization", {}).get("parent_checkpoint_sha256") == parent_report.get("checkpoint_sha256"),
            "warm_start_ancestor_changed")
    for role, payload in (("child", retriever_payload), ("formula", formula_payload)):
        require(payload.get("training_provenance") == reports[role]["training_provenance"],
                "embedded_checkpoint_provenance_differs_from_report")
        require(reports[role].get("checkpoint_sha256") == asset_sha256[role + "_checkpoint"],
                "actual_checkpoint_sha_differs_from_report")
    require(retriever_payload.get("initialization") == child_report.get("initialization"),
            "embedded_warm_start_binding_changed")
    return {key: parent[key] for key in required}


@dataclass
class MembershipWitness:
    presence: dict[str, int]
    domain_rows: dict[int, str]
    row_keys: dict[int, str]
    source_bindings: dict
    receipt: dict


def combine_verified_pools(folds):
    """Combine previously verified full parent pools; no raw truth is selected here."""
    items = ((fold, folds[fold]) for fold in sorted(folds)) if isinstance(folds, Mapping) else iter(folds)
    presence, domain_rows, row_keys = {}, {}, {}
    source_bindings = None
    parent_counts, child_counts, seen_folds = {}, {}, set()
    for fold, item in items:
        require(type(fold) is int and fold in range(5) and fold not in seen_folds, "original_training_fold_repeated_or_invalid")
        seen_folds.add(fold)
        bindings = item["source_bindings"]
        if source_bindings is None:
            source_bindings = {k: bindings[k] for k in ("raw_train_sha256", "metadata_sha256", "observed_cache_manifest_sha256")}
        require(all(bindings[k] == v for k, v in source_bindings.items()), "fivefold_input_sources_differ")
        parent, child = verify_pool_pair(item["parent_rows"], item["child_rows"], item["parent_report"], item["child_report"])
        parent_counts[fold] = len(parent); child_counts[fold] = len(child)
        for row in parent:
            key = row["key"]
            presence[key] = presence.get(key, 0) | (1 << fold)
            for row_id in row["row_ids"]:
                require(row_id not in row_keys or row_keys[row_id] == key, "raw_row_has_conflicting_pool_identity")
                row_keys[row_id] = key
            for row_id in row["domain_row_ids"]:
                require(row_id not in domain_rows or domain_rows[row_id] == key, "raw_row_has_conflicting_pool_identity")
                domain_rows[row_id] = key
        del parent, child, item
    require(seen_folds == set(range(5)), "all_five_original_pool_witnesses_required")
    return MembershipWitness(presence, domain_rows, row_keys, source_bindings or {}, {
        "parent_pool_molecules_by_fold": [parent_counts[f] for f in range(5)],
        "child_pool_molecules_by_fold": [child_counts[f] for f in range(5)],
        "full_parent_and_child_pool_digests_verified": True,
        "domain_observations_witnessed": len(domain_rows), "five_original_training_pools_present": True})


def validate_contract(contract):
    require(contract.get("dataset_kind") == "official_download" and contract.get("synthetic") is False
            and contract.get("all_required_checks_verified") is True, "official_original_cv_contract_required")
    folds = contract.get("folds", [])
    require(isinstance(folds, list) and sorted(row.get("fold") for row in folds) == list(range(5)),
            "original_cv_contract_needs_five_folds")
    require(contract.get("validation_pool_molecules") == sum(r["validation_molecules"] for r in folds),
            "original_cv_contract_counts_changed")
    for row in folds:
        require(isinstance(row.get("validation_keys_sha256"), str)
                and HEX.fullmatch(row["validation_keys_sha256"]), "original_validation_key_commitment_missing")
    return {r["fold"]: r for r in folds}


def reconstruct_original_folds(witness, raw_metadata: Iterable[dict], contract,
                               *, identity: Callable[[str], str], actual_raw_sha256: str):
    """Require original digest equality in addition to complete membership absence.

    ``raw_metadata`` supplies actual implicit row_id and the original train
    metadata projection.  No key/formula supplied by the raw row is trusted;
    identity is independently checked against the verified membership witness.
    The returned query records include identities and must remain private.
    """
    folds = validate_contract(contract)
    require(actual_raw_sha256 == witness.source_bindings.get("raw_train_sha256"), "actual_raw_train_sha_mismatch")
    grouped, seen_rows = {}, set()
    for source in raw_metadata:
        row = dict(source); row_id = row.get("row_id")
        require(type(row_id) is int and row_id >= 0 and row_id not in seen_rows, "raw_metadata_row_ids_invalid")
        seen_rows.add(row_id)
        key = witness.domain_rows.get(row_id)
        if key is None or row.get("ingest_lib") not in QUERY_LIBRARIES or not TIMSTOF.search(str(row.get("instrument_type", ""))):
            continue
        mask = witness.presence[key]
        missing = [fold for fold in range(5) if not mask & (1 << fold)]
        if not missing:
            continue
        require(len(missing) == 1, "eligible_identity_missing_from_multiple_original_training_pools")
        require(identity(row.get("normalized_smiles")) == key, "raw_row_official_identity_differs_from_pool")
        group = grouped.setdefault(key, {"fold": missing[0], "truth_key": key, "row_ids": [], "natural_product": False})
        group["row_ids"].append(row_id)
        group["natural_product"] |= row["ingest_lib"] == "enveda-np-examples"
    require(len(grouped) == contract["validation_pool_molecules"], "inferred_original_validation_population_count_mismatch")
    require(digest_strings(grouped) == contract.get("validation_pool_sha256"), "original_validation_population_digest_mismatch")
    summaries = []
    for fold in range(5):
        selected = [r for r in grouped.values() if r["fold"] == fold]
        expected = folds[fold]
        require(len(selected) == expected["validation_molecules"], "original_fold_population_count_mismatch")
        require(sum(r["natural_product"] for r in selected) == expected["natural_product_molecules"],
                "original_fold_np_acquisition_count_mismatch")
        key_sha = digest_strings(r["truth_key"] for r in selected)
        require(key_sha == expected["validation_keys_sha256"], "original_fold_validation_key_digest_mismatch")
        summaries.append({"fold": fold, "molecules": len(selected), "natural_product_molecules": sum(r["natural_product"] for r in selected),
                          "validation_keys_sha256": key_sha, "known_eligible_domain_rows": sum(len(r["row_ids"]) for r in selected)})
    receipt = {"format": FORMAT, "status": "ORIGINAL_MOLECULAR_FOLDS_RECONSTRUCTED",
        "original_molecular_folds_verified": True, "new_random_split_created": False,
        "original_query_spectrum_rowsets_reproduced": False,
        "all_five_production_models_used_for_heldout_query": False,
        "baseline_blackbox_training_exclusion_verified": False,
        "strict_nested_unbiased_fusion_claimed": False,
        "query_or_structure_identifiers_published": False,
        "molecules": len(grouped), "natural_product_molecules": sum(r["natural_product"] for r in grouped.values()),
        "folds": summaries, "pool_witnesses": witness.receipt,
        "actual_raw_train_sha256": actual_raw_sha256}
    return sorted(grouped.values(), key=lambda r: (r["fold"], r["truth_key"])), receipt


def checked_asset(root, relative, files):
    require(isinstance(relative, str) and relative in files, "asset_missing_from_trusted_manifest")
    p = PurePosixPath(relative)
    require(not p.is_absolute() and p.as_posix() == relative and "\\" not in relative
            and all(v not in (".", "..") for v in p.parts), "unsafe_asset_relative_path")
    current = Path(root)
    for part in p.parts:
        current /= part
        require(not current.is_symlink(), "symlink_asset_refused")
    require(current.is_file() and current.resolve().is_relative_to(Path(root).resolve()), "asset_missing_or_escaped")
    record = files[relative]
    require(current.stat().st_size == record["size_bytes"] and sha_file(current) == record["sha256"],
            "asset_bytes_differ_from_trusted_manifest")
    return current


def load_bundle_membership(bundle_root, *, manifest_sha256, checkpoint_reader=None):
    """Read exact deployed pool witnesses; touch no candidate/index embeddings."""
    root = Path(bundle_root)
    manifest_path = root / "stage5_bundle_manifest.json"
    require(HEX.fullmatch(manifest_sha256) and sha_file(manifest_path) == manifest_sha256,
            "formal_bundle_manifest_sha_mismatch")
    manifest = json.loads(manifest_path.read_text())
    files = {r["path"]: r for r in manifest["files"]}
    require(len(files) == len(manifest["files"]), "duplicate_formal_asset_path")
    ancestry = json.loads(checked_asset(root, "membership_ancestry/manifest.json", files).read_text())
    if checkpoint_reader is None:
        def checkpoint_reader(path):
            import torch
            return torch.load(path, map_location="cpu", weights_only=True)
    def verified_folds():
        seen = set()
        for row in ancestry["folds"]:
            yield load_fold(row, seen)

    def load_fold(row, seen):
        fold = row["fold"]
        require(type(fold) is int and fold in range(5) and fold not in seen, "ancestry_fold_membership_changed")
        seen.add(fold)
        values, hashes = {}, {}
        for role in ("parent", "child"):
            for kind in ("pool", "report", "audit"):
                relative = "membership_ancestry/" + row[role + "_" + kind]
                path = checked_asset(root, relative, files)
                require(ancestry["files"][row[role + "_" + kind]] == {k: files[relative][k] for k in ("sha256", "size_bytes")},
                        "ancestry_and_formal_asset_bindings_differ")
                values[role + "_" + ("rows" if kind == "pool" else kind)] = read_pool(path) if kind == "pool" else json.loads(path.read_text())
                hashes[role + "_" + kind] = files[relative]["sha256"]
        for kind in ("report", "audit"):
            relative = f"models/fold_{fold}/formula_{kind}.json"
            path = checked_asset(root, relative, files)
            values["formula_" + kind] = json.loads(path.read_text()); hashes["formula_" + kind] = files[relative]["sha256"]
        payloads = {}
        for role, name in (("child", "retriever"), ("formula", "formula")):
            relative = f"models/fold_{fold}/{name}.pt"
            path = checked_asset(root, relative, files)
            hashes[role + "_checkpoint"] = files[relative]["sha256"]
            payloads[role] = checkpoint_reader(path)
        values["source_bindings"] = verify_training_provenance(fold=fold,
            parent_report=values["parent_report"], child_report=values["child_report"],
            parent_audit=values["parent_audit"], child_audit=values["child_audit"],
            formula_report=values["formula_report"], formula_audit=values["formula_audit"],
            asset_sha256=hashes, retriever_payload=payloads["child"], formula_payload=payloads["formula"])
        require(values["parent_report"].get("checkpoint_sha256") == row["parent_checkpoint_sha256"]
                and values["child_report"].get("checkpoint_sha256") == row["child_checkpoint_sha256"]
                and row.get("parent_checkpoint_actual_sha_verified_by_producer") is True,
                "sealed_historical_parent_or_current_child_binding_changed")
        require(len(values["parent_rows"]) == values["parent_audit"].get("train_molecules")
                and sum(len(r["row_ids"]) for r in values["parent_rows"]) == values["parent_audit"].get("train_spectra"),
                "full_parent_training_pool_coverage_differs_from_audit")
        require(len(values["child_rows"]) == values["child_report"].get("training_molecules"),
                "child_training_pool_coverage_differs_from_report")
        del payloads
        return fold, values
    witness = combine_verified_pools(verified_folds())
    witness.receipt.update({"formal_bundle_manifest_sha256": manifest_sha256,
        "actual_current_checkpoint_files_rehashed": 10, "actual_checkpoint_embedded_provenance_read": True,
        "historical_parent_checkpoint_rehashed_this_run": False,
        "historical_parent_checkpoint_binding": "trusted formal manifest and producer-bound parent reports/pool witnesses"})
    return witness


def iter_official_train_metadata(path, wanted_rows: Mapping[int, str]):
    """Read only metadata columns; implicit raw row numbers remain unchanged."""
    import pyarrow.parquet as pq
    columns = ["ingest_lib", "instrument_type", "normalized_smiles", "adduct", "ionization_mode", "collision_energy_ev"]
    raw = pq.ParquetFile(path)
    require({"ingest_lib", "instrument_type", "normalized_smiles"} <= set(raw.schema_arrow.names),
            "official_train_metadata_schema_missing")
    columns = [k for k in columns if k in raw.schema_arrow.names]
    offset = 0
    for batch in raw.iter_batches(columns=columns, batch_size=8192):
        for index, row in enumerate(batch.to_pylist()):
            row_id = offset + index
            if row_id in wanted_rows:
                yield {"row_id": row_id, **row}
        offset += len(batch)


def select_original_query_rows(rows, *, seed=42, maximum=16):
    """Literal selection order of archived cv.py::_choose_query_rows.

    Fingerprints must be computed from the original unrounded peak arrays.
    Reproducing the archived row-set digest is the final compatibility gate.
    """
    require(type(maximum) is int and 1 <= maximum <= 16, "original_query_spectrum_cap_invalid")
    strata = defaultdict(list)
    ordered = sorted(rows, key=lambda row: (row["ingest_lib"] != "enveda-np-examples",
        hashlib.sha256(f"{seed}:{row['row_id']}".encode()).digest(), row["row_id"]))
    for row in ordered:
        require(isinstance(row.get("spectrum_fingerprint"), str) and HEX.fullmatch(row["spectrum_fingerprint"]),
                "exact_spectrum_fingerprint_required")
        acquisition = (str(row.get("ionization_mode", "")), str(row.get("adduct", "")),
                       json.dumps(row.get("collision_energy_ev"), sort_keys=True, default=str))
        strata[acquisition].append(row)
    queues, result, seen = [deque(values) for values in strata.values()], [], set()
    while queues and len(result) < maximum:
        remaining = []
        for queue in queues:
            while queue:
                row = queue.popleft(); fingerprint = row["spectrum_fingerprint"]
                if fingerprint in seen:
                    continue
                result.append(row["row_id"]); seen.add(fingerprint)
                break
            if queue:
                remaining.append(queue)
            if len(result) == maximum:
                break
        queues = remaining
    return result


def digest_row_ids(values):
    h = hashlib.sha256()
    for value in sorted(values):
        require(type(value) is int and value >= 0, "query_row_id_invalid")
        h.update(struct.pack("<q", value))
    return h.hexdigest()


def recover_original_query_rowsets(cases, observations, contract, *, fingerprint):
    """Restrict subsequent resampling to the already audited original query rows."""
    folds = validate_contract(contract)
    result, rows_by_fold = [], {f: [] for f in range(5)}
    config = contract.get("config", {})
    for source in cases:
        case = dict(source); candidate_rows = []
        for row_id in case["row_ids"]:
            require(row_id in observations, "original_query_observation_missing")
            row = dict(observations[row_id])
            row["row_id"] = row_id
            row["spectrum_fingerprint"] = fingerprint(row.get("ms2_mzs"), row.get("ms2_normalized_intensities"))
            candidate_rows.append(row)
        selected = select_original_query_rows(candidate_rows, seed=config.get("seed", 42),
                                              maximum=config.get("max_query_spectra", 16))
        require(selected, "original_query_spectrum_set_empty")
        case["row_ids"] = selected; result.append(case); rows_by_fold[case["fold"]].extend(selected)
    for fold, values in rows_by_fold.items():
        require(len(values) == folds[fold].get("query_spectra"), "original_query_spectrum_count_mismatch")
        require(digest_row_ids(values) == folds[fold].get("query_row_ids_sha256"),
                "original_query_rowset_digest_mismatch")
    return result, {"original_query_spectrum_rowsets_reproduced": True,
        "original_query_spectra": sum(map(len, rows_by_fold.values())),
        "query_row_ids_sha256_by_fold": {str(f): digest_row_ids(values) for f, values in rows_by_fold.items()},
        "subsequent_resampling_restricted_to_original_audited_query_rows": True}
