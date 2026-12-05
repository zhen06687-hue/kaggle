"""Portable exact-input metric-v14 keys derived from a verified training cache.

The exported table contains only strings already present in the original
candidate asset and their official keys. Runtime verification needs that asset,
the portable proof and pinned code; it never reads training metadata or labels.
Formula and mass are deliberately absent: canonical isotope tautomers need not
preserve those attributes of the original serialized molecule.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq

from src.chemistry import official_identity
from src.data import stage3_identity_cache
from src.utils.artifacts import sha256_file

PORTABLE_CACHE_VERSION = 1
LOOKUP_DEDUP_POLICY = "unique-exact-input-smiles-sorted-utf8-v1"
CATALOGUE_DEDUP_POLICY = "first-original-row-per-official-key-then-sort-mass-key-smiles-v1"
_SCHEMA = pa.schema([pa.field("normalized_smiles", pa.string(), nullable=False),
                     pa.field("official_key", pa.string(), nullable=False)])
_KEY = re.compile(r"[A-Z]{14}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _bindings():
    return {"identity_method": stage3_identity_cache.CACHE_METHOD,
            "rdkit_version": official_identity.EXPECTED_RDKIT_VERSION,
            "official_metric_version": official_identity.OFFICIAL_METRIC_VERSION,
            "official_notebook_sha256": official_identity.OFFICIAL_NOTEBOOK_SHA256,
            "official_identity_source_sha256": sha256_file(Path(official_identity.__file__)),
            "source_cache_implementation_sha256": sha256_file(Path(stage3_identity_cache.__file__)),
            "portable_cache_implementation_sha256": sha256_file(Path(__file__))}


def _schema_description(schema):
    return [{"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in schema]


def _original_inputs(path):
    path = Path(path)
    table = pq.read_table(path)
    if (not {"normalized_smiles", "exact_neutral_mass"} <= set(table.column_names)
            or set(table.column_names) - {"normalized_smiles", "exact_neutral_mass", "tautomer_inchikey14"}):
        raise ValueError("Portable identities require the compact original candidate schema")
    smiles = table["normalized_smiles"].to_pylist()
    masses = table["exact_neutral_mass"].to_pylist()
    if (not smiles or any(not isinstance(value, str) or not value for value in smiles)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for value in masses)):
        raise ValueError("Invalid original candidate strings or masses")
    ordered = hashlib.sha256()
    for value in smiles:
        encoded = value.encode("utf-8")
        ordered.update(len(encoded).to_bytes(8, "big"))
        ordered.update(encoded)
    return smiles, {"original_rows": len(smiles), "original_schema": _schema_description(table.schema),
                    "original_input_order_sha256": ordered.hexdigest()}


def build_portable_identity_cache(original_candidates_path, source_identity_cache_dir,
                                  metadata_path, output_dir):
    """Export only verified exact source strings, ignoring historical key columns."""
    official_identity.assert_rdkit_version()
    original, source, output = Path(original_candidates_path), Path(source_identity_cache_dir), Path(output_dir)
    source_manifest_sha = sha256_file(source / "manifest.json")
    cache = stage3_identity_cache.load_identity_cache(source, metadata_path)
    if sha256_file(source / "manifest.json") != source_manifest_sha:
        raise ValueError("Source identity cache manifest changed while loading")
    original_size, original_sha = original.stat().st_size, sha256_file(original)
    smiles, original_details = _original_inputs(original)
    distinct = sorted(set(smiles), key=lambda value: value.encode("utf-8"))
    records = []
    for value in distinct:
        row = cache.get(value)
        key = row.get("official_key") if row is not None else None
        if row is None or row.get("status") != "ok" or not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError("Verified source identity cache does not cover all exact original inputs")
        records.append({"normalized_smiles": value, "official_key": key})
    if original.stat().st_size != original_size or sha256_file(original) != original_sha:
        raise ValueError("Original candidate asset changed while exporting identities")
    source_details = {"source_cache_manifest_sha256": source_manifest_sha,
                      "source_cache_identities_sha256": cache.manifest["identities_sha256"],
                      "metadata_sha256": cache.manifest["metadata_sha256"]}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        existing = load_portable_identity_cache(output, original)
        if any(existing._manifest.get(name) != value for name, value in source_details.items()):
            raise ValueError("Portable identity cache source provenance changed")
        return dict(existing._manifest)
    target, pending = output / "identities.parquet", output / "identities.pending.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=_SCHEMA), pending, compression="zstd")
    pending.replace(target)
    manifest = {"version": PORTABLE_CACHE_VERSION, **_bindings(), **source_details, **original_details,
                "original_candidates_sha256": original_sha, "original_candidates_size_bytes": original_size,
                "identities_sha256": sha256_file(target), "identities_size_bytes": target.stat().st_size,
                "identities_schema": _schema_description(_SCHEMA), "rows": len(records),
                "duplicate_exact_inputs": len(smiles) - len(records),
                "unique_official_keys": len({row["official_key"] for row in records}),
                "lookup_dedup_policy": LOOKUP_DEDUP_POLICY, "catalogue_dedup_policy": CATALOGUE_DEDUP_POLICY,
                "reused_attributes": ["official_key"], "learned_features": False, "fold_roles_used": False}
    proof_pending = output / "manifest.pending.json"
    proof_pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    proof_pending.replace(output / "manifest.json")
    # Exercise the same portable verification used in the fresh runtime.
    load_portable_identity_cache(output, original)
    return manifest


class PortableIdentityCache:
    """Immutable key snapshot loaded only from verified portable file proofs."""
    def __init__(self, directory, original_candidates_path):
        official_identity.assert_rdkit_version()
        directory, original = Path(directory), Path(original_candidates_path)
        proof = directory / "manifest.json"
        manifest_sha = sha256_file(proof)
        manifest = json.loads(proof.read_text())
        if (manifest.get("version") != PORTABLE_CACHE_VERSION
                or any(manifest.get(name) != value for name, value in _bindings().items())):
            raise ValueError("Portable identity cache method/source/RDKit binding changed")
        if (manifest.get("lookup_dedup_policy") != LOOKUP_DEDUP_POLICY
                or manifest.get("catalogue_dedup_policy") != CATALOGUE_DEDUP_POLICY
                or manifest.get("reused_attributes") != ["official_key"]
                or manifest.get("learned_features") is not False or manifest.get("fold_roles_used") is not False):
            raise ValueError("Unsupported portable identity cache semantics")
        hashes = ("source_cache_manifest_sha256", "source_cache_identities_sha256", "metadata_sha256",
                  "original_candidates_sha256", "identities_sha256", "original_input_order_sha256")
        if any(not isinstance(manifest.get(name), str) or not _SHA.fullmatch(manifest[name]) for name in hashes):
            raise ValueError("Missing portable identity provenance hashes")
        if (original.stat().st_size != manifest.get("original_candidates_size_bytes")
                or sha256_file(original) != manifest["original_candidates_sha256"]):
            raise ValueError("Portable identity cache original candidate asset changed")
        target = directory / "identities.parquet"
        if (target.stat().st_size != manifest.get("identities_size_bytes")
                or sha256_file(target) != manifest["identities_sha256"]):
            raise ValueError("Portable identity cache output hash mismatch")
        smiles, original_details = _original_inputs(original)
        if any(manifest.get(name) != value for name, value in original_details.items()):
            raise ValueError("Portable identity cache original schema/order/rows changed")
        table = pq.read_table(target)
        if (not table.schema.equals(_SCHEMA, check_metadata=True)
                or manifest.get("identities_schema") != _schema_description(_SCHEMA)
                or table.num_rows != manifest.get("rows")):
            raise ValueError("Invalid portable identity cache schema or rows")
        records = table.to_pylist()
        if any(not isinstance(row["normalized_smiles"], str) or not row["normalized_smiles"]
               or not isinstance(row["official_key"], str) or not _KEY.fullmatch(row["official_key"]) for row in records):
            raise ValueError("Invalid portable identity cache strings or keys")
        distinct = sorted(set(smiles), key=lambda value: value.encode("utf-8"))
        if ([row["normalized_smiles"] for row in records] != distinct
                or manifest.get("duplicate_exact_inputs") != len(smiles) - len(records)
                or manifest.get("unique_official_keys") != len({row["official_key"] for row in records})):
            raise ValueError("Portable identity cache exact-input coverage/dedup changed")
        # Recheck after decoding as well: immutable snapshots must not accept a
        # replacement between their initial hash check and parquet read.
        if (original.stat().st_size != manifest["original_candidates_size_bytes"]
                or sha256_file(original) != manifest["original_candidates_sha256"]
                or target.stat().st_size != manifest["identities_size_bytes"]
                or sha256_file(target) != manifest["identities_sha256"]):
            raise ValueError("Portable identity cache assets changed while loading")
        if sha256_file(proof) != manifest_sha:
            raise ValueError("Portable identity cache manifest changed while loading")
        self._keys = MappingProxyType({row["normalized_smiles"]: row["official_key"] for row in records})
        self._manifest = MappingProxyType(manifest)
        self._manifest_sha256 = manifest_sha
        self._hits = self._misses = 0

    def official_key(self, smiles):
        official_identity.assert_rdkit_version()
        if isinstance(smiles, str) and smiles in self._keys:
            self._hits += 1
            return self._keys[smiles]
        self._misses += 1
        return official_identity.canonicalize_smiles_to_ik14(smiles)

    def report(self):
        names = ("original_candidates_sha256", "identities_sha256", "source_cache_manifest_sha256",
                 "source_cache_identities_sha256", "metadata_sha256", "identity_method", "rdkit_version",
                 "official_metric_version", "official_notebook_sha256", "official_identity_source_sha256",
                 "source_cache_implementation_sha256", "portable_cache_implementation_sha256", "rows")
        return {**{name: self._manifest[name] for name in names},
                "identity_cache_manifest_sha256": self._manifest_sha256,
                "hits": self._hits, "misses": self._misses, "reused_attributes": ["official_key"],
                "exact_serialized_input_lookup": True, "original_formula_and_mass_preserved": True,
                "learned_features_cached": False, "fold_roles_used": False}


def load_portable_identity_cache(directory, original_candidates_path):
    return PortableIdentityCache(directory, original_candidates_path)
