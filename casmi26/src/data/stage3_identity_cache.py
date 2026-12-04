"""Parallel, immutable mechanical metric-v14 identities and structure attributes.

Only public training structure metadata is read. There are no learned features,
validation labels or selected fold roles in this cache. Its inputs, code,
RDKit version and output are hash-bound; every requested training row must exist.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from src.chemistry import official_identity
from src.chemistry.official_identity import EXPECTED_RDKIT_VERSION, assert_rdkit_version
from src.utils.artifacts import sha256_file

CACHE_METHOD = "official-v14-remove-stereo-Canonicalize-original-string-v1"
CACHE_VERSION = 1
_COLUMNS = ("normalized_smiles", "official_key", "canonical_smiles", "exact_mass", "formula", "formal_charge", "status")
_SCHEMA = pa.schema([(name, pa.float64() if name == "exact_mass" else pa.int32() if name == "formal_charge" else pa.string()) for name in _COLUMNS])


def _mechanical_identity(smiles):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    result = dict.fromkeys(_COLUMNS)
    result.update(normalized_smiles=smiles, status="invalid")
    try:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or not molecule.GetNumAtoms():
                return result
            Chem.RemoveStereochemistry(molecule)
            canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
            key = Chem.MolToInchiKey(canonical)
            if not key:
                return result
            charge = Chem.GetFormalCharge(canonical)
            result.update(official_key=key[:14], canonical_smiles=Chem.MolToSmiles(canonical, isomericSmiles=False),
                          exact_mass=float(rdMolDescriptors.CalcExactMolWt(canonical)) if charge == 0 else None,
                          formula=rdMolDescriptors.CalcMolFormula(canonical), formal_charge=charge, status="ok")
    except (ValueError, RuntimeError, TypeError):
        result["status"] = "error"
    return result


def _source_bindings():
    return {"identity_method": CACHE_METHOD, "rdkit_version": EXPECTED_RDKIT_VERSION,
            "official_identity_source_sha256": sha256_file(Path(official_identity.__file__)),
            "cache_implementation_sha256": sha256_file(Path(__file__))}


def build_identity_cache(metadata_path, output, *, workers=16, batch_size=512):
    assert_rdkit_version()
    metadata_path, output = Path(metadata_path), Path(output)
    if workers < 1 or batch_size < 1:
        raise ValueError("Positive worker and batch limits required")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        return load_identity_cache(output, metadata_path).manifest
    metadata_sha = sha256_file(metadata_path)
    structures = pl.read_parquet(metadata_path, columns=["normalized_smiles"])["normalized_smiles"].drop_nulls().unique().sort().to_list()
    if not structures:
        raise ValueError("No metadata structures to cache")
    target, pending = output / "identities.parquet", output / "identities.pending.parquet"
    done, invalid = 0, 0
    with ProcessPoolExecutor(max_workers=workers) as executor, pq.ParquetWriter(pending, _SCHEMA, compression="zstd") as writer:
        rows = []
        for row in executor.map(_mechanical_identity, structures, chunksize=32):
            rows.append(row)
            done += 1
            invalid += row["status"] != "ok"
            if len(rows) >= batch_size:
                writer.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA))
                rows.clear()
            if done % 10000 == 0:
                print(f"Stage3 mechanical identities: {done}/{len(structures)}", flush=True)
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA))
    pending.replace(target)
    manifest = {"version": CACHE_VERSION, **_source_bindings(), "metadata_sha256": metadata_sha,
                "rows": done, "invalid_structures": invalid, "workers": workers,
                "identities_sha256": sha256_file(target), "identities_size_bytes": target.stat().st_size,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "learned_features": False, "fold_roles_used": False}
    pending_manifest = output / "manifest.pending.json"
    pending_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    pending_manifest.replace(output / "manifest.json")
    return manifest


class IdentityCache(dict):
    def __init__(self, records, manifest):
        super().__init__((row["normalized_smiles"], row) for row in records)
        self.manifest = manifest


def load_identity_cache(directory, metadata_path):
    assert_rdkit_version()
    directory, metadata_path = Path(directory), Path(metadata_path)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != CACHE_VERSION:
        raise ValueError("Unsupported mechanical identity cache version")
    if any(manifest.get(key) != value for key, value in _source_bindings().items()):
        raise ValueError("Mechanical identity cache method/source/RDKit binding changed")
    if manifest.get("metadata_sha256") != sha256_file(metadata_path):
        raise ValueError("Mechanical identity cache metadata provenance changed")
    target = directory / "identities.parquet"
    if (target.stat().st_size != manifest["identities_size_bytes"]
            or sha256_file(target) != manifest["identities_sha256"]):
        raise ValueError("Mechanical identity cache output hash mismatch")
    frame = pl.read_parquet(target)
    if set(frame.columns) != set(_COLUMNS) or frame.height != manifest["rows"] or frame["normalized_smiles"].n_unique() != frame.height:
        raise ValueError("Invalid mechanical identity cache rows/schema")
    records = frame.to_dicts()
    for row in records:
        if row["status"] == "ok" and (not row["official_key"] or len(row["official_key"]) != 14
                or not row["canonical_smiles"] or not row["formula"] or row["formal_charge"] is None
                or (row["exact_mass"] is not None and not math.isfinite(row["exact_mass"]))):
            raise ValueError("Invalid cached mechanical structure attributes")
    return IdentityCache(records, manifest)
