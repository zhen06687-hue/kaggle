"""Isolated Stage5 catalogue merge: corrected Stage4 rows plus reviewed PubChem.

No input asset is rewritten.  The old CandidateDB 533-byte *raw structure*
fingerprints are retained as that same explicitly named role. Model-native
fingerprints are a distinct SHA-bound input used to validate the retained-native
property overlay; the later mechanical-FP producer migrates them separately.
Meanwhile *physical* mass and NP-score corrections
from the SHA-bound serialized-structure overlay are materialized before the
new full mass sort.  Only genuinely new identities require RDKit preparation.
Old learned embeddings cannot be attached to this new row order by accident:
the manifest resets embeddings and exports explicit old/new row permutations.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase

from src.retrieval.candidate_db import (CandidateChemistry, CandidateDB, FORMAT_VERSION, KEY,
    PACKED_BYTES, SOURCE_FLAGS, SourceSpec, formula_hash, sha256_file)
from src.retrieval.stage4_catalog import CanonicalMassOverlay

FORMAT = "casmi26-stage5-corrected-pubchem-catalogue-merge-v1"
PUBCHEM_BIT = 1 << 7
_CHEMISTRY = None
_ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
_FORMULA = re.compile(r"([A-Z][a-z]?)([0-9]*)")


class CatalogueMergeError(ValueError):
    """Static categories only; never include a structure or query identity."""


def _require(ok, message):
    if not ok:
        raise CatalogueMergeError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _entity(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _private_json(path, value):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _event(event, **values):
    print(json.dumps({"event": event, **values}, sort_keys=True, allow_nan=False), flush=True)


def _safe_output(output, input_paths):
    output = Path(output).absolute()
    _require(not output.exists(), "A new output directory is required; existing releases are immutable")
    for parent in (output, *output.parents):
        _require(not parent.is_symlink(), "Output path cannot contain symlinks")
    for source in input_paths:
        source = Path(source).resolve()
        if source.is_dir():
            _require(not output.resolve().is_relative_to(source), "Output cannot be inside an input asset directory")
        _require(not source.is_relative_to(output.resolve()), "Output cannot contain an input asset")
    output.mkdir(parents=True, mode=0o700)
    return output


def _verify_input(path, digest):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink() and _sha(digest), "A regular SHA-bound input is required")
    before = _entity(path)
    _require(sha256_file(path) == digest and _entity(path) == before, "Input bytes changed or SHA-256 mismatched")
    return before


def _init_chemistry():
    global _CHEMISTRY
    _CHEMISTRY = CandidateChemistry()


def _prepare_new_batch(rows):
    """Fresh calculations are restricted to identities absent from old keys."""
    out = []
    for row in rows:
        with rdBase.BlockLogs():
            record = _CHEMISTRY.canonicalize(row["normalized_smiles"])
        _require(record is not None, "A prepared new PubChem structure failed the official neutral/mass/element filter")
        _require(record[KEY] == row[KEY], "Prepared PubChem identity differs from the serialized official IK14")
        _require(abs(record["mass"] - float(row["exact_neutral_mass"])) <= 1e-8
            and record["formula"] == row["molecular_formula"], "PubChem properties differ from its serialized canonical structure")
        packed, score = _CHEMISTRY.features(record["molecule"])
        out.append({KEY: record[KEY], "canonical_smiles": record["smiles"],
            "molecular_formula": record["formula"], "mass": record["mass"],
            "np_score": float(np.float16(score)), "packed": packed})
    return out


def _new_rows(rows, workers, batch_size):
    batches = (rows[start:start + batch_size] for start in range(0, len(rows), batch_size))
    if workers == 1:
        _init_chemistry()
        for batch in batches:
            yield from _prepare_new_batch(batch)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_chemistry) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_prepare_new_batch, batch))
            if len(pending) >= workers * 2:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def _formula_mass(formula):
    parts = _FORMULA.findall(formula) if isinstance(formula, str) else []
    _require(bool(parts) and "".join(e + n for e, n in parts) == formula
        and all(e in _ELEMENTS and (not n or int(n) > 0) for e, n in parts),
        "Catalogue contains a formula outside its declared neutral nonisotopic element contract")
    table = Chem.GetPeriodicTable()
    return math.fsum(table.GetMostCommonIsotopeMass(e) * (int(n) if n else 1) for e, n in parts)


def _check_formula_masses(formulas, masses):
    encoded = pc.dictionary_encode(formulas.combine_chunks())
    physical = np.array([_formula_mass(formula) for formula in encoded.dictionary.to_pylist()], dtype=np.float64)
    expected = physical[encoded.indices.to_numpy(zero_copy_only=False)]
    delta = np.abs(np.asarray(masses) - expected)
    _require(np.isfinite(delta).all() and np.all(delta <= 1e-5),
        "Corrected catalogue masses still disagree with serialized formulas; stale/incomplete mass overlay refused")
    return {"formula_mass_rows_checked": len(masses), "max_abs_formula_mass_delta_da": float(delta.max(initial=0))}


def _load_prior(path, digest):
    path = Path(path)
    _verify_input(path, digest)
    if path.suffix.lower() == ".parquet":
        frame = pl.read_parquet(path)
    else:
        frame = pl.read_csv(path, separator="\t", schema_overrides={KEY: pl.String,
            "pubchem_pmid_count": pl.Int64, "pubchem_log1p_pmid_count": pl.Float64})
    required = {KEY, "pubchem_pmid_count", "pubchem_log1p_pmid_count"}
    _require(required.issubset(frame.columns), "PMID prior must contain actual distinct-union count and log1p per IK14")
    frame = frame.select(sorted(required))
    _require(frame[KEY].n_unique() == len(frame) and frame.null_count().row(0) == (0, 0, 0),
        "PMID alias-union prior must already have exactly one complete actual count per identity")
    counts = frame["pubchem_pmid_count"].to_numpy()
    _require(counts.dtype.kind in "iu" and np.all(counts >= 0), "PMID prior contains a noninteger or negative count")
    logs = frame["pubchem_log1p_pmid_count"].to_numpy()
    _require(np.isfinite(logs).all() and np.allclose(logs, np.log1p(counts.astype(np.float64)), rtol=0, atol=1e-10),
        "PMID prior log1p is not the actual count's logarithm")
    return frame.with_columns(pl.col("pubchem_pmid_count").cast(pl.UInt64),
        pl.col("pubchem_log1p_pmid_count").cast(pl.Float64))


def _native_mechanics(base_root, old, base_sha256, manifest_path, manifest_sha256):
    """Verify the actual native producer, never substitute CandidateDB FP bytes.

    This is the same old-manifest/key/text/source verification used by the
    separate Stage5 model-native FP migration producer. No learned vectors are
    loaded, linked or relabelled by this catalogue merge.
    """
    from src.retrieval.stage5_mechanical_fingerprints import _read_old
    manifest_path = Path(manifest_path).absolute()
    _require(not manifest_path.is_symlink(), "Base native fingerprint manifest cannot be symlinked")
    manifest_path = manifest_path.resolve()
    manifest_entity = _verify_input(manifest_path, manifest_sha256)
    rows, document, path, values, verification = _read_old(base_root, manifest_path)
    descriptor = document["mechanical_fingerprints"]
    _require(document.get("format") == "casmi26-stage4-fold-catalogue-v1"
        and document.get("purpose") == "fold_bound_cv_and_deployment"
        and document.get("cv_use_allowed") is True and document.get("complete") is True,
        "Base native fingerprints require the actual complete Stage4 producer manifest")
    _require(rows.sha == base_sha256 and len(rows) == len(old)
        and document["candidate_db_cv_manifest_sha256"] == base_sha256
        and document["row_keys_sha256"] == old.manifest["files"]["keys.npy"]["sha256"]
        and np.array_equal(rows.keys, old.keys),
        "Base native fingerprints differ from the verified raw catalogue row identities")
    _require(_entity(manifest_path) == manifest_entity,
        "Base native fingerprint manifest changed while loading its producer")
    return values, {"manifest_sha256": manifest_sha256, "fingerprints_sha256": descriptor["sha256"],
        "fingerprints_bytes": descriptor["size_bytes"], "fingerprints_shape": list(values.shape),
        "row_keys_sha256": document["row_keys_sha256"], "catalogue_manifest_sha256": base_sha256,
        "mechanical_graph": document["mechanical_graph"], "full_native_sha_verified": True,
        "native_is_distinct_role_from_raw_candidate_fingerprints": True,
        "raw_candidate_fingerprints_sha256": old.manifest["files"]["fingerprints.npy"]["sha256"],
        "verification": verification}, [manifest_path, path]


def _write_release(frame, old, new_fps, output, prior):
    count = len(frame)
    old_ids = frame["old_row_id"].fill_null(-1).to_numpy().astype(np.int64, copy=False)
    new_fp_ids = frame["new_fp_id"].fill_null(-1).to_numpy().astype(np.int64, copy=False)
    old_to_new = np.empty(len(old), dtype="<i8")
    known_positions = np.flatnonzero(old_ids >= 0)
    old_to_new[old_ids[known_positions]] = known_positions
    _require(len(known_positions) == len(old) and len(np.unique(old_ids[known_positions])) == len(old),
        "Old/new row mapping did not retain every old identity exactly once")
    np.save(output / "old_to_new_row_ids.npy", old_to_new)
    np.save(output / "new_to_old_row_ids.npy", old_ids)
    fields = {"masses": ("<f8", (count,)), "source_flags": ("<u4", (count,)),
        "np_likeness": ("<f2", (count,)), "formula_hashes": ("<u8", (count,)),
        "keys": ("S14", (count,)), "fingerprints": ("u1", (count, PACKED_BYTES)),
        "smiles_offsets": ("<u8", (count + 1,)), "pubchem_pmid_count": ("<u8", (count,)),
        "pubchem_pmid_log1p": ("<f4", (count,)), "pubchem_pmid_available": ("u1", (count,))}
    arrays = {name: np.lib.format.open_memmap(output / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
        for name, (dtype, shape) in fields.items()}
    arrays["masses"][:] = frame["mass"].to_numpy()
    arrays["source_flags"][:] = frame["source_flags"].to_numpy()
    arrays["np_likeness"][:] = frame["np_score"].to_numpy()
    prior_join = frame.select(KEY).join(prior, on=KEY, how="left", maintain_order="left")
    available = prior_join["pubchem_pmid_count"].is_not_null().to_numpy()
    arrays["pubchem_pmid_available"][:] = available.astype(np.uint8)
    arrays["pubchem_pmid_count"][:] = prior_join["pubchem_pmid_count"].fill_null(0).to_numpy()
    arrays["pubchem_pmid_log1p"][:] = prior_join["pubchem_log1p_pmid_count"].fill_null(0).to_numpy()
    metadata = frame.select(KEY, "canonical_smiles", "molecular_formula").to_arrow()
    pq.write_table(metadata, output / "structures.parquet", compression="zstd", row_group_size=8192)
    offset = 0
    with (output / "smiles.utf8").open("xb") as stream:
        for start in range(0, count, 8192):
            stop = min(start + 8192, count)
            block = frame.slice(start, stop - start)
            keys = block[KEY].to_list()
            strings = block["canonical_smiles"].to_list()
            formulas = block["molecular_formula"].to_list()
            arrays["keys"][start:stop] = np.asarray(keys, dtype="S14")
            text = [s.encode("utf-8") for s in strings]
            lengths = np.array([len(s) for s in text], dtype=np.uint64)
            arrays["smiles_offsets"][start:stop] = offset + np.r_[np.uint64(0), np.cumsum(lengths[:-1])]
            stream.write(b"".join(text))
            offset += int(lengths.sum())
            ids = old_ids[start:stop]
            known = ids >= 0
            formula_values = np.empty(stop - start, dtype="<u8")
            formula_values[known] = old.formula_hashes[ids[known]]
            if (~known).any():
                formula_values[~known] = [formula_hash(formulas[i]) for i in np.flatnonzero(~known)]
            arrays["formula_hashes"][start:stop] = formula_values
            fp = np.empty((stop - start, PACKED_BYTES), dtype=np.uint8)
            fp[known] = old.fingerprints[ids[known]]
            if (~known).any():
                fp[~known] = new_fps[new_fp_ids[start:stop][~known]]
            arrays["fingerprints"][start:stop] = fp
    arrays["smiles_offsets"][count] = offset
    for array in arrays.values():
        array.flush()
    del arrays
    return {"pmid_prior_observed_catalogue_rows": int(available.sum()),
        "candidate_raw_fingerprints_reused_old_rows": len(old), "candidate_raw_fingerprints_fresh_new_rows": len(new_fps),
        "old_rows_retained_below_legacy_140_da": int(np.count_nonzero(frame["mass"].to_numpy()[known_positions] < 140.)),
        "actual_mass_min_da": float(frame["mass"].min()), "actual_mass_max_da": float(frame["mass"].max())}


def merge_catalogue(*, base_catalogue, base_manifest_sha256, properties_overlay, properties_overlay_sha256,
        base_mechanical_manifest, base_mechanical_manifest_sha256,
        pubchem_structures, pubchem_structures_sha256, pubchem_source_spec, pmid_prior, pmid_prior_sha256,
        output, workers=20, batch_size=256):
    started = time.monotonic()
    _require(type(workers) is int and 1 <= workers <= 20 and type(batch_size) is int and batch_size > 0,
        "Use 1..20 chemistry workers and a positive batch size")
    base_root = Path(base_catalogue).resolve()
    manifest_path = base_root / "manifest.json"
    _verify_input(manifest_path, base_manifest_sha256)
    _verify_input(properties_overlay, properties_overlay_sha256)
    _verify_input(pubchem_structures, pubchem_structures_sha256)
    source_data = json.loads(Path(pubchem_source_spec).read_text())
    spec = SourceSpec(**source_data)
    spec.validate()
    _require(spec.name == "pubchem" and Path(spec.path).resolve() == Path(pubchem_structures).resolve()
        and spec.sha256 == pubchem_structures_sha256, "Reviewed PubChem source spec differs from the exact prepared input")
    prior = _load_prior(pmid_prior, pmid_prior_sha256)
    _event("stage5_catalogue_source_and_prior_verified", actual_pmid_prior_rows=len(prior))
    old = CandidateDB(base_root)
    _require(old.manifest["format_version"] == FORMAT_VERSION and old.manifest["source_flags"] == SOURCE_FLAGS
        and SOURCE_FLAGS["pubchem"] == PUBCHEM_BIT and old.manifest.get("development_record_limit") is None,
        "Full base catalogue's source bits/format differ from the frozen Stage4 contract")
    _event("stage5_catalogue_base_raw_verified", actual_base_rows=len(old))
    native_fp, native_binding, native_paths = _native_mechanics(base_root, old, base_manifest_sha256,
        base_mechanical_manifest, base_mechanical_manifest_sha256)
    _event("stage5_catalogue_base_native_verified", native_rows=len(native_fp),
        candidate_raw_native_full_file_sha_equal=native_binding["fingerprints_sha256"] == native_binding["raw_candidate_fingerprints_sha256"])
    input_paths = [manifest_path, Path(properties_overlay), Path(pubchem_structures), Path(pubchem_source_spec), Path(pmid_prior)]
    input_paths += [base_root / name for name in old.manifest["files"]]
    input_paths.extend(native_paths)
    # The overlay may reference small adjacent property/proof files. Preserve
    # their descriptors too; CanonicalMassOverlay verifies their exact SHA.
    overlay_document = json.loads(Path(properties_overlay).read_text())
    if overlay_document.get("format") == CanonicalMassOverlay.RUNTIME_FORMAT:
        for name in ("properties", "producer_proof"):
            relative = overlay_document.get(name, {}).get("path")
            _require(isinstance(relative, str) and not Path(relative).is_absolute()
                and ".." not in Path(relative).parts, "Unsafe adjacent overlay dependency")
            path = Path(properties_overlay).parent / relative
            _require(path.is_file() and not path.is_symlink(), "Missing/unsafe adjacent overlay dependency")
            if path not in input_paths:
                input_paths.append(path)
    entities = {str(path.resolve()): _entity(path) for path in input_paths}
    overlay = CanonicalMassOverlay(properties_overlay, properties_overlay_sha256,
        base_manifest_sha256=base_manifest_sha256, masses=old.masses, keys=old.keys,
        smiles_reader=old.smiles, fingerprints=native_fp, np_likeness=old.np_likeness)
    if overlay.retain_model_fingerprints:
        proof = overlay.producer_proof
        _require(proof.get("base_embedding_manifest_sha256") == native_binding["manifest_sha256"]
            and proof.get("index_mechanical_fingerprints_sha256") == native_binding["fingerprints_sha256"],
            "Retained-native property proof refers to another actual mechanical producer/file")
    _event("stage5_catalogue_verified_inputs", base_rows=len(old), corrected_base_rows=len(overlay.row_ids))
    old_table = pq.read_table(base_root / "structures.parquet", columns=[KEY, "canonical_smiles", "molecular_formula"])
    _require(len(old_table) == len(old), "Old metadata does not align with its mechanical arrays")
    old_keys = np.asarray(old_table[KEY].to_pylist(), dtype="S14")
    _require(np.array_equal(old_keys, old.keys), "Old Parquet identity order differs from the fingerprint array")
    del old_keys
    corrected_masses = np.asarray(old.masses).copy()
    corrected_masses[overlay.row_ids] = overlay.new_masses
    corrected_np = np.asarray(old.np_likeness).astype(np.float32)
    corrected_np[overlay.row_ids] = overlay.new_np_likeness
    formula_audit = _check_formula_masses(old_table["molecular_formula"], corrected_masses)
    base = pl.from_arrow(old_table).with_columns(pl.Series("old_row_id", np.arange(len(old), dtype=np.int64)),
        pl.Series("mass", corrected_masses), pl.Series("np_score", corrected_np),
        pl.Series("source_flags", np.asarray(old.source_flags)), pl.lit(None, dtype=pl.Int64).alias("new_fp_id"))
    _require(base[KEY].n_unique() == len(base), "Base catalogue is not deduplicated by official IK14")
    public = pl.read_parquet(pubchem_structures)
    required = {"cid", KEY, "normalized_smiles", "exact_neutral_mass", "molecular_formula"}
    _require(required.issubset(public.columns) and len(public) > 0, "Prepared PubChem input schema is incomplete or empty")
    _require(public.select(list(required)).null_count().row(0) == (0, 0, 0, 0, 0), "Prepared PubChem records contain null properties")
    _require(public["cid"].dtype.is_integer() and public["cid"].min() > 0
        and public[KEY].str.contains(r"^[A-Z]{14}$").all(), "Prepared PubChem CID or official identity is invalid")
    _require(public.group_by("cid").agg(pl.col(KEY).n_unique().alias("identities"))["identities"].max() == 1,
        "One PubChem CID has conflicting prepared official identities")
    # Keep every CID alias for the exported trace, but calculate new chemistry
    # only once per identity. Shared old identities preserve their exact old
    # serialized representation, fingerprint and row identity mapping.
    distinct = public.sort(["cid", KEY, "normalized_smiles"]).unique(subset=[KEY], keep="first", maintain_order=True)
    new = distinct.join(base.select(KEY), on=KEY, how="anti")
    pub_keys = set(distinct[KEY].to_list())
    flags = base["source_flags"].to_numpy().copy()
    pub_membership = base[KEY].is_in(list(pub_keys)).to_numpy()
    flags[pub_membership] |= np.uint32(PUBCHEM_BIT)
    base = base.with_columns(pl.Series("source_flags", flags))
    rows = new.select(sorted(required)).to_dicts()
    _event("stage5_catalogue_fresh_chemistry", pubchem_cid_rows=len(public), pubchem_unique_identities=len(distinct),
        base_overlapping_identities=len(distinct) - len(new), actual_new_identities=len(new), workers=workers)
    prepared = list(_new_rows(rows, workers, batch_size)) if rows else []
    _require(len(prepared) == len(new), "New chemical preparation changed identity coverage")
    new_fps = np.asarray([np.frombuffer(row["packed"], dtype=np.uint8) for row in prepared], dtype=np.uint8).reshape(-1, PACKED_BYTES)
    if prepared:
        added = pl.DataFrame([{k: v for k, v in row.items() if k != "packed"} for row in prepared]).with_columns(
            pl.col("np_score").cast(pl.Float32), pl.lit(None, dtype=pl.Int64).alias("old_row_id"),
            pl.Series("new_fp_id", np.arange(len(prepared), dtype=np.int64)),
            pl.lit(PUBCHEM_BIT, dtype=pl.UInt32).alias("source_flags"))
        frame = pl.concat([base, added.select(base.columns)], how="vertical")
    else:
        frame = base
    frame = frame.sort(["mass", KEY])
    _require(frame[KEY].n_unique() == len(frame) == len(old) + len(new), "Merged catalogue lost or duplicated an identity")
    _require(len(prior.join(frame.select(KEY), on=KEY, how="anti")) == 0, "PMID prior contains identities outside the actual merged catalogue")
    output = _safe_output(output, [base_root, Path(base_mechanical_manifest).resolve().parent,
        properties_overlay, pubchem_structures, pmid_prior])
    stats = _write_release(frame, old, new_fps, output, prior)
    row_map = frame.select(KEY).with_row_index("new_catalog_row_id")
    aliases = public.select("cid", KEY).unique().join(row_map, on=KEY, how="left", maintain_order="left")
    _require(aliases["new_catalog_row_id"].null_count() == 0, "PubChem alias mapping lost an input CID identity")
    aliases.write_parquet(output / "pubchem_cid_aliases.parquet", compression="zstd")
    prior.write_parquet(output / "pubchem_pmid_prior.parquet", compression="zstd")
    _private_json(output / "merge_binding.json", {"format": FORMAT,
        "base_manifest_sha256": base_manifest_sha256, "base_properties_overlay_sha256": properties_overlay_sha256,
        "base_properties_rows_materialized": len(overlay.row_ids), "pubchem_structures_sha256": pubchem_structures_sha256,
        "pubchem_source_spec_sha256": sha256_file(pubchem_source_spec), "pmid_prior_sha256": pmid_prior_sha256,
        "base_assets_modified": False, "base_ik14_rows_all_retained": True,
        "candidate_raw_fingerprint_policy": "retain_raw_candidate_db_bytes_by_exact_ik14_only_new_identities_compute_structure_fingerprints",
        "native_fingerprint_overlay_validation": native_binding,
        "native_fingerprints_migrated_by_this_merge": False,
        "native_fingerprint_migration": "separate_stage5_mechanical_fingerprints_exact_identity_and_text_verified_producer",
        "corrected_mass_policy": "materialize_verified_serialized_structure_overlay_then_complete_mass_sort",
        "pmid_policy": "use_actual_preaggregated_distinct_alias_union_no_sum_or_max_of_cid_counts",
        "new_external_bit_added": {"pubchem": PUBCHEM_BIT}, "hmdb_bit_fabricated": False,
        "learned_embeddings_reused": False, "builder_sha256": sha256_file(__file__)})
    def asset(path):
        return path.name, {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(asset, sorted(output.iterdir())))
    counts = {"retained_base_identities": len(old), "pubchem_input_cid_rows": len(public),
        "pubchem_unique_identities": len(distinct), "pubchem_base_overlap_identities": len(distinct) - len(new),
        "new_pubchem_identities": len(new), "actual_merged_identities": len(frame), **stats}
    manifest = {**old.manifest, "rows": len(frame), "embeddings": None,
        "sources": [*old.manifest["sources"], asdict(spec)], "files": files,
        "development_record_limit": None, "source_flags": SOURCE_FLAGS,
        "counts": counts, "stage5_merge_format": FORMAT,
        "stage5_base_manifest_sha256": base_manifest_sha256,
        "stage5_base_native_mechanical_binding": native_binding,
        "candidate_fingerprint_role": "raw_candidate_structure_bits_not_relabelled_as_model_native",
        "physical_mass_range_da": [stats["actual_mass_min_da"], stats["actual_mass_max_da"]],
        "legacy_admission_mass_range_da": old.manifest.get("mass_range_da"),
        "mass_range_exception_policy": "retain_verified_existing_identities_with_corrected_physical_properties",
        "formula_mass_verification": formula_audit,
        "learned_embeddings": "absent_new_weights_and_new_sorted_row_order_require_fresh_encoding",
        "elapsed_seconds": time.monotonic() - started}
    for path, entity in entities.items():
        _require(_entity(path) == entity, "An immutable input changed while building the new catalogue")
    _private_json(output / "manifest.json", manifest)
    _event("stage5_catalogue_merge_complete", **counts, elapsed_seconds=manifest["elapsed_seconds"])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-catalogue", "base-manifest-sha256", "properties-overlay", "properties-overlay-sha256",
            "base-mechanical-manifest", "base-mechanical-manifest-sha256",
            "pubchem-structures", "pubchem-structures-sha256", "pubchem-source-spec", "pmid-prior", "pmid-prior-sha256", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    try:
        merge_catalogue(**vars(args))
        return 0
    except Exception as error:
        # RDKit or third-party exception text may contain a structure. Keep
        # public/control-plane diagnostics categorical; producer logs private.
        _event("stage5_catalogue_merge_failed", error_class=type(error).__name__,
            **({"category": str(error)} if isinstance(error, CatalogueMergeError) else {}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
