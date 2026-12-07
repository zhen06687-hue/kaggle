#!/usr/bin/env python3
"""Reproduce the serialized-structure property audit without changing a catalogue.

This portable entry point implements the formula-first audit algorithm. It is a
new producer: historical private audit receipts and hashes must not be relabelled
as executions of this script. All formula/mass rows are checked; only formula
anomalies are freshly parsed for mass, fingerprint and NP-score comparison.
Outputs contain structures and keys and are created privately, without overwrite.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import re
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDConfig, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

ELEMENTS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I')
ATOMIC_MASSES = {e: Chem.GetPeriodicTable().GetMostCommonIsotopeMass(e) for e in ELEMENTS}
FORMULA_PATTERN = re.compile(r'([A-Z][a-z]?)([0-9]*)')
NP_SOURCES = ('coconut', 'lotus', 'npatlas')
FINGERPRINT_BITS, FINGERPRINT_BYTES = 4263, 533


class AuditError(ValueError):
    """Errors contain static categories, never candidate contents."""


def require(condition, category):
    if not condition:
        raise AuditError(category)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def private_json(path, data):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def formula_batch(formulas):
    values = []
    for formula in formulas:
        parts = FORMULA_PATTERN.findall(formula) if isinstance(formula, str) else []
        valid = (bool(parts) and ''.join(e + n for e, n in parts) == formula
                 and all(e in ATOMIC_MASSES and (not n or int(n) > 0) for e, n in parts))
        values.append(math.fsum(ATOMIC_MASSES[e] * (int(n) if n else 1) for e, n in parts)
                      if valid else float('nan'))
    return values


def _np_scorer():
    path = Path(RDConfig.RDContribDir) / 'NP_Score' / 'npscorer.py'
    spec = importlib.util.spec_from_file_location('_portable_catalogue_np_score', path)
    require(spec is not None and spec.loader is not None, 'public_np_score_model_missing')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with gzip.open(path.parent / 'publicnp.model.gz', 'rb') as stream:
        model = pickle.load(stream)  # Trusted public model shipped in the pinned RDKit wheel.
    return module, model


def _verified_inputs(root, manifest, fingerprints):
    files = {name: root / name for name in ('structures.parquet', 'masses.npy', 'smiles_offsets.npy',
             'smiles.utf8', 'keys.npy', 'np_likeness.npy', 'source_flags.npy')}
    files['fingerprints.npy'] = fingerprints
    def verify(item):
        name, path = item
        require(path.is_file(), 'catalogue_input_missing')
        before = path.stat(); actual = sha256(path); after = path.stat()
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'input_changed_while_hashing')
        require(actual == manifest['files'][name]['sha256'], 'input_sha256_mismatch')
        return {'path': name, 'sha256': actual, 'bytes': after.st_size,
                'device_id': after.st_dev, 'inode': after.st_ino, 'mtime_ns': after.st_mtime_ns}
    with ThreadPoolExecutor(max_workers=4) as pool:
        pins = list(pool.map(verify, files.items()))
    return files, pins


def _seed_rows(root, manifest, flags, seed_root, base_sha):
    bits = [manifest['source_flags'][name] for name in NP_SOURCES]
    require(all(type(bit) is int and bit > 0 and not bit & (bit - 1) for bit in bits)
            and len(set(bits)) == len(bits), 'invalid_np_source_bits')
    mask = int(np.bitwise_or.reduce(bits))
    expected = np.flatnonzero(np.asarray(flags) & mask)
    pins = []
    if seed_root is not None:
        seed_manifest_path = seed_root / 'manifest.json'
        seed_manifest = json.loads(seed_manifest_path.read_text())
        require(seed_manifest.get('format') == 'casmi26-stage4-np-seeds-v1'
                and seed_manifest.get('catalog_manifest_sha256') == base_sha,
                'seed_catalogue_binding_mismatch')
        path = seed_root / 'row_ids.npy'; actual = sha256(path)
        require(actual == seed_manifest['files']['row_ids.npy']['sha256'], 'seed_rows_sha256_mismatch')
        rows = np.load(path, mmap_mode='r', allow_pickle=False)
        require(np.issubdtype(rows.dtype, np.integer) and rows.ndim == 1
                and np.array_equal(np.sort(rows), expected), 'seed_rows_not_actual_np_population')
        pins = [{'path': 'seed_manifest.json', 'sha256': sha256(seed_manifest_path)},
                {'path': 'seed_row_ids.npy', 'sha256': actual}]
    return expected, mask, pins


def audit_catalogue(catalog_root, output, *, fingerprints=None, np_seed_root=None, workers=20):
    """Audit a snapshot and write separate private evidence and sparse corrections."""
    started = time.monotonic()
    require(type(workers) is int and 1 <= workers <= 64, 'invalid_worker_count')
    root, output = Path(catalog_root).resolve(), Path(output).absolute()
    seed_root = Path(np_seed_root).resolve() if np_seed_root is not None else None
    require(root.is_dir() and not output.resolve().is_relative_to(root), 'separate_output_directory_required')
    if seed_root is not None:
        require(not output.resolve().is_relative_to(seed_root), 'output_inside_seed_inputs')
    require(not output.exists(), 'output_already_exists')
    fp_path = Path(fingerprints).resolve() if fingerprints is not None else root / 'fingerprints.npy'
    manifest_path = root / 'manifest.json'; base_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text()); count = manifest.get('rows')
    require(type(count) is int and count > 0 and manifest.get('format_version') == 1,
            'unsupported_catalogue_manifest')
    require(manifest.get('rdkit_version') == rdBase.rdkitVersion
            or manifest.get('rdkit_version', '').replace('.03.', '.3.') == rdBase.rdkitVersion,
            'rdkit_version_mismatch')
    files, pins = _verified_inputs(root, manifest, fp_path)
    arrays = {name: np.load(files[name + '.npy'], mmap_mode='r', allow_pickle=False)
              for name in ('masses', 'smiles_offsets', 'keys', 'np_likeness', 'source_flags', 'fingerprints')}
    require(arrays['masses'].shape == arrays['keys'].shape == arrays['source_flags'].shape ==
            arrays['np_likeness'].shape == (count,) and arrays['smiles_offsets'].shape == (count + 1,)
            and arrays['fingerprints'].shape == (count, FINGERPRINT_BYTES), 'catalogue_array_shape_mismatch')
    require(all(not a.flags.writeable for a in arrays.values()), 'readonly_mmaps_required')
    require(np.isfinite(arrays['masses']).all(), 'nonfinite_catalogue_mass')
    seeds, seed_mask, seed_pins = _seed_rows(root, manifest, arrays['source_flags'], seed_root, base_sha)
    formulas = pq.read_table(files['structures.parquet'], columns=['molecular_formula'])['molecular_formula'].combine_chunks()
    require(len(formulas) == count, 'formula_row_count_mismatch')
    encoded = pc.dictionary_encode(formulas); unique = encoded.dictionary.to_pylist()
    indices = pc.fill_null(encoded.indices, -1).to_numpy(zero_copy_only=False)
    chunks = [unique[start:start + 4096] for start in range(0, len(unique), 4096)]
    if workers == 1:
        masses_by_formula = [formula_batch(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            masses_by_formula = list(pool.map(formula_batch, chunks))
    standard = np.asarray([value for chunk in masses_by_formula for value in chunk], dtype=np.float64)
    expected = np.full(count, np.nan); valid_indices = indices >= 0
    expected[valid_indices] = standard[indices[valid_indices]]
    unknown = ~np.isfinite(expected); deltas = np.asarray(arrays['masses']) - expected
    selected = np.flatnonzero(unknown | (np.abs(deltas) > 1e-5))
    text = np.memmap(files['smiles.utf8'], mode='r', dtype=np.uint8)
    offsets = arrays['smiles_offsets']
    require(offsets[0] == 0 and offsets[-1] == len(text) and np.all(offsets[1:] >= offsets[:-1]), 'invalid_smiles_offsets')
    scorer, np_model = _np_scorer(); morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    details, patches, parse_failures = [], [], 0
    for row in selected:
        row = int(row); start, stop = offsets[row:row + 2]
        smiles = text[int(start):int(stop)].tobytes().decode('utf-8')
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        key = arrays['keys'][row].decode('ascii')
        if molecule is None:
            parse_failures += 1
            details.append({'catalog_row_id': row, 'key': key, 'smiles': smiles, 'status': 'invalid_serialized_smiles'})
            continue
        mass = float(rdMolDescriptors.CalcExactMolWt(molecule)); formula = rdMolDescriptors.CalcMolFormula(molecule)
        bits = np.zeros(FINGERPRINT_BITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(morgan.GetFingerprint(molecule), bits[:4096])
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), bits[4096:])
        packed = np.packbits(bits, bitorder='little'); original = arrays['fingerprints'][row].tobytes()
        bitdiff = int(np.unpackbits(np.bitwise_xor(packed, np.frombuffer(original, dtype=np.uint8))).sum())
        score = float(np.float16(scorer.scoreMol(molecule, np_model)))
        require(math.isfinite(score), 'nonfinite_np_likeness')
        old_score = float(arrays['np_likeness'][row]); old_mass = float(arrays['masses'][row])
        old_formula = unique[int(indices[row])] if indices[row] >= 0 else None
        item = {'catalog_row_id': row, 'key': key, 'smiles': smiles, 'declared_formula': old_formula,
                'fresh_formula': formula, 'declared_mass': old_mass, 'fresh_mass': mass,
                'mass_mismatch': abs(old_mass - mass) > 1e-5, 'formula_mismatch': old_formula != formula,
                'fingerprint_bit_difference': bitdiff, 'old_np_likeness': old_score, 'new_np_likeness': score}
        details.append(item)
        if item['mass_mismatch'] or item['formula_mismatch'] or bitdiff or old_score != score:
            patches.append({'catalog_row_id': row, 'key': key, 'old_mass': old_mass, 'new_mass': mass,
                'smiles_sha256': hashlib.sha256(smiles.encode()).hexdigest(),
                'old_fingerprint_sha256': hashlib.sha256(original).hexdigest(),
                'new_fingerprint_sha256': hashlib.sha256(packed.tobytes()).hexdigest(),
                'new_fingerprint_hex': packed.tobytes().hex(), 'fingerprint_bit_difference': bitdiff,
                'old_np_likeness': old_score, 'new_np_likeness': score, 'old_formula': old_formula, 'new_formula': formula})
    require(sha256(manifest_path) == base_sha, 'base_manifest_changed_during_audit')
    for pin in pins:
        current = files[pin['path']].stat()
        require((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) ==
                (pin['device_id'], pin['inode'], pin['bytes'], pin['mtime_ns']), 'input_changed_during_audit')
    output.mkdir(mode=0o700, parents=False)
    private_json(output / 'anomalous_rows_private.json', details)
    corrected_ids = {r['catalog_row_id'] for r in patches}; overlap = sorted(corrected_ids.intersection(map(int, seeds)))
    legacy_min = float(manifest.get('mass_range_da', [140.])[0])
    summary = {'format': 'casmi26-catalogue-serialized-properties-audit-v1', 'status': 'AUDIT_COMPLETE',
        'rows': count, 'formula_mass_rows_checked': count, 'unique_formulas': len(unique),
        'unparsed_unique_formulas': int((~np.isfinite(standard)).sum()), 'unparsed_formula_rows': int(unknown.sum()),
        'fresh_smiles_rows_checked': len(selected), 'fresh_smiles_parse_failures': parse_failures,
        'mass_mismatch_rows': sum(r.get('mass_mismatch') is True for r in details),
        'formula_mismatch_rows': sum(r.get('formula_mismatch') is True for r in details),
        'fingerprint_mismatch_rows_among_examined': sum(r.get('fingerprint_bit_difference', 0) > 0 for r in details),
        'np_likeness_mismatch_rows_among_examined': sum(r.get('old_np_likeness') != r.get('new_np_likeness') for r in details if r.get('status') != 'invalid_serialized_smiles'),
        'correction_rows': len(patches), 'legacy_minimum_mass_da': legacy_min,
        'corrected_rows_below_legacy_minimum': sum(r['new_mass'] < legacy_min for r in patches),
        'legacy_cutoff_policy': 'report_and_retain_all_rows', 'rows_removed': 0,
        'base_catalogue_manifest_sha256': base_sha, 'input_files_verified': pins, 'seed_input_files_verified': seed_pins,
        'rdkit_version': rdBase.rdkitVersion, 'workers_requested': workers,
        'elapsed_seconds': time.monotonic() - started, 'all_base_inputs_readonly': True,
        'base_modified': False, 'models_or_embeddings_modified': False, 'gpu_used': False,
        'fresh_smiles_or_fingerprint_all_rows_claimed': False,
        'portable_entrypoint_sha256': sha256(__file__), 'historical_actual_audit_relabelled': False,
        'scope': 'All rows formula-vs-mass; fresh SMILES/fingerprints/NP checked only formula anomalies or unparsed formulas.'}
    private_json(output / 'summary_private.json', summary)
    overlay = {'format': 'casmi26-canonical-catalogue-properties-overlay-v1', 'base_catalog_manifest_sha256': base_sha,
        'candidate_count': count, 'rdkit_version': rdBase.rdkitVersion, 'audit_summary_sha256': sha256(output / 'summary_private.json'),
        'correction_count': len(patches), 'correction_scope': 'serialized canonical SMILES properties; base rows remain unchanged',
        'fingerprint_bytes_per_row': FINGERPRINT_BYTES, 'fingerprint_bitorder': 'little', 'rows': patches}
    private_json(output / 'canonical_catalogue_properties_overlay_v1_private.json', overlay)
    private_json(output / 'np_seed_overlap_private.json', {'format': 'casmi26-catalogue-correction-np-seed-intersection-v1',
        'base_catalog_manifest_sha256': base_sha, 'np_seed_count': len(seeds), 'np_source_mask': seed_mask,
        'np_sources': list(NP_SOURCES), 'corrected_row_count': len(patches), 'overlap_count': len(overlap),
        'all_rows_checked': count, 'private_overlaps': [{'catalog_row_id': r['catalog_row_id'], 'key': r['key']}
          for r in patches if r['catalog_row_id'] in overlap]})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog-root', required=True, type=Path)
    parser.add_argument('--fingerprints', type=Path, help='Explicit mechanical packed-FP snapshot; must match base SHA.')
    parser.add_argument('--np-seed-root', type=Path, help='Optional existing NP seed snapshot; otherwise derive real source flags.')
    parser.add_argument('--output', required=True, type=Path, help='New private directory outside all input roots.')
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args(argv)
    try:
        report = audit_catalogue(args.catalog_root, args.output, fingerprints=args.fingerprints,
                                  np_seed_root=args.np_seed_root, workers=args.workers)
        print(json.dumps({k: report[k] for k in ('status', 'rows', 'formula_mass_rows_checked', 'correction_rows',
              'fresh_smiles_rows_checked', 'fresh_smiles_parse_failures', 'corrected_rows_below_legacy_minimum',
              'rows_removed', 'elapsed_seconds')}, sort_keys=True))
        return 0
    except Exception as error:
        value = {'status': 'CATALOGUE_AUDIT_FAILED', 'error_class': type(error).__name__}
        if isinstance(error, AuditError):
            value['category'] = str(error)
        print(json.dumps(value, sort_keys=True))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
