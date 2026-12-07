"""Small real-RDKit regression snapshots, never copies of private catalogue rows."""
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

from scripts import audit_catalogue_properties as audit


def _fingerprint(molecule):
    bits = np.zeros(4263, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
                                  .GetFingerprint(molecule), bits[:4096])
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), bits[4096:])
    return np.packbits(bits, bitorder='little')


def snapshot(tmp_path, molecules, *, bad_formula=False):
    root = tmp_path / 'catalogue'; root.mkdir()
    scorer, model = audit._np_scorer()
    texts = [Chem.MolToSmiles(mol, isomericSmiles=False) for mol in molecules]
    encoded = [text.encode() for text in texts]
    arrays = {'masses': np.asarray([rdMolDescriptors.CalcExactMolWt(m) for m in molecules], dtype='<f8'),
        'smiles_offsets': np.asarray([0, *np.cumsum([len(x) for x in encoded])], dtype='<u8'),
        'keys': np.asarray([chr(65 + n) * 14 for n in range(len(molecules))], dtype='S14'),
        'fingerprints': np.asarray([_fingerprint(m) for m in molecules], dtype=np.uint8),
        'np_likeness': np.asarray([scorer.scoreMol(m, model) for m in molecules], dtype='<f2'),
        'source_flags': np.asarray([1, *[0] * (len(molecules) - 1)], dtype='<u4')}
    for name, values in arrays.items():
        np.save(root / (name + '.npy'), values, allow_pickle=False)
    (root / 'smiles.utf8').write_bytes(b''.join(encoded))
    formulas = [rdMolDescriptors.CalcMolFormula(mol) for mol in molecules]
    if bad_formula:
        formulas[0] = 'not-a-formula'
    pq.write_table(pa.table({'molecular_formula': formulas}), root / 'structures.parquet')
    manifest = {'format_version': 1, 'rows': len(molecules), 'rdkit_version': rdBase.rdkitVersion,
        'mass_range_da': [140., 1200.], 'source_flags': {'coconut': 1, 'lotus': 2, 'npatlas': 4},
        'files': {p.name: {'sha256': audit.sha256(p), 'bytes': p.stat().st_size} for p in root.iterdir()}}
    (root / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True))
    return root


def test_real_isotope_serialization_mismatch_corrects_properties_without_mutating_base(tmp_path):
    # The catalogue producer discarded isotope labels in its returned string but
    # previously calculated mass/fingerprints/NP-score on the labelled molecule.
    molecules = [Chem.MolFromSmiles('CCCCCCCC(=O)NCC[18F]'),
                 Chem.MolFromSmiles('[2H]C([2H])([2H])CCCCCCCCO'), Chem.MolFromSmiles('CCCCCCCCCO')]
    root = snapshot(tmp_path, molecules)
    before = {p.name: audit.sha256(p) for p in root.iterdir()}
    out = tmp_path / 'audit'
    summary = audit.audit_catalogue(root, out, workers=1)
    assert summary['formula_mass_rows_checked'] == 3
    assert summary['fresh_smiles_rows_checked'] == summary['mass_mismatch_rows'] == 2
    assert summary['fingerprint_mismatch_rows_among_examined'] == 1
    assert summary['np_likeness_mismatch_rows_among_examined'] == 1
    assert summary['formula_mismatch_rows'] == summary['fresh_smiles_parse_failures'] == 0
    overlay = json.loads((out / 'canonical_catalogue_properties_overlay_v1_private.json').read_text())
    row = overlay['rows'][0]
    plain = Chem.MolFromSmiles(Chem.MolToSmiles(molecules[0], isomericSmiles=False))
    assert row['new_mass'] == pytest.approx(rdMolDescriptors.CalcExactMolWt(plain), abs=1e-12)
    assert bytes.fromhex(row['new_fingerprint_hex']) == _fingerprint(plain).tobytes()
    assert overlay['rows'][1]['fingerprint_bit_difference'] > 0
    assert overlay['candidate_count'] == 3 and summary['rows_removed'] == 0
    seed = json.loads((out / 'np_seed_overlap_private.json').read_text())
    assert seed['np_seed_count'] == seed['overlap_count'] == 1
    assert {p.name: audit.sha256(p) for p in root.iterdir()} == before
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in out.iterdir())
    assert not summary['historical_actual_audit_relabelled']
    assert summary['portable_entrypoint_sha256'] == audit.sha256(audit.__file__)


def test_corrected_mass_below_legacy_cutoff_is_reported_and_retained(tmp_path):
    molecule = Chem.AddHs(Chem.MolFromSmiles('CCCCCCCCO'))
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 1:
            atom.SetIsotope(2)
    root = snapshot(tmp_path, [molecule])
    assert np.load(root / 'masses.npy')[0] > 140
    report = audit.audit_catalogue(root, tmp_path / 'audit', workers=1)
    patch = json.loads((tmp_path / 'audit/canonical_catalogue_properties_overlay_v1_private.json').read_text())
    assert patch['rows'][0]['new_mass'] < 140
    assert report['corrected_rows_below_legacy_minimum'] == 1
    assert report['rows'] == patch['candidate_count'] == 1
    assert report['rows_removed'] == 0


def test_unparsed_formula_falls_back_to_actual_structure_and_never_claims_all_fresh_rows(tmp_path):
    root = snapshot(tmp_path, [Chem.MolFromSmiles('CCCCCCCCCO')], bad_formula=True)
    report = audit.audit_catalogue(root, tmp_path / 'audit', workers=1)
    assert report['unparsed_formula_rows'] == report['fresh_smiles_rows_checked'] == 1
    assert report['formula_mismatch_rows'] == 1 and report['mass_mismatch_rows'] == 0
    assert not report['fresh_smiles_or_fingerprint_all_rows_claimed']


def test_explicit_input_paths_and_real_spawned_cli_are_private_and_fail_closed(tmp_path):
    root = snapshot(tmp_path, [Chem.MolFromSmiles('CCCCCCCC(=O)NCC[18F]')])
    mechanical = tmp_path / 'mechanical.npy'; mechanical.write_bytes((root / 'fingerprints.npy').read_bytes())
    seeds = tmp_path / 'seeds'; seeds.mkdir(); np.save(seeds / 'row_ids.npy', np.asarray([0], dtype=np.int64))
    (seeds / 'manifest.json').write_text(json.dumps({'format': 'casmi26-stage4-np-seeds-v1',
        'catalog_manifest_sha256': audit.sha256(root / 'manifest.json'), 'files': {
            'row_ids.npy': {'sha256': audit.sha256(seeds / 'row_ids.npy')}}}))
    out = tmp_path / 'audit'
    command = [sys.executable, audit.__file__, '--catalog-root', str(root), '--fingerprints', str(mechanical),
               '--np-seed-root', str(seeds), '--output', str(out), '--workers', '2']
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=30)
    assert completed.returncode == 0, completed.stderr
    safe = json.loads(completed.stdout)
    assert safe['status'] == 'AUDIT_COMPLETE' and safe['rows'] == 1
    assert set(safe).isdisjoint({'rows_details', 'key', 'smiles'})
    with pytest.raises(audit.AuditError, match='output_already_exists'):
        audit.audit_catalogue(root, out, workers=1)
    with pytest.raises(audit.AuditError, match='separate_output_directory_required'):
        audit.audit_catalogue(root, root / 'new-output', workers=1)
    mechanical.write_bytes(b'altered input')
    with pytest.raises(audit.AuditError, match='input_sha256_mismatch'):
        audit.audit_catalogue(root, tmp_path / 'tampered-audit', fingerprints=mechanical, workers=1)
    assert not (tmp_path / 'tampered-audit').exists()
