"""Local contract fixtures; these are never actual CV/native400 evidence."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

MODULE = Path(__file__).resolve().parents[1]/'scripts/prepare_stage5_release_remote.py'
spec = importlib.util.spec_from_file_location('private_stage5_release_helper', MODULE)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return path


def test_actual_asset_sha_and_duplicate_are_strict(tmp_path):
    p = tmp_path / 'real.bin'; p.write_bytes(b'actual bytes')
    a = h.Assets(); row = a.add(p, 'models/model.bin', 'model')
    assert row['sha256'] == h.sha(p)
    a.add(p, 'models/model.bin', 'model')
    q = tmp_path / 'other.bin'; q.write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='duplicate'):
        a.add(q, 'models/model.bin', 'model')
    with pytest.raises(ValueError, match='SHA_mismatch'):
        h.Assets().add(p, 'models/model.bin', 'model', '0' * 64)


@pytest.mark.parametrize('name', ['../outside', '/absolute', 'x\\windows', 'private_query_cache/x', 'train_indices.parquet'])
def test_release_path_refuses_private_or_unsafe(name):
    with pytest.raises(ValueError):
        h.safe(name)


@pytest.mark.parametrize('wheel', ['torch-2.6.whl', 'torchvision-1.whl', 'nvidia_cuda.whl', 'triton-1.whl'])
def test_cuda_replacement_wheels_refused(tmp_path, wheel):
    p = tmp_path / wheel; p.write_bytes(b'fixture wheel')
    with pytest.raises(ValueError, match='replacement_wheel'):
        h.Assets().add(p, 'wheels/' + wheel, 'wheel')


def test_manifest_directory_is_explicit_and_bound(tmp_path):
    root = tmp_path / 'catalog'; root.mkdir()
    p = root / 'masses.npy'; p.write_bytes(b'fixture numeric payload')
    (root / 'optimizer.pt').write_bytes(b'never collected')
    doc = {'files': {'masses.npy': {'sha256': h.sha(p), 'bytes': p.stat().st_size}}}
    write(root / 'manifest.json', doc)
    proof = {str(p.resolve()): {'sha256': h.sha(p), 'size_bytes': p.stat().st_size}}
    assets = h.Assets(); assets.directory(root, 'catalog', doc, 'catalog', integrity_rows=proof)
    assert set(assets.rows) == {'catalog/manifest.json', 'catalog/masses.npy'}
    with pytest.raises(ValueError, match='absent_from_actual_full_integrity'):
        h.Assets().directory(root, 'catalog', doc, 'catalog', integrity_rows={})


def test_integrity_private_actual_manifest_contract(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.inference.stage5_bundle import build_runtime_integrity_manifest
    p = tmp_path / 'numeric.npy'; p.write_bytes(b'fixture bytes')
    config = build_runtime_integrity_manifest(tmp_path, [{'source': str(p), 'role': 'bulk', 'sha256': h.sha(p)}])
    cp = write(tmp_path / 'configs/runtime_integrity_actual.json', config)
    receipt = {'status': 'ACTUAL_RUNTIME_INTEGRITY_INPUTS_AUDITED',
        'actual_full_sha256_of_each_declared_asset_verified': True,
        'runtime_fresh_full_bulk_sha_claimed': False, 'config': config}
    rp = write(cp.with_suffix('.receipt.json'), receipt)
    rows, proof = h.integrity_inputs(cp)
    assert rows[str(p.resolve())]['sha256'] == h.sha(p)
    assert proof['receipt']['sha256'] == h.sha(rp)
    receipt['runtime_fresh_full_bulk_sha_claimed'] = True; write(rp, receipt)
    with pytest.raises(ValueError, match='real_full_asset'):
        h.integrity_inputs(cp)


def test_smoke_receipt_never_promotes_unexecuted_forward(tmp_path):
    data = {'status': 'STAGE5_RETRIEVAL_SMOKE24_ACTUAL_HEALTH_VERIFIED',
        'unique_observed_molecules': 24, 'original_global_np_mask_population': 250,
        'all_five_outer_models_used': True,
        'actual_forward_candidate_availability_by_channel': {'iceberg': 3, 'glacier': 0}}
    p = write(tmp_path / 'health.json', data)
    with pytest.raises(ValueError, match='actual_both_forward'):
        h.smoke_adapter(p)
    data['actual_forward_candidate_availability_by_channel']['glacier'] = 1; write(p, data)
    result = h.smoke_adapter(p)
    assert result['actual_molecules'] == 24
    assert result['full400_or_bundle_smoke_verified'] is False
    assert result['actual_health_receipt']['sha256'] == h.sha(p)


def test_development_or_partial_cv_does_not_certify_formal():
    d = {'status': 'STAGE5_OUTER_FOLD_RANKERS_EVALUATED', 'development': False,
        'full_five_fold_scored': True, 'validation_molecules': 1250, 'natural_product_molecules': 250,
        'five_fold_ensemble_used_in_cv': False, 'truth_candidate_injection': False,
        'production_rankers_fitted': True}
    h.validate_cv(d)
    for key, bad in [('development', True), ('validation_molecules', 24), ('production_rankers_fitted', False)]:
        with pytest.raises(ValueError):
            h.validate_cv({**d, key: bad})


def test_membership_spec_binds_original_selector_not_expanded_catalog(tmp_path):
    old = tmp_path / 'original_catalog'; old.mkdir()
    write(old / 'manifest.json', {'fixture_original_selector': True})
    original = write(tmp_path / 'original-evaluation.json', {'catalog_root': str(old)})
    fixed = tmp_path / 'frozen-parent-source'; fixed.mkdir()
    fields = {}
    for name in ('metadata', 'identity_cache', 'cv_root', 'raw_train', 'observed_cache_manifest', 'stage2_index'):
        fields[name] = str(tmp_path / name)
    fields.update(identity_cache_manifest_sha256='f' * 64, folds=[])
    mapping = ('retriever_checkpoint', 'retriever_report', 'retriever_audit',
        'retriever_parent_checkpoint', 'retriever_parent_report', 'retriever_parent_audit', 'train_indices')
    for f in range(5):
        row = {'fold': f, 'retriever_parent_source_root': str(fixed)}
        for name in mapping:
            path = tmp_path / ('fold_' + str(f)) / (name + '.json')
            value = {'fixture': name}
            if name == 'retriever_report':
                value = {'pool_selection_audit': {'np_membership': {'candidate_manifest_sha256': h.sha(old / 'manifest.json')}}}
            write(path, value); row[name] = str(path)
        fields['folds'].append(row)
    eval_path = write(tmp_path / 'evaluation.json', fields)
    receipt = {'status': 'ACTUAL_EVALUATION_SPEC_PREPARED',
        'manifest': {'sha256': h.sha(eval_path)}, 'old_spec': h.evidence(original)}
    write(eval_path.with_suffix('.json.actual_receipt.json'), receipt)
    args = SimpleNamespace(evaluation_spec=eval_path, old_bundle=tmp_path / 'oldbundle',
        membership_spec_output=tmp_path / 'membership-spec.json')
    result = h.prepare_membership_spec(args)
    assert result['subset_proof_executed'] is False
    generated = json.loads(args.membership_spec_output.read_text())
    assert generated['np_selector_catalog_root'] == str(old)
    assert generated['stage2_index'] == fields['stage2_index']
    write(old / 'manifest.json', {'fixture_changed_selector': True})
    with pytest.raises(ValueError, match='NP_selector'):
        h.prepare_membership_spec(args)


def test_missing_actual_output_is_blocked_without_success(tmp_path, capsys):
    rc = h.main(['--source', str(tmp_path), '--evaluation-spec', str(tmp_path / 'missing-eval.json'),
        '--cv-root', str(tmp_path / 'cv'), '--smoke24-health', str(tmp_path / 'health.json'),
        '--output', str(tmp_path / 'release.json')])
    assert rc == 78
    message = json.loads(capsys.readouterr().out)
    assert message['status'] == 'BLOCKED_MISSING_ACTUAL_RELEASE_INPUT'
    assert message['success_claimed'] is False
    assert not (tmp_path / 'release.json').exists()


def test_formal_roster_accepts_only_reviewed_extra_proofs(tmp_path, monkeypatch):
    def row(path, role, content):
        p = tmp_path / path; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(content)
        return {'source': str(p), 'path': path, 'role': role, 'size_bytes': len(content), 'sha256': h.sha(p)}
    model = row('models/new.pt', 'model', b'actual fixture model')
    proof = row('proofs/native400.json', 'proof', b'actual fixture proof, not production claim')
    code = {'path': 'src/inference/runtime.py', 'role': 'source', 'size_bytes': 5, 'sha256': 'a' * 64}
    old = {'files': [{k: model[k] for k in ('path', 'role', 'size_bytes', 'sha256')}, code]}
    roster = sorted([*old['files'], {k: proof[k] for k in ('path', 'role', 'size_bytes', 'sha256')}], key=lambda r: r['path'])
    digest = h.hashlib.sha256(json.dumps(roster, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    gate = write(tmp_path / 'gate.json', {'subject_dev_manifest_sha256': 'b' * 64,
        'audited_assets': roster, 'actual_asset_roster_sha256': digest})
    a = h.Assets(); a.rows = {r['path']: r for r in (model, proof)}
    a.rows['provenance/stage5_compliance_actual.json'] = row('provenance/stage5_compliance_actual.json', 'proof', gate.read_bytes())
    monkeypatch.setattr(h, 'automatic_source_rows', lambda source: [code])
    assert len(h.strict_formal_roster(a, tmp_path, old, gate)) == 4
    a.rows['models/new.pt'] = {**model, 'sha256': 'c' * 64}
    with pytest.raises(ValueError, match='changed_or_removed'):
        h.strict_formal_roster(a, tmp_path, old, gate)
    a.rows['models/new.pt'] = model
    unreviewed = row('proofs/unreviewed.json', 'proof', b'new')
    a.rows[unreviewed['path']] = unreviewed
    with pytest.raises(ValueError, match='independently_audited'):
        h.strict_formal_roster(a, tmp_path, old, gate)
    a.rows.pop(unreviewed['path'])
    feature = row('extra_feature.npy', 'catalog', b'new feature')
    a.rows[feature['path']] = feature
    with pytest.raises(ValueError, match='unmeasured_scientific'):
        h.strict_formal_roster(a, tmp_path, old, gate)


def test_exact_actual_builder_source_closure_includes_ancestry():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    rows = h.automatic_source_rows(Path(__file__).resolve().parents[1])
    by_name = {r['path']: r for r in rows}
    name = 'src/inference/stage5_membership_ancestry.py'
    assert by_name[name]['sha256'] == h.sha(Path(__file__).resolve().parents[1] / name)
    assert 'scripts/run_stage5_offline_guard.py' not in by_name
    assert 'src/inference/stage5_native_offline.py' not in by_name


def test_production_ppm_preserves_actual_old_fit_and_rejects_fold_fit(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.reranker.metfrag_shield import AsymmetricPPMModel
    model = AsymmetricPPMModel(0., 1., 1., 0., 12, (), 'production_all_clean',
        'a' * 64, 'b' * 64, {}, {})
    original = write(tmp_path / 'stage4/ppm/production/ppm_model.json', model.report())
    old = tmp_path / 'oldbundle'; old.mkdir()
    (old / 'ppm_model.json').write_bytes(original.read_bytes())
    desc = {'path': 'ppm_model.json', 'purpose': 'production_all_clean', 'molecules': 12,
        'training_manifest_sha256': 'a' * 64}
    manifest = {'layout': {'ppm_model': desc}, 'files': [{'path': 'ppm_model.json', 'sha256': h.sha(original)}]}
    assets = h.Assets()
    result = h.production_ppm(assets, root=tmp_path, old_release=old, old_manifest=manifest)
    assert result['sha256'] == h.sha(original)
    assert assets.rows['ppm_model.json']['source'] == str(original.resolve())
    (old / 'ppm_model.json').write_bytes(b'different historical fit')
    with pytest.raises(ValueError, match='copy_differ'):
        h.production_ppm(h.Assets(), root=tmp_path, old_release=old, old_manifest=manifest)
    bad = {**model.report(), 'purpose': 'cv', 'excluded_folds': [0]}
    write(original, bad); (old / 'ppm_model.json').write_bytes(original.read_bytes())
    manifest['files'][0]['sha256'] = h.sha(original)
    with pytest.raises(ValueError, match='all_clean_fit'):
        h.production_ppm(h.Assets(), root=tmp_path, old_release=old, old_manifest=manifest)


def test_real_control_side_host_receipts_and_audit_can_be_explicitly_bound(tmp_path):
    # These are the actual already-acquired public host documents, not new
    # network lookups. This test certifies only byte/interface collection.
    import os
    fixture = os.getenv('CASMI26_STAGE5_PRIMARY_HOST_FIXTURE_DIR')
    if not fixture:pytest.skip('optional original primary-host receipt fixture not configured')
    host = Path(fixture)
    files = [(host / ('topic-' + key + '.json'), 'provenance/host/topic-' + key + '.json')
        for key in h.HOST_RECEIPTS]
    files += [(Path(__file__).resolve().parents[1] / 'COMPLIANCE_AUDIT.md', 'provenance/COMPLIANCE_AUDIT.md')]
    if not all(p.is_file() for p, _ in files):
        pytest.skip('Actual control-side primary receipts have not been returned in this workspace')
    rows = [{'source': str(p), 'path': dest, 'role': 'proof', 'sha256': h.sha(p), 'size_bytes': p.stat().st_size}
        for p, dest in files]
    fragment = write(tmp_path / 'compliance_assets.json', {'format': 'stage5-compliance-evidence-assets-v1', 'assets': rows})
    assets = h.Assets(); h.compliance_evidence_assets(assets, fragment)
    assert len(assets.rows) == 6
    write(fragment, {'format': 'stage5-compliance-evidence-assets-v1', 'assets': rows[1:]})
    with pytest.raises(ValueError, match='all_five_original'):
        h.compliance_evidence_assets(h.Assets(), fragment)
