"""Tiny delivery fixtures only; no model, actual ancestry pools or network."""
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import pytest

O=Path(__file__).resolve().parents[1]/'scripts'
s=importlib.util.spec_from_file_location('opaque_ancestry_layout',O/'prepare_stage5_opaque_ancestry_layout.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def fixture_source(tmp_path):
    root=tmp_path/'original';root.mkdir();files={};folds=[]
    for name in sorted(m.expected_paths()):
        if name in m.pool_paths():raw=gzip.compress(json.dumps([{'synthetic_fixture':name}]).encode(),mtime=0)
        else:raw=json.dumps({'synthetic_fixture':name}).encode()
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);p.chmod(0o640)
        files[name]={'sha256':digest(raw),'size_bytes':len(raw)}
    for fold in range(5):
        folds.append({'fold':fold,**{kind+'_'+role:f'fold_{fold}/{kind}_{role}.json'+('.gz' if role=='pool' else '')
            for kind in ('parent','child') for role in ('pool','report','audit')},
            'parent_checkpoint_sha256':str(fold+1)*64,'child_checkpoint_sha256':str(fold+2)*64,
            'parent_checkpoint_actual_sha_verified_by_producer':True})
    d={'format':m.FORMAT,'files':files,'folds':folds,'reference_official_keys':'reference_official_keys.npy',
        'producer_source_sha256':'1'*64,'old_membership_manifest_sha256':'2'*64,
        'old_nn_source_rows_relabelled':False,'query_labels_or_ground_truth_read':False,
        'nested_unrelated_science':{'semantic_digest':'3'*64,'fixture_not_real_science':True}}
    manifest=root/'manifest.json';manifest.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    return root,manifest,d

def test_pure_transform_changes_only_ten_keys_and_ten_fold_values(tmp_path):
    _,_,doc=fixture_source(tmp_path);before=copy.deepcopy(doc)
    new,mapping=m.transform(doc)
    assert doc==before and len(mapping)==10
    assert new['producer_source_sha256']==doc['producer_source_sha256']
    assert new['nested_unrelated_science']==doc['nested_unrelated_science']
    for old,dest in mapping.items():
        assert dest==old+'.bin' and new['files'][dest]==doc['files'][old]
    for name in m.expected_paths()-m.pool_paths():assert new['files'][name]==doc['files'][name]
    for old,row in zip(doc['folds'],new['folds']):
        assert {k:v for k,v in row.items() if k not in ('parent_pool','child_pool')}=={k:v for k,v in old.items() if k not in ('parent_pool','child_pool')}

def test_actual_e707_metadata_only_transforms_without_any_data_producer_change():
    p=O/'source-context-packet-r3/evidence'/m.ORIGINAL_MANIFEST_SHA256/'manifest.json'
    if not p.is_file():pytest.skip('private original ancestry manifest is not distributed')
    assert m.sha(p)==m.ORIGINAL_MANIFEST_SHA256
    doc=json.loads(p.read_bytes());new,mapping=m.transform(doc)
    assert len(new['files'])==31 and len(mapping)==10
    assert sum(doc['files'][x]['size_bytes'] for x in mapping)==179864287
    assert new['producer_source_sha256']==doc['producer_source_sha256']=='4d3e4c14aed44270e82de53fe0e21227acffd61b9aaaa3bc9c98ca26de78e215'
    assert {k:v for k,v in new.items() if k not in ('files','folds')}=={k:v for k,v in doc.items() if k not in ('files','folds')}

@pytest.mark.parametrize('change',['missing_file','already_opaque','wrong_fold_pool','duplicate_fold','unsafe_member','changed_reference_path'])
def test_wrong_or_repeated_relocation_population_is_rejected(tmp_path,change):
    _,_,doc=fixture_source(tmp_path)
    if change=='missing_file':del doc['files']['fold_0/parent_audit.json']
    elif change=='already_opaque':doc['files']['fold_0/parent_pool.json.gz.bin']=doc['files'].pop('fold_0/parent_pool.json.gz')
    elif change=='wrong_fold_pool':doc['folds'][0]['parent_pool']='fold_1/parent_pool.json.gz'
    elif change=='duplicate_fold':doc['folds'][1]['fold']=0
    elif change=='unsafe_member':doc['files']['../escape']=doc['files'].pop('reference_official_keys.npy')
    else:doc['reference_official_keys']='some-other.npy'
    with pytest.raises(ValueError):m.transform(doc)

@pytest.mark.parametrize('mode',['hardlink','copy'])
def test_actual_local_delivery_preserves_every_raw_byte_and_original_manifest(tmp_path,mode):
    root,manifest,doc=fixture_source(tmp_path);before=manifest.read_bytes();originals={n:(root/n).read_bytes() for n in doc['files']}
    modes={n:stat.S_IMODE((root/n).stat().st_mode) for n in doc['files']};output=tmp_path/'delivery'
    result=m.relocate(source_root=root,manifest=manifest,expected_manifest_sha256=m.sha(manifest),output=output,mode=mode)
    new=m.read(output/'manifest.json');receipt=m.read(result['relocation_receipt']['path'])
    assert manifest.read_bytes()==before and len(receipt['files'])==31
    assert receipt['renamed_pool_files']==10 and receipt['source_full_SHA_and_size_verified_files']==31
    assert receipt['pool_payloads_decoded'] is False and receipt['training_models_CV_or_runtime_execution_performed'] is False
    assert receipt['original_data_producer_source_sha256_preserved']==doc['producer_source_sha256']
    assert receipt['serializer_source_sha256']==m.sha(Path(m.__file__))
    assert not (output/'relocation_failed.json').exists()
    for name in doc['files']:
        target=output/(name+'.bin' if name in m.pool_paths() else name)
        assert target.read_bytes()==originals[name] and (root/name).read_bytes()==originals[name]
        assert stat.S_IMODE((root/name).stat().st_mode)==modes[name]
        assert (target.stat().st_ino==(root/name).stat().st_ino) is (mode=='hardlink')
    assert set(new['files'])=={n+'.bin' if n in m.pool_paths() else n for n in doc['files']}

def test_corrupt_or_symlinked_source_is_rejected_before_any_delivery(tmp_path):
    root,manifest,_=fixture_source(tmp_path);output=tmp_path/'delivery'
    pool=root/'fold_0/parent_pool.json.gz';pool.write_bytes(b'changed source')
    with pytest.raises(ValueError,match='source_asset_SHA'):m.relocate(source_root=root,manifest=manifest,
        expected_manifest_sha256=m.sha(manifest),output=output)
    assert not output.exists()

def test_source_symlink_and_existing_output_never_get_overwritten(tmp_path):
    root,manifest,_=fixture_source(tmp_path);pool=root/'fold_0/parent_pool.json.gz'
    actual=pool.with_name('original-gzip');pool.rename(actual);pool.symlink_to(actual)
    with pytest.raises(ValueError,match='symlink'):m.relocate(source_root=root,manifest=manifest,
        expected_manifest_sha256=m.sha(manifest),output=tmp_path/'delivery')
    pool.unlink();actual.rename(pool)
    output=tmp_path/'delivery';output.mkdir();(output/'keep').write_text('original output')
    with pytest.raises(ValueError,match='fresh_absolute'):m.relocate(source_root=root,manifest=manifest,
        expected_manifest_sha256=m.sha(manifest),output=output)
    assert (output/'keep').read_text()=='original output'

def test_receipt_fsync_failure_preserves_failure_marker_and_requires_real_exit0(tmp_path,monkeypatch):
    root,manifest,_=fixture_source(tmp_path);output=tmp_path/'delivery';original=m.fsync_directory;count=0
    def fail_once(path):
        nonlocal count
        count+=1
        if count==34:raise OSError('synthetic fsync failure after receipt candidate')
        return original(path)
    monkeypatch.setattr(m,'fsync_directory',fail_once)
    with pytest.raises(OSError,match='synthetic fsync'):m.relocate(source_root=root,manifest=manifest,
        expected_manifest_sha256=m.sha(manifest),output=output)
    assert (output/'opaque_ancestry_relocation_receipt.json').is_file()
    assert m.read(output/'relocation_failed.json')['successful_process_completion_claimed'] is False
    assert m.read(output/'opaque_ancestry_relocation_receipt.json')['requires_actual_exit0_and_no_failure_marker'] is True

def test_cli_without_execute_cannot_write_delivery(tmp_path,capsys):
    root,manifest,_=fixture_source(tmp_path);output=tmp_path/'delivery'
    assert m.main(['--source-root',str(root),'--manifest',str(manifest),
        '--expected-manifest-sha256',m.sha(manifest),'--output',str(output)])==1
    assert not output.exists() and 'REJECTED_OR_FAILED' in capsys.readouterr().out
