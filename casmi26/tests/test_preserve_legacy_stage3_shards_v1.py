"""Small preservation fixtures; no real payload, remote access or detached job."""
import importlib.util
import json
import os
from pathlib import Path
import pytest

PROJECT=Path(__file__).resolve().parents[1]
FILE=PROJECT/'scripts/preserve_legacy_stage3_shards_v1.py'
s=importlib.util.spec_from_file_location('private_legacy_shards',FILE);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.H=m.safety(PROJECT/'scripts/preserve_legacy_stage3_vectors_v2.py')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')
    return {'document':value,'sha256':m.sha(path),'size_bytes':path.stat().st_size}


def observation(path,metadata=None):
    a=path.stat()
    return {'name':path.name,'device':a.st_dev,'inode':a.st_ino,'uid':a.st_uid,'nlink':a.st_nlink,
        'size_bytes':a.st_size,'mtime_ns':a.st_mtime_ns,'ctime_ns':a.st_ctime_ns,'regular':True,'symlink':False,
        **({'metadata':metadata} if metadata is not None else {})}


@pytest.fixture
def env(tmp_path,monkeypatch):
    root=tmp_path/'root';source=root/'release/fold_embeddings';source.mkdir(parents=True)
    parent=tmp_path/'mount/preserved';parent.mkdir(parents=True,mode=0o700);parent.chmod(0o700)
    proc=tmp_path/'proc';proc.mkdir()
    for key,value in [('ROOT',root),('SOURCE',source),('PARENT',parent),('SHARDS',2),('COUNT',12),('ROWS',3),('SHARD_ROWS',2),
            ('OWNER',os.getuid()),('SOURCE_DEV',tmp_path.stat().st_dev),('TARGET_DEV',tmp_path.stat().st_dev),('RESERVE',0)]:
        monkeypatch.setattr(m,key,value)
    monkeypatch.setattr(m.H,'OWNER',os.getuid())
    binding={'rows':3,'row_keys_sha256':'b'*64,'candidate_db_cv_manifest_sha256':'c'*64}
    bs=m.canonical(binding);monkeypatch.setattr(m,'BINDING_SHA',bs);monkeypatch.setattr(m,'ROW_KEYS_SHA','b'*64);monkeypatch.setattr(m,'CATALOGUE_SHA','c'*64)
    final={**binding,'binding_sha256':bs}
    top={}
    for name,doc in [('ensemble_binding.json',binding),('fold_embeddings_manifest.json',final),
            ('progress.json',{'completed':True}),('committed_progress.json',{'committed_rows':3,'binding_sha256':bs})]:
        top[name]=write(source/name,doc)
    monkeypatch.setattr(m,'OLD_MANIFEST_SHA',top['fold_embeddings_manifest.json']['sha256'])
    old=root/'release/stage3_bundle/fold_embeddings/fold_embeddings_manifest.json';write(old,final)
    for folder,key in [('stage4/fold_embeddings','STAGE4_MANIFEST_SHA'),('stage4/release/bundle-v9/fold_embeddings','STAGE4_MANIFEST_SHA'),('stage5/fold_embeddings','STAGE5_MANIFEST_SHA')]:
        p=root/folder;(p).mkdir(parents=True,exist_ok=True);(p/'different.npy').write_bytes(b'live protected data')
        proof=write(p/'fold_embeddings_manifest.json',{'folds':[{'path':'different.npy'}],'mechanical_fingerprints':{'path':'different.npy'}})
        monkeypatch.setattr(m,key,proof['sha256'])
    write(root/'stage5/evaluation/stage5-r6-eval-v2/evaluation-spec.json',{'folds':[],'initialization_checkpoints':[]})
    shards=[];total=0
    for i,(start,stop) in enumerate(((0,2),(2,3))):
        name=f'rows_{start:012d}_{stop:012d}';directory=source/'shards'/name;directory.mkdir(parents=True)
        infos={};files=[]
        for j,leaf in enumerate(sorted(m.LEAVES)):
            size=128+(stop-start)*(533 if leaf=='fingerprints.npy' else 512)
            p=directory/leaf;p.write_bytes(bytes([i*6+j])*size);p.chmod(0o644)
            infos[leaf]={'sha256':m.sha(p),'size_bytes':size};files.append(observation(p));total+=size
        doc={'start':start,'stop':stop,'format':'casmi26-production-catalogue-embeddings-v1','binding_sha256':bs,'files':infos}
        proof=write(directory/'complete.json',doc);files.append(observation(directory/'complete.json',proof))
        shards.append({'name':name,'files':files})
    data={'root':str(source),'shard_directories':2,'array_file_count':12,'array_bytes_stat_only':total,
        'actual_array_payload_sha256_recomputed':False,'read_only_original_assets':True,'top_metadata':top,'shards':shards}
    snap=root/'stage5/preflight/snapshot.json';proof=write(snap,data)
    monkeypatch.setattr(m,'SNAPSHOT',snap);monkeypatch.setattr(m,'SNAPSHOT_SHA',proof['sha256']);monkeypatch.setattr(m,'TOTAL',total)
    class HB:
        def update(self,**values):pass
    obj=m.ShardPreserver(HB(),proc)
    return {'root':root,'source':source,'parent':parent,'proc':proc,'object':obj,'snapshot':data}


def test_real_approved_snapshot_schema_only():
    # Optional private metadata only; the actual snapshot is never shipped in Git.
    supplied=os.getenv('CASMI26_PRIVATE_SHARDS_METADATA_SNAPSHOT')
    if not supplied:
        pytest.skip('Optional private metadata snapshot not supplied')
    snapshot=Path(supplied)
    if not snapshot.is_file():
        pytest.skip('Optional private metadata snapshot file is unavailable')
    original=m.SNAPSHOT
    try:
        m.SNAPSHOT=snapshot
        d,leaves,metadata=m.load_snapshot()
        assert len(leaves)==390 and len(metadata)==65 and sum(r['snapshot']['size_bytes'] for r in leaves)==13084414215
        assert d['actual_array_payload_sha256_recomputed'] is False
    finally:m.SNAPSHOT=original


def test_preflight_is_readonly_and_never_hashes_payload(env,monkeypatch):
    before=sorted(str(p) for p in env['root'].rglob('*'));old=m.H.digest
    def reject(path,*args,**kwargs):
        if str(path).endswith('.npy'):pytest.fail('preflight must not read payload')
        return old(path,*args,**kwargs)
    monkeypatch.setattr(m.H,'digest',reject)
    result,_=m.preflight(proc_root=env['proc'])
    assert result['source_array_payload_SHA_recomputed'] is False and result['source_stat_verified_leaves']==12
    assert before==sorted(str(p) for p in env['root'].rglob('*'))
    assert not (env['parent']/m.PHASE).exists() and not m.control().exists()


def test_all_targets_proof_precedes_first_alias_and_success(env):
    obj=env['object'];old=obj.switch;seen=[]
    def checked(row,proof,index):
        global_proof=m.H.read(obj.target/'all_targets_verified_before_any_alias.json')
        assert len(global_proof['leaves'])==12
        assert len(list(obj.target.rglob('*.verified.json')))==12
        seen.append(index);return old(row,proof,index)
    obj.switch=checked;m.control().mkdir(parents=True)
    result=obj.execute();assert result['status']=='SUCCEEDED' and len(seen)==12
    assert all(p.is_symlink() for p in env['source'].glob('shards/*/*.npy'))
    assert all(not p.is_symlink() for p in env['source'].glob('shards/*/complete.json'))


def test_source_inode_nlink_mode_changes_are_blocked(env):
    _,leaves,_=m.load_snapshot();row=leaves[0];row['source'].chmod(0o600)
    with pytest.raises(RuntimeError,match='mode_stat_or_inode'):m.source_check(row)


def test_metadata_wrong_SHA_refused_before_copy(env):
    p=next(env['source'].glob('shards/*/complete.json'));p.write_text('{}')
    with pytest.raises(RuntimeError,match='metadata_identity|metadata_bytes'):m.preflight(proc_root=env['proc'])
    assert not (env['parent']/m.PHASE).exists()


def test_active_closed_fd_mapping_blocks_preflight(env):
    _,leaves,_=m.load_snapshot();r=leaves[0]['snapshot'];p=env['proc']/'123';(p/'fd').mkdir(parents=True)
    (p/'maps').write_text('1000-2000 r--p 00000000 %x:%x %d /other-alias (deleted)\n'%(os.major(r['device']),os.minor(r['device']),r['inode']))
    with pytest.raises(m.H.Rejected,match='active_FD_or_mmap'):m.preflight(proc_root=env['proc'])


def test_one_bad_source_payload_leaves_all_originals(env):
    p=next(env['source'].glob('shards/*/*.npy'));p.write_bytes(b'Z'*p.stat().st_size)
    # Rebuild stat observation while retaining the approved payload SHA.
    d=env['snapshot']
    for shard in d['shards']:
        for r in shard['files']:
            if r['inode']==p.stat().st_ino:r.update(observation(p))
    desc=write(m.SNAPSHOT,d);m.SNAPSHOT_SHA=desc['sha256']
    m.control().mkdir(parents=True)
    with pytest.raises(RuntimeError,match='source_payload_full_SHA'):env['object'].execute()
    assert all(not p.is_symlink() for p in env['source'].glob('shards/*/*.npy'))
    assert not (env['object'].target/'all_targets_verified_before_any_alias.json').exists()


def test_target_fsync_failure_keeps_all_originals(env,monkeypatch):
    original=m.H.fsdir
    def fail(path):
        p=Path(path)
        if p.parent.name=='shards' and list(p.glob('*.npy')):raise OSError('fixture NFS fsync unsupported')
        return original(path)
    monkeypatch.setattr(m.H,'fsdir',fail);m.control().mkdir(parents=True)
    with pytest.raises(OSError,match='NFS fsync'):env['object'].execute()
    assert all(not p.is_symlink() for p in env['source'].glob('shards/*/*.npy'))


def test_failure_on_second_alias_retains_every_verified_target_and_pending_original(env,monkeypatch):
    _,leaves,_=m.load_snapshot();old=os.replace
    def fail(source,dest):
        if Path(dest)==leaves[1]['source']:raise OSError('fixture second alias failure')
        return old(source,dest)
    monkeypatch.setattr(m.os,'replace',fail);m.control().mkdir(parents=True)
    with pytest.raises(OSError,match='second alias'):env['object'].execute()
    assert leaves[0]['source'].is_symlink() and not leaves[1]['source'].is_symlink()
    assert len(list(env['object'].target.rglob('*.verified.json')))==12
    assert not (m.control()/'completed_receipt_private.json').exists()


def test_status_is_readonly_before_launch(env):
    assert m.status()['status']=='NOT_LAUNCHED' and not m.control().exists()
