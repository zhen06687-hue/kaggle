#!/usr/bin/env python3
"""One-shot preservation of the exact 390 approved historical Stage3 shard leaves.

Uses only SHA-pinned standard-library safety primitives from the frozen vector
v2 operator. All 390 targets and their durable global proof precede any source
symlink replacement. Original complete/top metadata remains untouched. Root
alone launches this independent operator; no science DAG, GPU lock, API or
automatic retry/resume is involved.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

sys.dont_write_bytecode = True
PHASE = 'stage5-legacy-shards-relief-v1'
ROOT = Path('/root/autodl-tmp/casmi26')
SOURCE = ROOT / 'release/fold_embeddings'
PARENT = Path('/autodl-fs/data/casmi26-preserved')
SNAPSHOT = ROOT / 'stage5/preflight/legacy_stage3_shards_metadata_v1_actual.json'
SNAPSHOT_SHA = 'daf975620d44741f4d719bbb6d744c703e51431aed054ad6ec6dd16d764452a1'
SAFETY_SHA = '15f6f1342f9da1ad771f6fbbf75a8cc614fae5b0e8d6d03022030c23e3a3740f'
OLD_MANIFEST_SHA = '2fd6e5a394bf147bea833880afae722c6ad41d3ffcaa7db943951bddbcdbfd60'
BINDING_SHA = '13fca77a1f3aef27ff45aa4ef6c97d9ab33d9fa16f48f60dadb22cc5a53194a1'
ROW_KEYS_SHA = '3267a5cdb5eff0554b10c07d9d740fa73e049713a779f57bab11f5af17408f5f'
CATALOGUE_SHA = '03273644131dfb445f81ca710c26e37139e78a3154af69c167f2391e581ca92e'
STAGE4_MANIFEST_SHA = '89c3c60020547976b2cb4dea81afcea58611a65838389e4f9e96ebaf6a365611'
STAGE5_MANIFEST_SHA = 'dd744565d1bb81913b656037bfd38e02b55411a6f79863e412ae9a0a67756b1e'
SOURCE_DEV, TARGET_DEV, OWNER, SOURCE_MODE = 2304, 80, 0, 0o644
COUNT, SHARDS, ROWS, SHARD_ROWS, TOTAL = 390, 65, 4230315, 65536, 13084414215
RESERVE = 512 * 1024**2
LEAVES = frozenset(['fingerprints.npy', *['fold_' + str(f) + '.npy' for f in range(5)]])
HEX = re.compile(r'[a-f0-9]{64}')
H = None


def need(value, reason):
    if not value: raise RuntimeError(reason)


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def safety(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == SAFETY_SHA, 'exact_frozen_vector_v2_safety_source_required')
    name = '_stage5_legacy_shards_pinned_safety'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def control(): return ROOT / 'stage5/runtime/storage-preservation' / PHASE


def load_snapshot():
    H.no_symlinks(SNAPSHOT)
    raw = SNAPSHOT.read_bytes(); need(hashlib.sha256(raw).hexdigest() == SNAPSHOT_SHA, 'approved_metadata_snapshot_SHA_changed')
    d = json.loads(raw)
    need(d['root'] == str(SOURCE) and d['shard_directories'] == SHARDS and d['array_file_count'] == COUNT
        and d['array_bytes_stat_only'] == TOTAL and d['actual_array_payload_sha256_recomputed'] is False
        and d['read_only_original_assets'] is True, 'snapshot_scope_or_payload_claim_invalid')
    top = d['top_metadata']; need(set(top) == {'ensemble_binding.json', 'fold_embeddings_manifest.json', 'progress.json', 'committed_progress.json'}, 'exact_original_top_metadata_required')
    final, binding = top['fold_embeddings_manifest.json']['document'], top['ensemble_binding.json']['document']
    need(top['fold_embeddings_manifest.json']['sha256'] == OLD_MANIFEST_SHA and canonical(binding) == BINDING_SHA
        and final['binding_sha256'] == BINDING_SHA and final['row_keys_sha256'] == binding['row_keys_sha256'] == ROW_KEYS_SHA
        and final['candidate_db_cv_manifest_sha256'] == binding['candidate_db_cv_manifest_sha256'] == CATALOGUE_SHA
        and final['rows'] == binding['rows'] == ROWS, 'old_final_binding_row_or_catalogue_context_changed')
    need(top['committed_progress.json']['document']['committed_rows'] == ROWS
        and top['committed_progress.json']['document']['binding_sha256'] == BINDING_SHA, 'old_shards_not_fully_committed')
    leaves, metadata, cursor, seen = [], [], 0, set()
    for shard in d['shards']:
        name = shard['name']; match = re.fullmatch(r'rows_([0-9]{12})_([0-9]{12})', name)
        need(match and int(match[1]) == cursor, 'noncontiguous_or_unsafe_shard_name')
        files = {r['name']: r for r in shard['files']}
        need(len(files) == len(shard['files']) == 7 and set(files) == LEAVES | {'complete.json'}, 'unapproved_extra_or_missing_shard_leaf')
        complete = files['complete.json']; commit = complete['metadata']['document']
        start, stop = int(match[1]), int(match[2]); cursor = stop
        need(stop - start == min(SHARD_ROWS, ROWS - start) and commit['start'] == start and commit['stop'] == stop
            and commit['binding_sha256'] == BINDING_SHA and commit['format'] == 'casmi26-production-catalogue-embeddings-v1'
            and set(commit['files']) == LEAVES, 'shard_complete_range_binding_or_files_changed')
        metadata.append((SOURCE / 'shards' / name / 'complete.json', complete['metadata'], complete))
        for leaf in sorted(LEAVES):
            observed, proof = files[leaf], commit['files'][leaf]
            key = (observed['device'], observed['inode'])
            need(observed['regular'] is True and observed['symlink'] is False and observed['device'] == SOURCE_DEV
                and observed['uid'] == OWNER and observed['nlink'] == 1 and key not in seen
                and observed['size_bytes'] == proof['size_bytes'] == 128 + (stop-start) * (533 if leaf == 'fingerprints.npy' else 512)
                and HEX.fullmatch(proof['sha256']) and type(observed['mtime_ns']) is int and type(observed['ctime_ns']) is int,
                'snapshot_leaf_physical_identity_or_size_schema_invalid')
            seen.add(key)
            leaves.append({'relative': 'shards/' + name + '/' + leaf, 'source': SOURCE / 'shards' / name / leaf,
                'sha256': proof['sha256'], 'snapshot': observed})
    need(cursor == ROWS and len(leaves) == COUNT and len(metadata) == SHARDS
        and sum(r['snapshot']['size_bytes'] for r in leaves) == TOTAL, 'exact_390_leaf_total_scope_required')
    return d, leaves, metadata


def small(path, expected):
    H.no_symlinks(path); s = Path(path).stat()
    need(stat.S_ISREG(s.st_mode) and s.st_uid == OWNER and s.st_size == expected['size_bytes'] < 2*1024**2,
        'small_original_metadata_identity_invalid')
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected['sha256'] and json.loads(raw) == expected['document'], 'original_metadata_bytes_or_SHA_changed')
    return H.fact(s)


def metadata_checks(d, metadata):
    for name, expected in d['top_metadata'].items(): small(SOURCE / name, expected)
    for path, expected, observed in metadata:
        current = small(path, expected)
        need(all(current[k] == observed[k] for k in ('device', 'inode', 'uid', 'nlink', 'size_bytes', 'mtime_ns', 'ctime_ns')),
            'original_complete_json_stat_changed')
    for path, expected in [(ROOT / 'release/stage3_bundle/fold_embeddings/fold_embeddings_manifest.json', OLD_MANIFEST_SHA),
            (ROOT / 'stage4/fold_embeddings/fold_embeddings_manifest.json', STAGE4_MANIFEST_SHA),
            (ROOT / 'stage4/release/bundle-v9/fold_embeddings/fold_embeddings_manifest.json', STAGE4_MANIFEST_SHA),
            (ROOT / 'stage5/fold_embeddings/fold_embeddings_manifest.json', STAGE5_MANIFEST_SHA)]:
        H.no_symlinks(path); need(Path(path).stat().st_size < 2*1024**2 and sha(path) == expected, 'old_or_current_small_manifest_changed')


def source_check(row):
    path, expected = row['source'], row['snapshot']; H.no_symlinks(path); s = path.stat(); current = H.fact(s)
    need(stat.S_ISREG(s.st_mode) and current['mode'] == SOURCE_MODE
        and all(current[k] == expected[k] for k in ('device','inode','uid','nlink','size_bytes','mtime_ns','ctime_ns')),
        'approved_single_source_leaf_mode_stat_or_inode_changed')
    return current


def protected_check(leaves):
    keys = {(r['snapshot']['device'], r['snapshot']['inode']) for r in leaves}; count = 0
    for root in [ROOT/'stage4/fold_embeddings', ROOT/'stage4/release/bundle-v9/fold_embeddings', ROOT/'stage5/fold_embeddings']:
        doc = json.loads((root/'fold_embeddings_manifest.json').read_text())
        for row in [*doc['folds'], doc['mechanical_fingerprints']]:
            relative = Path(row['path']); need(not relative.is_absolute() and '..' not in relative.parts, 'unsafe_protected_manifest_path')
            s = (root/relative).stat(); need((s.st_dev,s.st_ino) not in keys, 'old_shard_aliases_current_index'); count += 1
    doc = json.loads((ROOT/'stage5/evaluation/stage5-r6-eval-v2/evaluation-spec.json').read_text())
    paths = [Path(r[k]) for r in doc['folds'] for k in ('retriever_checkpoint','retriever_parent_checkpoint','formula_checkpoint') if r.get(k)]
    paths += [Path(r['checkpoint']) for r in doc.get('initialization_checkpoints', [])]
    for p in paths:
        s=p.stat(); need((s.st_dev,s.st_ino) not in keys, 'old_shard_aliases_current_checkpoint'); count += 1
    return count


def preflight(*, worker=False, proc_root=Path('/proc')):
    d, leaves, metadata = load_snapshot(); metadata_checks(d,metadata)
    H.no_symlinks(SOURCE/'shards'); need(set(p.name for p in (SOURCE/'shards').iterdir()) == {r['name'] for r in d['shards']}, 'unexpected_shard_directory_member')
    for r in d['shards']:
        need(set(p.name for p in (SOURCE/'shards'/r['name']).iterdir()) == LEAVES|{'complete.json'}, 'unexpected_shard_member')
    for row in leaves: source_check(row)
    protected=protected_check(leaves)
    H.scan_proc({(r['snapshot']['device'],r['snapshot']['inode']) for r in leaves},proc_root)
    H.no_symlinks(PARENT)
    s=PARENT.stat(); need(s.st_dev==TARGET_DEV and s.st_uid==OWNER and stat.S_IMODE(s.st_mode)==0o700, 'canonical_private_target_parent_changed')
    H.no_symlinks(PARENT.parent); m=PARENT.parent.stat();need(m.st_dev==TARGET_DEV and m.st_uid==OWNER,'canonical_mount_device_or_owner_changed')
    need(not (PARENT/PHASE).exists() and not (PARENT/PHASE).is_symlink(),'fresh_preservation_target_required')
    if not worker: need(not control().exists(),'existing_phase_requires_explicit_Root_reconciliation')
    free=os.statvfs(PARENT); free=free.f_bavail*free.f_frsize
    need(free>=TOTAL+RESERVE,'insufficient_canonical_preservation_mount_space')
    return {'status':'PREFLIGHT_METADATA_ONLY_PASSED','phase':PHASE,'snapshot_sha256':SNAPSHOT_SHA,
        'helper_sha256':sha(Path(__file__)),'safety_helper_sha256':SAFETY_SHA,
        'source_stat_verified_leaves':len(leaves),'complete_json_full_SHA_verified':len(metadata),
        'source_array_payload_SHA_recomputed':False,'stat_only_expected_array_bytes':TOTAL,
        'current_protected_paths_checked':protected,'target_free_bytes':free,'no_file_or_directory_created':True}, (d,leaves,metadata)


class ShardPreserver:
    def __init__(self, hb, proc_root=Path('/proc')):
        self.hb,self.proc_root,self.target=hb,proc_root,PARENT/PHASE
    def update(self,**v): self.hb.update(**v)
    def event(self,**v): H.journal(control()/'journal.jsonl',v)
    def copy(self,row,index):
        source=row['source']; original=source_check(row); target=self.target/row['relative']
        self.update(stage='source_full_SHA',leaf_index=index,relative=row['relative'],bytes_processed=0)
        need(H.digest(source,lambda n:self.update(bytes_processed=n))==row['sha256'],'source_payload_full_SHA_mismatch')
        source_check(row)
        self.update(stage='copy_target',bytes_processed=0); digest=hashlib.sha256(); total=0
        with source.open('rb') as stream:
            fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'wb') as out:
                for block in iter(lambda:stream.read(8*1024**2),b''):
                    out.write(block);digest.update(block);total+=len(block);self.update(bytes_processed=total)
                out.flush();os.fsync(out.fileno())
            need(H.fact(os.fstat(stream.fileno()))==original,'source_changed_during_stream_copy')
        H.fsdir(target.parent); H.fsdir(target.parent.parent)
        before=H.fact(target.stat())
        need(before['device']==TARGET_DEV and before['uid']==OWNER and before['nlink']==1 and before['mode']==0o600
            and before['size_bytes']==total==original['size_bytes'] and digest.hexdigest()==row['sha256'],'target_stream_or_identity_mismatch')
        self.update(stage='target_full_SHA_readback',bytes_processed=0)
        need(H.digest(target,lambda n:self.update(bytes_processed=n))==row['sha256'] and H.fact(target.stat())==before,'target_full_SHA_or_stat_changed')
        source_check(row)
        proof={'phase':PHASE,'status':'TARGET_DURABLY_PRESERVED_SOURCE_UNCHANGED','relative':row['relative'],
            'sha256':row['sha256'],'source_fact':original,'target_fact':before,'snapshot_sha256':SNAPSHOT_SHA,
            'safety_helper_sha256':SAFETY_SHA,'target_file_and_directory_fsync_passed':True,'full_source_stream_target_SHA_verified':True}
        H.write_exclusive(target.with_name(target.name+'.verified.json'),proof)
        self.event(event='LEAF_TARGET_VERIFIED',leaf_index=index,relative=row['relative'],size_bytes=total)
        return proof
    def switch(self,row,proof,index):
        source=row['source'];target=self.target/row['relative']
        need(H.read(target.with_name(target.name+'.verified.json'))==proof and H.fact(target.stat())==proof['target_fact']
            and H.digest(target)==row['sha256'] and H.fact(target.stat())==proof['target_fact'],'preserved_target_changed_before_alias_switch')
        original=source_check(row)
        need(original==proof['source_fact'] and H.digest(source)==row['sha256'],'source_changed_before_alias_switch')
        H.scan_proc({(original['device'],original['inode'])},self.proc_root)
        need(source_check(row)==original,'source_changed_during_FD_map_barrier')
        link=source.with_name('.'+PHASE+'-'+str(os.getpid())+'-'+str(index));need(not link.exists() and not link.is_symlink(),'old_alias_staging_path_exists')
        self.event(event='ALIAS_SWITCH_INTENT',leaf_index=index,relative=row['relative'])
        os.symlink(str(target),link);need(source_check(row)==original,'source_changed_after_staged_link')
        os.replace(link,source);H.fsdir(source.parent)
        need(source.is_symlink() and source.resolve(strict=True)==target.resolve(strict=True)
            and H.fact(source.stat())==proof['target_fact'] and H.digest(source)==row['sha256'],'atomic_alias_full_readback_failed')
        H.write_exclusive(target.with_name(target.name+'.alias_published.json'),{'phase':PHASE,'relative':row['relative'],
            'sha256':row['sha256'],'full_alias_readback_verified':True,'source_replaced_with_recoverable_symlink':True})
        self.event(event='ALIAS_SWITCH_DURABLY_VERIFIED',leaf_index=index,relative=row['relative'])
    def execute(self):
        observations,(d,leaves,metadata)=preflight(worker=True,proc_root=self.proc_root)
        H.private_dir(self.target,new=True);H.private_dir(self.target/'shards',new=True)
        for row in d['shards']:H.private_dir(self.target/'shards'/row['name'],new=True)
        raw=SNAPSHOT.read_bytes();need(hashlib.sha256(raw).hexdigest()==SNAPSHOT_SHA,'input_snapshot_changed_before_preservation_copy')
        fd=os.open(self.target/'metadata_snapshot_actual.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        H.fsdir(self.target);need(sha(self.target/'metadata_snapshot_actual.json')==SNAPSHOT_SHA,'preserved_raw_snapshot_SHA_mismatch')
        self.event(event='PREFLIGHT_METADATA_ONLY_PASSED',result=observations)
        proofs=[self.copy(row,i) for i,row in enumerate(leaves)]
        metadata_checks(d,metadata)
        for row in leaves: source_check(row)
        H.write_exclusive(self.target/'all_targets_verified_before_any_alias.json',{'phase':PHASE,
            'status':'ALL_390_TARGETS_DURABLY_PRESERVED_NO_SOURCE_ALIAS_CHANGED','snapshot_sha256':SNAPSHOT_SHA,
            'helper_sha256':sha(Path(__file__)),'safety_helper_sha256':SAFETY_SHA,'unique_bytes':TOTAL,'leaves':proofs})
        self.event(event='ALL_TARGETS_DURABLE_BEFORE_FIRST_ALIAS',leaves=len(leaves),unique_bytes=TOTAL)
        H.scan_proc({(r['snapshot']['device'],r['snapshot']['inode']) for r in leaves},self.proc_root)
        for i,(row,proof) in enumerate(zip(leaves,proofs)):
            self.update(stage='atomic_alias_switch',leaf_index=i,relative=row['relative'])
            self.switch(row,proof,i);self.update(aliases_replaced_count=i+1)
            if (i+1)%6==0: metadata_checks(d,metadata)
        metadata_checks(d,metadata)
        result={'phase':PHASE,'status':'SUCCEEDED','unique_preserved_bytes':TOTAL,'aliases_replaced':len(leaves),
            'source_complete_json_count_unchanged':len(metadata),'source_top_metadata_SHA_unchanged':True,
            'all_targets_durable_before_any_alias':True,'snapshot_sha256':SNAPSHOT_SHA,'helper_sha256':sha(Path(__file__)),
            'safety_helper_sha256':SAFETY_SHA,'all_alias_full_SHA_readbacks_verified':True,
            'current_models_optimizers_active_caches_science_DAG_GPU_lock_untouched':True,
            'old_builder_future_resume_requires_regular_leaf_restoration':True,'finished_at_utc':H.utc()}
        H.write_exclusive(self.target/'completed_receipt_private.json',result)
        H.write_exclusive(control()/'completed_receipt_private.json',result)
        self.event(event='PRESERVATION_COMPLETED',leaves=len(leaves),unique_bytes=TOTAL)
        return result


def status():
    p=control()
    if not p.exists():return {'phase':PHASE,'status':'NOT_LAUNCHED'}
    f=p/'status.json'
    if not f.is_file():return {'phase':PHASE,'status':'INTENT_PENDING_OR_ROOT_RECONCILIATION_REQUIRED'}
    need(not f.is_symlink(),'status_symlink_refused');v=json.loads(f.read_text())
    if v.get('status')=='RUNNING':
        intent=json.loads((p/'intent.json').read_text())
        try:
            args=Path('/proc',str(v['pid']),'cmdline').read_bytes().split(b'\0')
            alive=os.fsencode(intent['helper']) in args and b'run' in args and intent['helper_sha256'].encode() in args
        except (FileNotFoundError,ProcessLookupError):alive=False
        except OSError:alive=None
        v={**v,'observed_worker_alive':alive}
        if alive is not True:v.update(last_durable_status='RUNNING',status='INTERRUPTED_OR_UNVERIFIED_ROOT_RECONCILIATION_REQUIRED')
    return v


def launch(helper_sha,safety_path):
    need(sha(Path(__file__))==helper_sha,'executing_shards_helper_SHA_changed')
    preflight()
    parent=control().parent;H.private_dir(parent)
    fd=os.open(parent/(PHASE+'.launch.lock'),os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);need(not control().exists(),'one_shot_phase_cannot_retry_or_resume')
        H.private_dir(control(),new=True)
        H.write_exclusive(control()/'intent.json',{'phase':PHASE,'helper':str(Path(__file__).resolve()),'helper_sha256':helper_sha,
            'safety_helper':str(Path(safety_path).resolve()),'safety_helper_sha256':SAFETY_SHA,'snapshot_sha256':SNAPSHOT_SHA,
            'created_at_utc':H.utc(),'automatic_retry_or_resume':False})
        with (control()/'worker.log').open('xb') as log:
            os.chmod(log.name,0o600)
            proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'run','--helper-sha256',helper_sha,
                '--safety-helper',str(Path(safety_path).resolve())],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,env={**H.clean_environment(),'PYTHONDONTWRITEBYTECODE':'1'})
        H.write_exclusive(control()/'launch_receipt.json',{'phase':PHASE,'pid':proc.pid,'status':'DETACHED_WORKER_LAUNCHED_NOT_PRESERVATION_SUCCESS'})
        return {'phase':PHASE,'status':'DETACHED_WORKER_LAUNCHED','pid':proc.pid}
    finally:os.close(fd)


def run_worker(helper_sha):
    need(sha(Path(__file__))==helper_sha,'executing_shards_helper_SHA_changed')
    intent=H.read(control()/'intent.json');need(intent['phase']==PHASE and intent['helper_sha256']==helper_sha
        and intent['safety_helper_sha256']==SAFETY_SHA and intent['snapshot_sha256']==SNAPSHOT_SHA,'explicit_one_shot_intent_changed')
    fd=os.open(control()/'operation.lock',os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600);started=False
    hb=H.Heartbeat(control()/'status.json');hb.update(phase=PHASE,aliases_replaced_count=0)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);need(not (control()/'worker_started.json').exists(),'one_shot_worker_cannot_resume')
        H.write_exclusive(control()/'worker_started.json',{'phase':PHASE,'pid':os.getpid(),'helper_sha256':helper_sha});started=True
        hb.start();result=ShardPreserver(hb).execute();hb.finish(status='SUCCEEDED',result=result,finished_at_utc=H.utc());return 0
    except Exception as exc:
        if not started:return 1
        try:hb.finish(status='FAILED_ROOT_RECONCILIATION_REQUIRED',error_class=type(exc).__name__,reason=str(exc),automatic_retry_or_resume=False)
        except Exception:pass
        try:H.journal(control()/'journal.jsonl',{'event':'FAILED_ROOT_RECONCILIATION_REQUIRED','error_class':type(exc).__name__,'reason':str(exc)})
        except Exception:pass
        return 1
    finally:os.close(fd)


def main(argv=None):
    global H
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('preflight','launch','run','status'))
    p.add_argument('--helper-sha256');p.add_argument('--safety-helper',type=Path);a=p.parse_args(argv);os.umask(0o077)
    if a.mode=='status':print(json.dumps(status(),sort_keys=True));return 0
    need(a.safety_helper is not None,'explicit_pinned_safety_helper_path_required');H=safety(a.safety_helper)
    if a.mode=='preflight':value,_=preflight();print(json.dumps(value,sort_keys=True));return 0
    need(HEX.fullmatch(a.helper_sha256 or ''),'exact_shards_helper_SHA_required')
    if a.mode=='run':return run_worker(a.helper_sha256)
    print(json.dumps(launch(a.helper_sha256,a.safety_helper),sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
