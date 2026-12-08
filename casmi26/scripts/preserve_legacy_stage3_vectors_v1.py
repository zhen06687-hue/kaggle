#!/usr/bin/env python3
"""One-shot private preservation of ONLY the two approved old Stage3 vectors.

Root alone launches this standalone file. No scientific DAG/plan/source change,
GPU lock, API, cache cleanup, checkpoint move, or automatic retry is present.
Both target copies and their durable proof precede any source alias replacement.
Interrupted/failed intents require explicit Root reconciliation.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
PHASE = 'stage5-legacy-vector-relief-v1'
ROOT = Path('/root/autodl-tmp/casmi26')
PRESERVED_PARENT = Path('/root/autodl-fs/casmi26-preserved')
SOURCE_DEV, TARGET_DEV, OWNER = 2304, 80, 0
SIZE = 2165921408
MANIFEST_SHA = '2fd6e5a394bf147bea833880afae722c6ad41d3ffcaa7db943951bddbcdbfd60'
FOLDS = {
 3: {'inode': 21497121231, 'sha256': '75c185858997cabe14814e344cf6dea4bbef2e8bc790f9d56fc00a82f43b43df'},
 4: {'inode': 22576334519, 'sha256': '7b55d0f4f24b2524e50cbdced27075133746f8ac84ce82a0448e42921efe1e32'},
}
RESERVE = 512 * 1024**2
CHUNK = 8 * 1024**2


class Rejected(RuntimeError): pass


def need(value, reason):
    if not value: raise Rejected(reason)


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def fact(s):
    return {'device': s.st_dev, 'inode': s.st_ino, 'size_bytes': s.st_size,
        'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns, 'nlink': s.st_nlink,
        'uid': s.st_uid, 'mode': stat.S_IMODE(s.st_mode)}


def no_symlinks(path):
    path = Path(path)
    need(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink_in_approved_physical_path')


def fsdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try: os.fsync(fd)
    finally: os.close(fd)


def private_dir(path, *, new=False):
    path = Path(path); no_symlinks(path)
    path.mkdir(mode=0o700, parents=False, exist_ok=not new)
    s = path.stat()
    need(s.st_uid == OWNER and stat.S_IMODE(s.st_mode) == 0o700, 'private_0700_owned_directory_required')
    fsdir(path); fsdir(path.parent)


def write_exclusive(path, value):
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    fsdir(path.parent)


def atomic_status(path, value):
    path = Path(path); need(not path.is_symlink(), 'status_symlink_refused')
    pending = path.with_name(path.name + '.pending-' + str(os.getpid()) + '-' + str(threading.get_ident()))
    write_exclusive(pending, value)
    os.replace(pending, path); fsdir(path.parent)


def journal(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a') as stream:
        json.dump({'utc': utc(), **value}, stream, sort_keys=True, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    fsdir(Path(path).parent)


def read(path):
    path = Path(path); need(path.is_file() and not path.is_symlink(), 'regular_private_JSON_required')
    return json.loads(path.read_text())


def digest(path, progress=None):
    h, count = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            h.update(block); count += len(block)
            if progress: progress(count)
    return h.hexdigest()


def scan_proc(entities, proc_root=Path('/proc')):
    """Physical dev/inode matching includes closed-FD mmap and deleted aliases."""
    entities = set(entities); matches, denied, errors = [], [], []
    for proc in Path(proc_root).iterdir():
        if not proc.name.isdigit(): continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    s = fd.stat()
                    if (s.st_dev, s.st_ino) in entities:
                        matches.append({'pid': int(proc.name), 'kind': 'fd', 'device': s.st_dev, 'inode': s.st_ino})
                except (FileNotFoundError, ProcessLookupError): pass
                except PermissionError: denied.append(int(proc.name))
                except OSError as exc: errors.append({'pid': int(proc.name), 'kind': 'fd', 'errno': exc.errno})
        except (FileNotFoundError, ProcessLookupError): pass
        except PermissionError: denied.append(int(proc.name))
        except OSError as exc: errors.append({'pid': int(proc.name), 'kind': 'fd_dir', 'errno': exc.errno})
        try:
            content = (proc / 'maps').read_text()
            for line in content.splitlines():
                fields = line.split(None, 5)
                need(len(fields) >= 5, 'unparseable_proc_maps_record')
                major, minor = fields[3].split(':')
                key = (os.makedev(int(major, 16), int(minor, 16)), int(fields[4]))
                if key in entities:
                    matches.append({'pid': int(proc.name), 'kind': 'mmap', 'device': key[0], 'inode': key[1]})
        except (FileNotFoundError, ProcessLookupError): pass
        except PermissionError: denied.append(int(proc.name))
        except OSError as exc: errors.append({'pid': int(proc.name), 'kind': 'maps', 'errno': exc.errno})
    need(not matches and not denied and not errors, 'active_FD_or_mmap_or_incomplete_proc_visibility')
    return {'matching_open_files_and_maps': [], 'permission_denied': 0, 'other_scan_errors': 0}


class Heartbeat:
    def __init__(self, path):
        self.path, self.mutex, self.stop = Path(path), threading.Lock(), threading.Event()
        self.value = {'phase': PHASE, 'status': 'RUNNING', 'pid': os.getpid(), 'started_at_utc': utc(),
            'scientific_jobs_or_GPU_lock_touched': False, 'aliases_replaced': []}
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
    def update(self, **values):
        with self.mutex:
            if self.error: raise Rejected('durable_heartbeat_failed') from self.error
            self.value.update(values)
    def write(self):
        with self.mutex:
            atomic_status(self.path, {**self.value, 'heartbeat_at_utc': utc()})
    def loop(self):
        while not self.stop.wait(2):
            try: self.write()
            except Exception as exc:
                self.error = exc; return
    def start(self):
        self.write(); self.thread.start()
    def finish(self, **values):
        self.stop.set(); self.thread.join(timeout=5)
        self.update(**values); self.write()


class Preserver:
    def __init__(self, root=ROOT, target_parent=PRESERVED_PARENT, proc_root=Path('/proc')):
        self.root, self.target_parent, self.proc_root = Path(root), Path(target_parent), Path(proc_root)
        self.control = self.root / 'stage5/runtime/storage-preservation' / PHASE
        self.target = self.target_parent / PHASE
        self.roots = [self.root / 'release/fold_embeddings', self.root / 'release/stage3_bundle/fold_embeddings']
        self.hb = None
    def event(self, **value): journal(self.control / 'journal.jsonl', value)
    def update(self, **value):
        if self.hb: self.hb.update(**value)
    def check_manifests(self):
        result = []
        for root in self.roots:
            path = root / 'fold_embeddings_manifest.json'; no_symlinks(path)
            data = path.read_bytes()
            need(hashlib.sha256(data).hexdigest() == MANIFEST_SHA, 'original_manifest_SHA_mismatch')
            doc = json.loads(data)
            for fold, info in FOLDS.items():
                rows = [r for r in doc['folds'] if r['fold'] == fold]
                need(len(rows) == 1 and rows[0]['path'] == f'fold_{fold}/embeddings.npy'
                    and rows[0]['sha256'] == info['sha256'], 'manifest_fold_or_SHA_not_approved')
            result.append({'path': str(path), 'sha256': MANIFEST_SHA, 'size_bytes': len(data)})
        return result
    def aliases(self, fold): return [root / f'fold_{fold}/embeddings.npy' for root in self.roots]
    def source_facts(self):
        result = {}
        for fold, expected in FOLDS.items():
            need(fold in (3, 4), 'only_two_explicit_folds_permitted')
            aliases = self.aliases(fold)
            for path in aliases:
                no_symlinks(path); s = path.stat()
                need(stat.S_ISREG(s.st_mode) and s.st_uid == OWNER and s.st_dev == SOURCE_DEV
                    and s.st_ino == expected['inode'] and s.st_size == SIZE and s.st_nlink == 2,
                    'approved_source_inode_uid_device_size_or_nlink_changed')
            need(fact(aliases[0].stat()) == fact(aliases[1].stat()), 'two_aliases_are_not_one_stable_entity')
            result[fold] = fact(aliases[0].stat())
        return result
    def check_protected(self, sources):
        protected = []
        for root in (self.root / 'stage4/fold_embeddings', self.root / 'stage4/release/bundle-v9/fold_embeddings',
                self.root / 'stage5/fold_embeddings'):
            doc = read(root / 'fold_embeddings_manifest.json')
            for row in [*doc['folds'], doc['mechanical_fingerprints']]:
                relative = Path(row['path']); need(not relative.is_absolute() and '..' not in relative.parts, 'unsafe_active_manifest_path')
                protected.append(root / relative)
        evaluation = read(self.root / 'stage5/evaluation/stage5-r6-eval-v2/evaluation-spec.json')
        for row in evaluation['folds']:
            for key in ('retriever_checkpoint', 'retriever_parent_checkpoint', 'formula_checkpoint'):
                if row.get(key): protected.append(Path(row[key]))
        protected += [Path(r['checkpoint']) for r in evaluation.get('initialization_checkpoints', [])]
        keys = {(r['device'], r['inode']) for r in sources.values()}
        for path in protected:
            s = path.stat(); need((s.st_dev, s.st_ino) not in keys, 'approved_legacy_entity_aliases_current_scientific_input')
        return {'protected_actual_index_and_checkpoint_paths_checked': len(protected), 'source_inodes_distinct': True}
    def unchanged(self, facts):
        for fold, expected in facts.items():
            for p in self.aliases(fold): need(fact(p.stat()) == expected, 'source_changed_while_preserving')
        self.check_manifests()
    def copy_verified(self, fold, expected, manifests):
        directory = self.target / f'fold_{fold}'; private_dir(directory, new=True)
        target, source = directory / 'embeddings.npy', self.aliases(fold)[0]
        self.update(stage='source_full_SHA', fold=fold, bytes_processed=0)
        need(digest(source, lambda n: self.update(bytes_processed=n)) == FOLDS[fold]['sha256'], 'source_full_SHA_mismatch')
        for alias in self.aliases(fold): need(fact(alias.stat()) == expected, 'source_changed_during_pre_copy_SHA')
        self.update(stage='copy_to_preservation', fold=fold, bytes_processed=0)
        h, total = hashlib.sha256(), 0
        with source.open('rb') as stream:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as output:
                while True:
                    block = stream.read(CHUNK)
                    if not block: break
                    output.write(block); h.update(block); total += len(block); self.update(bytes_processed=total)
                output.flush(); os.fsync(output.fileno())
            need(fact(os.fstat(stream.fileno())) == expected, 'source_changed_during_copy')
        fsdir(directory); fsdir(self.target)
        ts = target.stat()
        need(ts.st_dev == TARGET_DEV and ts.st_uid == OWNER and ts.st_nlink == 1
            and stat.S_IMODE(ts.st_mode) == 0o600 and total == SIZE and ts.st_size == SIZE
            and h.hexdigest() == FOLDS[fold]['sha256'], 'target_copy_identity_size_or_stream_SHA_mismatch')
        target_before = fact(ts)
        self.update(stage='target_full_SHA_readback', fold=fold, bytes_processed=0)
        need(digest(target, lambda n: self.update(bytes_processed=n)) == FOLDS[fold]['sha256']
            and fact(target.stat()) == target_before, 'target_full_SHA_or_stability_failed')
        for alias in self.aliases(fold): need(fact(alias.stat()) == expected, 'source_changed_before_durable_preservation_proof')
        self.check_manifests()
        proof = {'phase': PHASE, 'fold': fold, 'status': 'TARGET_FULLY_PRESERVED_SOURCE_ALIASES_NOT_YET_CHANGED',
            'source_fact': expected, 'source_aliases': [str(p) for p in self.aliases(fold)],
            'target': str(target), 'target_fact': target_before, 'sha256': FOLDS[fold]['sha256'], 'size_bytes': SIZE,
            'source_stream_and_target_full_SHA_verified': True, 'target_file_and_directories_fsynced': True,
            'original_manifests': manifests}
        write_exclusive(directory / 'verified_preservation_private.json', proof)
        self.event(event='FOLD_TARGET_DURABLY_VERIFIED', fold=fold, target=str(target), sha256=proof['sha256'])
        return proof
    def switch_alias(self, fold, index, source_fact, target):
        proof = read(self.target / f'fold_{fold}/verified_preservation_private.json')
        target_fact = fact(target.stat())
        need(proof.get('status') == 'TARGET_FULLY_PRESERVED_SOURCE_ALIASES_NOT_YET_CHANGED'
            and proof.get('sha256') == FOLDS[fold]['sha256'] and proof.get('target_fact') == target_fact
            and digest(target) == FOLDS[fold]['sha256'] and fact(target.stat()) == target_fact,
            'durably_preserved_target_changed_before_alias_switch')
        path = self.aliases(fold)[index]; no_symlinks(path); s = path.stat()
        need(s.st_dev == source_fact['device'] and s.st_ino == source_fact['inode'] and s.st_uid == OWNER
            and s.st_size == SIZE and s.st_mtime_ns == source_fact['mtime_ns'] and s.st_nlink == 2 - index
            and stat.S_IMODE(s.st_mode) == source_fact['mode'],
            'source_changed_or_unexpected_remaining_link_count')
        if index == 0: need(s.st_ctime_ns == source_fact['ctime_ns'], 'source_ctime_changed_before_first_alias_switch')
        need(digest(path) == FOLDS[fold]['sha256'], 'remaining_original_alias_SHA_changed')
        scan_proc({(source_fact['device'], source_fact['inode'])}, self.proc_root)
        need(fact(path.stat()) == fact(s), 'source_changed_during_pre_switch_validation')
        self.check_manifests()
        link = path.with_name('.' + PHASE + '-' + str(os.getpid()) + '-' + str(index))
        need(not link.exists() and not link.is_symlink(), 'preexisting_alias_staging_path_refused')
        self.event(event='ALIAS_SWITCH_INTENT', fold=fold, alias_index=index, alias=str(path), target=str(target))
        os.symlink(str(target), link)
        need(fact(path.stat()) == fact(s), 'source_changed_after_staged_symlink')
        os.replace(link, path); fsdir(path.parent)
        need(path.is_symlink() and path.resolve(strict=True) == target.resolve(strict=True)
            and path.stat().st_size == SIZE and digest(path) == FOLDS[fold]['sha256'], 'published_alias_full_readback_failed')
        if index == 0:
            remaining = self.aliases(fold)[1].stat()
            need(remaining.st_ino == source_fact['inode'] and remaining.st_dev == source_fact['device']
                and remaining.st_nlink == 1, 'remaining_original_link_not_exactly_one')
        self.check_manifests()
        receipt = {'phase': PHASE, 'fold': fold, 'alias_index': index, 'alias': str(path), 'target': str(target),
            'sha256': FOLDS[fold]['sha256'], 'full_alias_readback_verified': True, 'original_manifest_SHA_unchanged': True}
        write_exclusive(self.target / f'fold_{fold}' / f'alias_{index}_published_private.json', receipt)
        self.event(event='ALIAS_SWITCH_DURABLY_VERIFIED', **{k: receipt[k] for k in ('fold', 'alias_index', 'alias')})
        return receipt
    def execute(self):
        no_symlinks(self.target_parent.parent)
        need(self.target_parent.parent.stat().st_dev == TARGET_DEV and self.target_parent.parent.stat().st_uid == OWNER,
            'approved_separate_preservation_mount_device_or_uid_changed')
        private_dir(self.target_parent)
        free = os.statvfs(self.target_parent); need(free.f_bavail * free.f_frsize >= SIZE * 2 + RESERVE, 'insufficient_preservation_mount_capacity')
        private_dir(self.target, new=True)
        manifests, facts = self.check_manifests(), self.source_facts()
        protected = self.check_protected(facts)
        scan_proc({(r['device'], r['inode']) for r in facts.values()}, self.proc_root)
        self.event(event='EXACT_TWO_SOURCE_ENTITIES_PREFLIGHT_VERIFIED', manifests=manifests, facts=facts, protection=protected)
        proofs = [self.copy_verified(f, facts[f], manifests) for f in (3, 4)]
        self.unchanged(facts)
        write_exclusive(self.target / 'both_targets_verified_before_any_alias.json', {'phase': PHASE,
            'status': 'BOTH_TARGETS_DURABLY_PRESERVED_NO_SOURCE_ALIAS_CHANGED', 'folds': proofs,
            'original_manifests': manifests, 'approved_unique_bytes': SIZE * 2})
        self.event(event='BOTH_TARGETS_DURABLY_VERIFIED_BEFORE_ANY_ALIAS')
        scan_proc({(r['device'], r['inode']) for r in facts.values()}, self.proc_root)
        published = []
        for fold in (3, 4):
            for index in (0, 1):
                self.update(stage='atomic_alias_switch', fold=fold, alias_index=index)
                published.append(self.switch_alias(fold, index, facts[fold], self.target / f'fold_{fold}/embeddings.npy'))
                self.update(aliases_replaced=[r['alias'] for r in published])
        self.check_manifests()
        result = {'phase': PHASE, 'status': 'SUCCEEDED', 'folds': [3, 4], 'unique_preserved_bytes': SIZE * 2,
            'all_four_alias_full_SHA_readbacks_verified': True, 'original_manifest_SHA_unchanged': True,
            'both_targets_durable_before_any_alias_switch': True, 'aliases': published,
            'target_device': TARGET_DEV, 'source_device': SOURCE_DEV, 'finished_at_utc': utc(),
            'current_models_optimizers_active_caches_scientific_source_plan_DAG_and_GPU_lock_untouched': True,
            'historical_strict_Stage3_rerun_requires_regular_file_and_hardlink_restoration': True}
        write_exclusive(self.target / 'completed_receipt_private.json', result)
        write_exclusive(self.control / 'completed_receipt_private.json', result)
        self.event(event='PRESERVATION_COMPLETED', unique_preserved_bytes=SIZE * 2)
        return result


def control_paths():
    parent = ROOT / 'stage5/runtime/storage-preservation'
    return parent, parent / PHASE


def clean_environment():
    pattern = re.compile(r'^(?:KAGGLE|GH_|GITHUB|AUTODL|SSH_|AWS_|AZURE_|OPENAI_|GIT_(?:ASKPASS|CONFIG|HTTP|SSH))|TOKEN|PASSWORD|PASSWD|SECRET|API_KEY|AUTHORIZATION|CREDENTIAL|NETRC', re.I)
    return {k: v for k, v in os.environ.items() if not pattern.search(k)
        and not re.match(r'^[A-Za-z][A-Za-z0-9+.-]*://[^/\s]*@', v)}


def status():
    _, control = control_paths()
    if not control.exists(): return {'phase': PHASE, 'status': 'NOT_LAUNCHED'}
    state = read(control / 'status.json') if (control / 'status.json').is_file() else {'phase': PHASE, 'status': 'INTENT_PENDING_OR_RECONCILIATION_REQUIRED'}
    if state.get('status') == 'RUNNING':
        intent = read(control / 'intent.json')
        try:
            arguments = Path('/proc', str(state.get('pid')), 'cmdline').read_bytes().split(b'\0')
            alive = os.fsencode(intent['helper']) in arguments and b'run' in arguments and intent['helper_sha256'].encode() in arguments
        except (FileNotFoundError, ProcessLookupError): alive = False
        except (PermissionError, OSError): alive = None
        state = {**state, 'observed_worker_alive': alive}
        if alive is not True:
            state.update(last_durable_status='RUNNING', status='INTERRUPTED_OR_UNVERIFIED_ROOT_RECONCILIATION_REQUIRED')
    return state


def launch(helper_sha):
    helper = Path(__file__).resolve(); need(digest(helper) == helper_sha, 'executing_helper_SHA_mismatch')
    parent, control = control_paths()
    no_symlinks(parent)
    private_dir(parent)
    lock = os.open(parent / (PHASE + '.launch.lock'), os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if control.exists():
            result = status()
            need(result.get('status') == 'SUCCEEDED', 'existing_phase_cannot_retry_or_resume_Root_reconciliation_required')
            return result
        private_dir(control, new=True)
        write_exclusive(control / 'intent.json', {'phase': PHASE, 'helper_sha256': helper_sha,
            'helper': str(helper), 'created_at_utc': utc(), 'approved_folds': [3, 4], 'automatic_retry_or_resume': False})
        with (control / 'worker.log').open('xb') as output:
            os.chmod(output.name, 0o600)
            process = subprocess.Popen([sys.executable, '-B', str(helper), 'run', '--helper-sha256', helper_sha],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                env={**clean_environment(), 'PYTHONDONTWRITEBYTECODE': '1'})
        write_exclusive(control / 'launch_receipt.json', {'phase': PHASE, 'pid': process.pid,
            'helper_sha256': helper_sha, 'status': 'DETACHED_WORKER_LAUNCHED_NOT_PRESERVATION_SUCCESS'})
        return {'phase': PHASE, 'status': 'DETACHED_WORKER_LAUNCHED', 'pid': process.pid}
    finally: os.close(lock)


def run_worker(helper_sha):
    need(digest(Path(__file__)) == helper_sha, 'executing_helper_SHA_mismatch')
    _, control = control_paths(); no_symlinks(control)
    intent = read(control / 'intent.json')
    need(intent['helper_sha256'] == helper_sha and intent['phase'] == PHASE, 'one_shot_intent_changed')
    fd = os.open(control / 'operation.lock', os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    hb = Heartbeat(control / 'status.json')
    started = False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not (control / 'worker_started.json').exists(), 'one_shot_worker_cannot_retry_or_resume')
        write_exclusive(control / 'worker_started.json', {'pid': os.getpid(), 'helper_sha256': helper_sha, 'phase': PHASE})
        started = True
        hb.start(); preserver = Preserver(); preserver.hb = hb
        result = preserver.execute(); hb.finish(status='SUCCEEDED', finished_at_utc=utc(), result=result)
        return 0
    except Exception as exc:
        if not started: return 1
        try:
            hb.finish(status='FAILED_ROOT_RECONCILIATION_REQUIRED', error_class=type(exc).__name__,
                reason=str(exc), finished_at_utc=utc(), automatic_retry_or_resume=False)
        except Exception: pass
        try: journal(control / 'journal.jsonl', {'event': 'FAILED_ROOT_RECONCILIATION_REQUIRED', 'error_class': type(exc).__name__, 'reason': str(exc)})
        except Exception: pass
        return 1
    finally: os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch', 'run', 'status'))
    parser.add_argument('--helper-sha256')
    args = parser.parse_args(argv); os.umask(0o077)
    if args.mode == 'status':
        print(json.dumps(status(), sort_keys=True)); return 0
    need(re.fullmatch(r'[a-f0-9]{64}', args.helper_sha256 or ''), 'exact_helper_SHA_required')
    if args.mode == 'run': return run_worker(args.helper_sha256)
    print(json.dumps(launch(args.helper_sha256), sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
