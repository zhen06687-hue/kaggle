#!/usr/bin/env python3
"""Low-disk, private Kaggle asset publisher with one owned transit leaf at a time.

No import authenticates or contacts a service. Root supplies a downloader(asset,
local_destination) callback; neither Kaggle credentials nor upload tokens are
passed to it. The official SDK's blob/session types and resumable uploader are
used, then its native files/directories request publishes existing tokens. No
whole-directory copy, 19GB archive, public Dataset, old-version deletion or
blind retry of an ambiguous publication is supported.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import base64
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import time
from urllib.parse import urlsplit

FORMAT = 'casmi26-stage4-stream-publisher-v1'
DEFAULT_REF = 'zgs6666/casmi26-stage4-private-gpu-assets'
DEFAULT_WORK = Path('/workspace/private-autodl/kaggle-finish-stage4-publish')
SHA = re.compile(r'[0-9a-f]{64}')
SESSION_MAX_AGE = 6 * 24 * 3600
PUBLICATION_STATUSES = frozenset(('PUBLICATION_STARTED', 'PUBLICATION_ACCEPTED',
    'PUBLICATION_AMBIGUOUS', 'DATASET_READY_INVENTORY_VERIFIED'))


class PublishError(RuntimeError):
    """Fixed, credential-free categories only."""


class _NoForwardedAuth:
    """Override requests' optional netrc auth while retaining proxy/CA settings."""
    def __call__(self, request):
        request.headers.pop('Authorization', None)
        return request


def require(condition, category):
    if not condition:
        raise PublishError(category)


def now():
    return datetime.now(timezone.utc).isoformat()


def silent_call(function, *args, **kwargs):
    with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
        return function(*args, **kwargs)


def quiet_sdk_logging():
    prefixes = ('kaggle', 'kagglesdk', 'urllib3', 'requests')
    names = set(prefixes) | {name for name in logging.Logger.manager.loggerDict
        if any(name == prefix or name.startswith(prefix+'.') for prefix in prefixes)}
    for name in names:logging.getLogger(name).setLevel(logging.WARNING)


def gcs_session_url(value):
    require(isinstance(value, str), 'invalid_signed_upload_session')
    parsed = urlsplit(value)
    try:port = parsed.port
    except ValueError:raise PublishError('invalid_signed_upload_session') from None
    require(parsed.scheme == 'https' and parsed.hostname == 'storage.googleapis.com'
        and port in (None, 443) and parsed.username is None and parsed.password is None
        and not parsed.fragment, 'invalid_signed_upload_session')
    return value


@contextmanager
def secure_sdk_upload_sessions(expected_url):
    """Constrain the official SDK's fresh requests Sessions during body PUTs.

    SDK 2.2.5 otherwise permits redirects and netrc auth in upload_complete and
    _resume_upload. Only this synchronous upload operation is wrapped; proxy/CA
    settings remain available, and the SDK continues handling chunks/resume.
    """
    import requests
    gcs_session_url(expected_url)
    original_factory = requests.Session
    def factory(*args, **kwargs):
        session = original_factory(*args, **kwargs)
        session.auth = _NoForwardedAuth()
        session.headers.pop('Authorization', None)
        original_request = session.request
        def request(method, url, **options):
            require(url == expected_url and str(method).upper() == 'PUT', 'sdk_upload_request_outside_signed_session')
            gcs_session_url(url)
            require(not options.get('auth'), 'sdk_upload_explicit_auth_forbidden')
            options['allow_redirects'] = False
            options.setdefault('timeout', (15, 180))
            return original_request(method, url, **options)
        session.request = request
        return session
    requests.Session = factory
    try:yield
    finally:requests.Session = original_factory


def positive_id(value):
    if isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*', value):
        value = int(value)
    require(type(value) is int and value > 0, 'positive_native_id_required')
    return value


def canonical_ref(value, url=None):
    value = '' if value is None else value
    require(isinstance(value, str), 'dataset_identity_invalid')
    if value.startswith('/datasets/'):
        value = value[len('/datasets/'):]
    if url:
        parsed = urlsplit(url)
        require(parsed.scheme == 'https' and parsed.hostname in ('www.kaggle.com', 'kaggle.com')
            and parsed.username is None and parsed.password is None and not parsed.query and not parsed.fragment,
            'dataset_identity_invalid')
        match = re.fullmatch(r'/datasets/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)', parsed.path)
        require(match is not None, 'dataset_identity_invalid')
        from_url = '/'.join(match.groups())
        require(not value or value == from_url, 'dataset_identity_conflict')
        value = value or from_url
    require(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', value) is not None
        and all(part not in ('.', '..') for part in value.split('/')), 'dataset_identity_invalid')
    return value


def asset_path(value):
    require(isinstance(value, str) and value and '\\' not in value, 'unsafe_asset_path')
    path = PurePosixPath(value)
    require(not path.is_absolute() and str(path) == value
        and all(part not in ('.', '..') and re.fullmatch(r'[A-Za-z0-9_.-]{1,200}', part) for part in path.parts),
        'unsafe_asset_path')
    return value


def private_dir(path):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'unsafe_private_directory')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'symlink_private_directory')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.stat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid(), 'unowned_private_directory')
    path.chmod(0o700)
    return path


def regular(path, *, owner_only=False):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'unsafe_local_path')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'symlink_local_file')
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), 'regular_local_file_required')
    if owner_only:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, 'owner_only_local_file_required')
    return path


def entity(path):
    info = regular(path, owner_only=True).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def digests(path):
    before = entity(path)
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block); md5.update(block)
    require(before == entity(path), 'local_asset_changed_during_hash')
    return {'sha256': sha.hexdigest(), 'md5_base64': base64.b64encode(md5.digest()).decode(),
        'size_bytes': before[2], 'entity': before}


def write_json(path, value):
    path = Path(path);private_dir(path.parent)
    require(not path.is_symlink(), 'symlink_state_file')
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temporary, path)
        folder = os.open(path.parent, os.O_RDONLY)
        try:os.fsync(folder)
        finally:os.close(folder)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def read_json(path):
    path = regular(path, owner_only=True)
    require(path.stat().st_size <= 32 * 1024 * 1024, 'journal_size_limit')
    return json.loads(path.read_text())


def normalize_manifest(raw):
    require(isinstance(raw, dict), 'upload_inventory_required')
    ref = canonical_ref(raw.get('dataset_ref', DEFAULT_REF))
    owner, slug = ref.split('/')
    require(re.fullmatch(r'[A-Za-z0-9_.-]+', owner) is not None
        and re.fullmatch(r'casmi26-stage4-[a-z0-9-]+', slug) is not None and 6 <= len(slug) <= 50,
        'stage4_private_ref_required')
    title = raw.get('title', 'CASMI26 Stage4 Private GPU Assets')
    license_name = raw.get('license_name')
    require(isinstance(title, str) and 6 <= len(title) <= 50, 'dataset_title_invalid')
    require(license_name == 'other', 'explicit_mixed_source_license_metadata_required')
    require(isinstance(raw.get('bundle_manifest_sha256'), str) and SHA.fullmatch(raw['bundle_manifest_sha256']),
        'bundle_manifest_sha256_required')
    items = raw.get('assets')
    require(isinstance(items, list) and 1 <= len(items) <= 10000, 'asset_inventory_invalid')
    assets = []
    for item in items:
        require(isinstance(item, dict), 'asset_record_invalid')
        path = asset_path(item.get('path'))
        size = item.get('size_bytes');sha = item.get('sha256')
        require(type(size) is int and size >= 0 and isinstance(sha, str) and SHA.fullmatch(sha), 'asset_metadata_invalid')
        assets.append({'path': path, 'size_bytes': size, 'sha256': sha})
    require(len({item['path'] for item in assets}) == len(assets), 'duplicate_asset_path')
    names = {item['path'] for item in assets}
    require(not any('/'.join(PurePosixPath(name).parts[:i]) in names for name in names
        for i in range(1, len(PurePosixPath(name).parts))), 'file_directory_collision')
    require(raw['bundle_manifest_sha256'] in {item['sha256'] for item in assets}, 'bundle_manifest_asset_not_in_inventory')
    return {'format': FORMAT, 'dataset_ref': ref, 'title': title, 'license_name': license_name,
        'description': str(raw.get('description', 'Private five-fold Stage4 competition inference assets; consult bundled source-specific terms.')),
        'bundle_manifest_sha256': raw['bundle_manifest_sha256'], 'assets': assets,
        'license_metadata_does_not_relicense_sources': True, 'public': False}


def binding(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_ready(info, manifest, expected_version):
    require(info is not None and canonical_ref(info['ref']) == manifest['dataset_ref']
        and info.get('is_private') is True, 'dataset_private_identity_not_verified')
    require(positive_id(info.get('version')) == expected_version, 'dataset_version_mismatch')
    require(info.get('status') == 'READY', 'dataset_not_ready')
    files = info.get('files')
    require(isinstance(files, list) and len({row['name'] for row in files}) == len(files), 'server_inventory_invalid')
    actual = {}
    for row in files:
        size = row['bytes']
        if isinstance(size, str) and re.fullmatch(r'[0-9]+', size):size = int(size)
        require(type(size) is int and size >= 0, 'server_file_size_invalid')
        actual[asset_path(row['name'])] = size
    expected = {row['path']: row['size_bytes'] for row in manifest['assets']}
    require(actual == expected, 'server_inventory_size_mismatch')
    return {'status': 'DATASET_READY_INVENTORY_VERIFIED', 'dataset_ref': manifest['dataset_ref'],
        'dataset_version': expected_version, 'private': True, 'files': len(actual),
        'total_bytes': sum(expected.values()), 'server_file_sizes_verified': True,
        'server_sha256_verified': False}


class Publisher:
    """Mutable private journal and one-leaf transfer state machine.

    The backend has ``upload_leaf(... on_started, on_confirmed, pending)`` and
    ``probe_blob(proof,size,md5)`` interfaces. Downloader receives only the
    manifest leaf and its owned transit destination, never the upload journal.
    """
    def __init__(self, work_dir, manifest, backend=None, *, reserve_bytes=256*1024*1024):
        self.work_dir = Path(work_dir)
        require(self.work_dir.is_absolute() and '..' not in self.work_dir.parts, 'unsafe_work_dir')
        self.manifest = normalize_manifest(manifest)
        self.manifest_sha = binding(self.manifest)
        self.backend = backend
        require(type(reserve_bytes) is int and reserve_bytes >= 0, 'invalid_disk_reserve')
        self.reserve_bytes = reserve_bytes
        self.journal = self.work_dir / 'publisher.json'
        self.transit = self.work_dir / 'transit'

    def plan(self):
        assets = self.manifest['assets']
        return {'status': 'OFFLINE_PLAN', 'dataset_ref': self.manifest['dataset_ref'], 'assets': len(assets),
            'total_bytes': sum(item['size_bytes'] for item in assets),
            'maximum_leaf_bytes': max(item['size_bytes'] for item in assets),
            'whole_archive_created': False, 'network_executed': False, 'public': False}

    @contextmanager
    def _lock(self):
        private_dir(self.work_dir);private_dir(self.transit)
        lock_path = self.work_dir / 'operation.lock'
        require(not lock_path.is_symlink(), 'symlink_operation_lock')
        old_umask = os.umask(0o077)
        try:
            with lock_path.open('a') as lock:
                os.chmod(lock.name, 0o600)
                try:fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:raise PublishError('publisher_operation_already_running') from None
                yield
        finally:
            os.umask(old_umask)

    def _load(self):
        if self.journal.exists():
            state = read_json(self.journal)
            require(state.get('format') == FORMAT and state.get('manifest_sha256') == self.manifest_sha
                and state.get('dataset_ref') == self.manifest['dataset_ref'], 'publisher_journal_binding_mismatch')
            require(set(state.get('assets', {})) == {a['path'] for a in self.manifest['assets']}, 'journal_asset_inventory_mismatch')
            return state
        return {'format': FORMAT, 'dataset_ref': self.manifest['dataset_ref'], 'manifest_sha256': self.manifest_sha,
            'created_at_utc': now(), 'assets': {a['path']: {'status': 'WAITING'} for a in self.manifest['assets']}}

    def _save(self, state):
        write_json(self.journal, state)

    def _error(self, error):
        write_json(self.work_dir / 'last_error_private.json', {'at_utc': now(), 'error_class': type(error).__name__,
            'detail': str(error)})

    def _destination(self, asset):
        path = self.transit / asset['path']
        private_dir(path.parent)
        require(path.is_relative_to(self.transit), 'unsafe_transit_destination')
        require(not path.is_symlink(), 'symlink_transit_destination')
        return path

    def _verify(self, path, asset, expected_entity=None):
        value = digests(path)
        require(value['size_bytes'] == asset['size_bytes'] and value['sha256'] == asset['sha256'], 'transit_asset_sha256_mismatch')
        if expected_entity is not None:
            require(value['entity'] == expected_entity, 'transit_asset_entity_changed')
        return value

    def _release(self, state, asset):
        entry = state['assets'][asset['path']]
        require(entry['status'] == 'GCS_CONFIRMED' and entry['blob']['completion_protocol_verified'] is True
            and entry['blob'].get('local_sha256') == asset['sha256']
            and entry['blob'].get('expected_content_length') == asset['size_bytes'], 'unconfirmed_asset_release_forbidden')
        path = self._destination(asset)
        if path.exists():
            self._verify(path, asset, entry['local_entity'])
            # Only the one owned transit name is removed. Remote sources and
            # unrelated local archives are never candidates for deletion.
            path.unlink()
        fsync_directory(path.parent)
        entry.update(status='LOCAL_RELEASED', released_at_utc=now())
        self._save(state)

    def upload_next(self, downloader):
        require(self.backend is not None, 'explicit_authenticated_backend_required')
        with self._lock():
            state = self._load()
            require(not state.get('publication'), 'publication_already_started_no_more_asset_uploads')
            pending = [a for a in self.manifest['assets'] if state['assets'][a['path']]['status'] != 'LOCAL_RELEASED']
            if not pending:
                return self.public_state(state)
            asset = pending[0];entry = state['assets'][asset['path']];path = self._destination(asset)
            try:
                if entry['status'] == 'GCS_CONFIRMED':
                    confirmed = silent_call(self.backend.probe_blob, entry['blob'], asset['size_bytes'], entry['md5_base64'])
                    require(confirmed['completion_protocol_verified'] is True, 'confirmed_blob_recheck_failed')
                    self._release(state, asset)
                    return self.public_state(state)
                if entry['status'] in ('WAITING', 'DOWNLOADING'):
                    partial = path.with_name(path.name + '.parallel.partial')
                    sidecar = path.with_name(path.name + '.parallel.partial.json')
                    allowed_current = {path, partial, sidecar}
                    require(not any(p.is_file() and p not in allowed_current for p in self.transit.rglob('*')), 'multiple_transit_assets_forbidden')
                    if not path.exists():
                        allocated = 0
                        if partial.exists():
                            info = regular(partial, owner_only=True).stat()
                            allocated = min(asset['size_bytes'], getattr(info, 'st_blocks', (info.st_size+511)//512) * 512)
                        require(shutil.disk_usage(self.transit).free >= max(0, asset['size_bytes']-allocated) + self.reserve_bytes,
                            'insufficient_space_for_next_leaf')
                        entry.update(status='DOWNLOADING', download_started_at_utc=now())
                        self._save(state)
                        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
                            downloader(dict(asset), path)
                        require(path.exists(), 'downloader_did_not_publish_leaf')
                        require(not partial.exists() and not sidecar.exists(), 'downloader_left_staging_sidecars')
                        local_file = regular(path)
                        require(local_file.stat().st_uid == os.geteuid(), 'unowned_downloaded_leaf')
                        require(not local_file.stat().st_mode & 0o077, 'downloaded_leaf_not_owner_only')
                    local = self._verify(path, asset)
                    # A crash may occur after the downloader's atomic rename
                    # but before its own sidecar cleanup. Full leaf SHA proves
                    # the completed bytes; only this recorded download's two
                    # owned names may now be removed.
                    if partial.exists() or sidecar.exists():
                        require(entry['status'] == 'DOWNLOADING' and entry.get('download_started_at_utc'),
                            'unowned_download_sidecars')
                        for extra in (partial, sidecar):
                            if extra.exists():regular(extra, owner_only=True).unlink()
                        fsync_directory(path.parent)
                    entry.update(status='DOWNLOADED', local_entity=local['entity'], md5_base64=local['md5_base64'],
                        local_sha256=local['sha256'], upload_mtime_epoch_seconds=int(path.stat().st_mtime),
                        download_verified_at_utc=now())
                    self._save(state)
                require(entry['status'] in ('DOWNLOADED', 'UPLOAD_STARTED'), 'unknown_asset_transaction_state')
                self._verify(path, asset, entry['local_entity'])
                resume = entry['status'] == 'UPLOAD_STARTED'
                entry.update(status='UPLOAD_STARTED', upload_started_at_utc=entry.get('upload_started_at_utc', now()))
                self._save(state)
                def started(proof):
                    require(entry['status'] == 'UPLOAD_STARTED' and isinstance(proof, dict)
                        and proof.get('path') == str(path) and isinstance(proof.get('token'), str) and proof['token']
                        and isinstance(proof.get('create_url'), str) and proof['create_url'], 'upload_start_callback_invalid')
                    entry['pending_blob'] = proof
                    self._save(state)
                def completed(proof):
                    require(isinstance(proof, dict) and proof.get('completion_protocol_verified') is True
                        and isinstance(proof.get('token'), str) and proof['token']
                        and proof.get('local_sha256') == asset['sha256']
                        and type(proof.get('expected_content_length')) is int
                        and proof['expected_content_length'] == asset['size_bytes']
                        and proof.get('path') == str(path)
                        and all(proof.get(k) == entry.get('pending_blob', {}).get(k) for k in ('token','create_url','request')),
                        'blob_completion_not_proven')
                    self._verify(path, asset, entry['local_entity'])
                    entry.update(status='GCS_CONFIRMED', blob=proof, confirmed_at_utc=now())
                    self._save(state)  # durable token/proof BEFORE SDK state cleanup and file release
                with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
                    self.backend.upload_leaf(path, asset, resume=resume, pending=entry.get('pending_blob'),
                        on_started=started, on_confirmed=completed)
                require(entry['status'] == 'GCS_CONFIRMED', 'backend_returned_without_durable_completion')
                self._release(state, asset)
                return self.public_state(state)
            except Exception as error:
                self._error(error)
                if isinstance(error, PublishError):raise
                raise PublishError('leaf_transfer_failed_details_private') from None

    def publish(self, *, mode='create', expected_base_version=None, version_notes=None):
        require(self.backend is not None, 'explicit_authenticated_backend_required')
        require(mode in ('create', 'version'), 'explicit_publication_mode_required')
        with self._lock():
            state = self._load()
            if state.get('publication'):
                # Never repeat a native create call after an ambiguous response.
                try:return self._reconcile(state)
                except Exception as error:
                    self._error(error)
                    if isinstance(error, PublishError):raise
                    raise PublishError('read_only_reconciliation_failed_details_private') from None
            require(all(entry['status'] == 'LOCAL_RELEASED' for entry in state['assets'].values()), 'all_assets_must_be_confirmed_first')
            try:
                current = silent_call(self.backend.dataset_info, self.manifest['dataset_ref'])
                if mode == 'create':
                    require(current is None and expected_base_version is None, 'create_requires_owned_target_absent')
                    expected_version = 1
                else:
                    require(current is not None and current.get('is_private') is True
                        and canonical_ref(current['ref']) == self.manifest['dataset_ref'], 'private_existing_stage4_dataset_required')
                    base = positive_id(expected_base_version)
                    require(positive_id(current['version']) == base and current['status'] == 'READY', 'existing_version_changed')
                    require(isinstance(version_notes, str) and version_notes.strip(), 'explicit_version_notes_required')
                    expected_version = base + 1
                for asset in self.manifest['assets']:
                    entry = state['assets'][asset['path']]
                    require(entry.get('local_sha256') == asset['sha256']
                        and entry['blob'].get('local_sha256') == asset['sha256'], 'confirmed_blob_source_binding_mismatch')
                    require(silent_call(self.backend.probe_blob, entry['blob'], asset['size_bytes'], entry['md5_base64'])['completion_protocol_verified'] is True,
                        'blob_not_confirmed_at_publication')
                transaction = {'status': 'PUBLICATION_STARTED', 'mode': mode, 'expected_version': expected_version,
                    'expected_base_version': expected_base_version, 'requested_at_utc': now(),
                    'version_notes': version_notes, 'is_private': True, 'delete_old_versions': False}
                state['publication'] = transaction;self._save(state)
                tokens = [{'path': a['path'], 'token': state['assets'][a['path']]['blob']['token']} for a in self.manifest['assets']]
                with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
                    result = self.backend.publish_tokens(self.manifest, tokens, mode=mode, version_notes=version_notes)
                require(canonical_ref(result['ref']) == self.manifest['dataset_ref'], 'created_dataset_identity_mismatch')
                transaction.update(status='PUBLICATION_ACCEPTED', accepted_at_utc=now())
                self._save(state)
                return self._reconcile(state)
            except Exception as error:
                self._error(error)
                if state.get('publication'):
                    state['publication']['status'] = 'PUBLICATION_AMBIGUOUS'
                    self._save(state)
                if isinstance(error, PublishError):raise
                raise PublishError('publication_result_ambiguous_details_private') from None

    def _reconcile(self, state):
        require(state.get('publication'), 'no_publication_intent_to_reconcile')
        require(all(state['assets'][a['path']].get('status') == 'LOCAL_RELEASED'
            and state['assets'][a['path']].get('local_sha256') == a['sha256']
            and state['assets'][a['path']].get('blob', {}).get('local_sha256') == a['sha256']
            and state['assets'][a['path']].get('blob', {}).get('completion_protocol_verified') is True
            for a in self.manifest['assets']), 'publication_asset_verification_state_invalid')
        info = silent_call(self.backend.dataset_info, self.manifest['dataset_ref'])
        if info is not None and info.get('status') == 'READY':
            proof = verify_ready(info, self.manifest, state['publication']['expected_version'])
            proof['local_manifest_asset_sha256_verified'] = True
            state['publication'].update(status='DATASET_READY_INVENTORY_VERIFIED', ready_at_utc=now(), verification=proof)
            self._save(state)
        else:
            require(state['publication']['status'] != 'DATASET_READY_INVENTORY_VERIFIED',
                'dataset_no_longer_ready_at_live_reconciliation')
        return self.public_state(state)

    def reconcile(self):
        require(self.backend is not None, 'explicit_authenticated_backend_required')
        with self._lock():
            state = self._load()
            try:return self._reconcile(state)
            except Exception as error:
                self._error(error)
                if isinstance(error, PublishError):raise
                raise PublishError('read_only_reconciliation_failed_details_private') from None

    def status(self):
        if not self.journal.exists():return self.plan()
        return self.public_state(self._load())

    def public_state(self, state):
        complete = [a for a in self.manifest['assets'] if state['assets'][a['path']]['status'] == 'LOCAL_RELEASED']
        confirmed = [a for a in self.manifest['assets'] if state['assets'][a['path']]['status'] in ('GCS_CONFIRMED','LOCAL_RELEASED')]
        publication = state.get('publication') or {}
        status = publication.get('status', 'UPLOADING_ASSETS')
        require(status == 'UPLOADING_ASSETS' or status in PUBLICATION_STATUSES, 'invalid_private_publication_status')
        result = {'status': status, 'dataset_ref': self.manifest['dataset_ref'],
            'asset_count': len(self.manifest['assets']), 'confirmed_assets': len(confirmed), 'released_assets': len(complete),
            'confirmed_bytes': sum(a['size_bytes'] for a in confirmed), 'total_bytes': sum(a['size_bytes'] for a in self.manifest['assets']),
            'local_transit_files': sum(p.is_file() for p in self.transit.rglob('*')) if self.transit.exists() else 0,
            'whole_archive_created': False, 'public': False, 'server_sha256_verified': False,
            'ready_to_publish': len(complete) == len(self.manifest['assets'])}
        if publication.get('expected_version') is not None:
            result['dataset_version'] = positive_id(publication['expected_version'])
        if publication.get('verification'):
            # Select individual known fields. A private journal also contains
            # raw API responses and signed URIs; never project arbitrary dicts.
            proof = publication['verification']
            require(isinstance(proof, dict) and proof.get('status') == 'DATASET_READY_INVENTORY_VERIFIED'
                and proof.get('dataset_ref') == self.manifest['dataset_ref']
                and positive_id(proof.get('dataset_version')) == result.get('dataset_version')
                and type(proof.get('files')) is int and proof['files'] == len(self.manifest['assets'])
                and type(proof.get('total_bytes')) is int and proof['total_bytes'] == result['total_bytes'],
                'invalid_private_verification_projection')
            for key, expected in (('private', True), ('server_file_sizes_verified', True),
                ('server_sha256_verified', False), ('local_manifest_asset_sha256_verified', True)):
                require(proof.get(key) is expected, 'invalid_private_verification_projection')
                result[key] = expected
            result['files'] = proof['files']
        return result


class OfficialBackend:
    """Official Kaggle SDK adapter. Construction is deliberately explicit.

    ``api``/``context_factory``/``upload_result``/``gcs_probe`` are injectable for
    offline tests. Real upload methods do not automatically start a new blob
    after a missing/expired/ambiguous resumable session.

    Run the publisher in its own control process: the synchronous SDK body PUT
    wrapper temporarily replaces requests.Session to secure that legacy API.
    """
    def __init__(self, work_dir, api=None, *, context_factory=None, upload_result=None, gcs_probe=None):
        self.work_dir = Path(work_dir)
        quiet_sdk_logging()
        if api is None:
            os.environ.setdefault('KAGGLE_CONFIG_DIR', '/workspace/private-autodl/kaggle-config')
            # Importing kaggle itself authenticates. Its verbose mode can print
            # token introspection bodies, so quiet before both import and auth.
            os.environ.pop('VERBOSE', None);os.environ.pop('VERBOSE_OUTPUT', None)
            try:
                with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
                    from kaggle.api.kaggle_api_extended import KaggleApi
                    quiet_sdk_logging()
                    KaggleApi.args = [arg for arg in KaggleApi.args if arg not in ('--verbose', '-v')]
                    api = KaggleApi();api.authenticate()
            except Exception as error:
                write_json(self.work_dir / 'authentication_error_private.json',
                    {'at_utc': now(), 'error_class': type(error).__name__, 'detail': str(error)})
                raise PublishError('sdk_authentication_failed_details_private') from None
        if isinstance(getattr(api, 'args', None), list):
            api.args = [arg for arg in api.args if arg not in ('--verbose', '-v')]
        self.api, self.context_factory, self.upload_result = api, context_factory, upload_result
        self.gcs_probe = gcs_probe

    @contextmanager
    def _native_client(self):
        with self.api.build_kaggle_client() as client:
            http = getattr(client, 'http_client', None)
            if callable(http):  # Native kagglesdk exposes a method; older doubles expose an object.
                http = http()
            if http is None:  # injected offline client double
                yield client;return
            http._verbose = False
            http._init_session()
            session = http._session;original_send = session.send
            def send(request, **options):
                parsed = urlsplit(request.url)
                require(parsed.scheme == 'https' and parsed.hostname in ('www.kaggle.com','kaggle.com','api.kaggle.com')
                    and parsed.username is None and parsed.password is None, 'native_request_host_not_permitted')
                options['allow_redirects'] = False
                options.setdefault('timeout', (15, 120))
                response = original_send(request, **options)
                require(not 300 <= response.status_code < 400, 'native_redirect_refused_no_retry')
                return response
            session.send = send
            try:yield client
            finally:session.send = original_send

    def _upload_types(self):
        from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest, ApiStartBlobUploadResponse
        if self.context_factory is None:
            from kaggle.api.kaggle_api_extended import ResumableUploadContext
            from kaggle.models.kaggle_models_extended import ResumableUploadResult
            self.context_factory, self.upload_result = ResumableUploadContext, ResumableUploadResult
        return ApiBlobType, ApiStartBlobUploadRequest, ApiStartBlobUploadResponse

    def _valid_pending(self, pending, request, path):
        require(isinstance(pending, dict) and pending.get('path') == str(path)
            and pending.get('request') == request.to_dict() and isinstance(pending.get('token'), str)
            and pending['token'] and isinstance(pending.get('create_url'), str), 'resumable_pending_binding_mismatch')
        created = pending.get('upload_started_epoch_seconds')
        require(type(created) is int and 0 <= time.time()-created < SESSION_MAX_AGE, 'resumable_session_expired_requires_operator')
        gcs_session_url(pending['create_url'])
        return pending

    def upload_leaf(self, path, asset, *, resume, pending, on_started, on_confirmed):
        blob_type, request_class, response_class = self._upload_types()
        path = regular(path, owner_only=True)
        request = request_class();request.type = blob_type.DATASET;request.name = path.name
        request.content_length = asset['size_bytes'];request.last_modified_epoch_seconds = int(path.stat().st_mtime)
        request.content_type = 'application/octet-stream'
        slot = hashlib.sha256(asset['path'].encode()).hexdigest()
        sdk_temp = private_dir(self.work_dir / 'sdk-temp' / slot)
        old_temp = tempfile.tempdir
        tempfile.tempdir = str(sdk_temp)
        try:
            with self.context_factory(no_resume=False) as context:
                file_upload = context.new_resumable_file_upload(str(path), request)
                if resume:
                    # A native start response that never reached either durable
                    # journal is ambiguous: never quietly create a replacement.
                    if pending is not None:
                        self._valid_pending(pending, request, path)
                    if not file_upload.can_resume:
                        require(pending is not None, 'resumable_state_missing_reconcile_required')
                        response = response_class();response.token = pending['token'];response.create_url = pending['create_url']
                        file_upload.timestamp = pending['upload_started_epoch_seconds']
                        file_upload.upload_initiated(response)
                    else:
                        require(time.time()-file_upload.timestamp < SESSION_MAX_AGE, 'resumable_session_expired_requires_operator')
                        response = file_upload.start_blob_upload_response
                        if pending is not None:
                            require(response.token == pending['token'] and response.create_url == pending['create_url'],
                                'resumable_sdk_journal_conflict')
                else:
                    require(not file_upload.can_resume and pending is None, 'unexpected_existing_blob_state_reconcile_required')
                    # No with_retry: a lost response after backend acceptance is
                    # recorded as ambiguous, not another StartBlobUpload.
                    with self._native_client() as client:
                        response = client.blobs.blob_api_client.start_blob_upload(request)
                    require(isinstance(response.token, str) and response.token and response.create_url,
                        'native_blob_start_identity_invalid')
                    file_upload.upload_initiated(response)
                private_start = {'path': str(path), 'request': request.to_dict(), 'token': response.token,
                    'create_url': response.create_url, 'upload_started_epoch_seconds': int(file_upload.timestamp)}
                self._valid_pending(private_start, request, path)
                on_started(private_start)  # durable signed URI/token before body transfer
                before = None
                if resume:
                    before = self._probe(response.create_url, asset['size_bytes'], None)
                    require(before.get('state') in ('COMPLETE', 'INCOMPLETE'), 'resumable_session_not_recoverable')
                if before is None or before['state'] != 'COMPLETE':
                    with secure_sdk_upload_sessions(response.create_url):
                        outcome = self.api.upload_complete(str(path), response.create_url, quiet=True, resume=resume)
                    require(outcome == self.upload_result.COMPLETE, 'blob_transfer_not_complete_resume_required')
                file_upload.upload_completed()
                local = digests(path)
                require(local['sha256'] == asset['sha256'] and local['size_bytes'] == asset['size_bytes'],
                    'uploaded_source_changed')
                checked = self._probe(response.create_url, asset['size_bytes'], local['md5_base64'])
                require(checked['state'] == 'COMPLETE' and checked['completion_protocol_verified'] is True,
                    'gcs_completion_not_confirmed')
                proof = {**private_start, **checked, 'local_sha256': asset['sha256'],
                    'local_md5_base64': local['md5_base64'], 'server_sha256_verified': False}
                on_confirmed(proof)  # journal is fsynced before successful SDK cleanup
        finally:
            tempfile.tempdir = old_temp

    def _probe(self, url, size, md5):
        if self.gcs_probe is not None:
            return self.gcs_probe(url, size, md5)
        gcs_session_url(url)
        import requests
        with requests.Session() as session:
            # This is the signed GCS session, not the Kaggle-authenticated API
            # session. No Kaggle Authorization header is forwarded to GCS.
            session.auth = _NoForwardedAuth()
            session.headers.pop('Authorization', None)
            response = session.put(url, headers={'Content-Length': '0', 'Content-Range': f'bytes */{size}'},
                timeout=(15, 60), allow_redirects=False)
            code = response.status_code
            if code == 308:
                return {'state': 'INCOMPLETE', 'http_status': code, 'completion_protocol_verified': False,
                    'checked_at_utc': now(), 'server_sha256_verified': False}
            require(code in (200, 201), 'gcs_session_expired_or_status_unknown')
            try:metadata = response.json()
            except ValueError:metadata = {}
            require(isinstance(metadata, dict), 'gcs_completion_metadata_invalid')
            reported = metadata.get('size', response.headers.get('x-goog-stored-content-length'))
            reported_size = None
            if reported is not None:
                require((type(reported) is int and reported >= 0) or
                    (isinstance(reported, str) and re.fullmatch(r'[0-9]+', reported)), 'gcs_size_metadata_invalid')
                reported_size = int(reported)
                require(reported_size == size, 'gcs_completed_size_mismatch')
            server_md5 = metadata.get('md5Hash')
            hash_header = response.headers.get('x-goog-hash', '')
            if hash_header:
                header_md5s = [part.strip().partition('=')[2] for part in hash_header.split(',')
                    if part.strip().partition('=')[0] == 'md5']
                require(len(set(header_md5s)) <= 1 and all(header_md5s), 'gcs_md5_metadata_invalid')
                if header_md5s:
                    require(server_md5 is None or server_md5 == header_md5s[0], 'gcs_md5_metadata_conflict')
                    server_md5 = header_md5s[0]
            if server_md5 is not None and md5 is not None:
                require(isinstance(server_md5, str) and server_md5 == md5, 'gcs_completed_md5_mismatch')
            return {'state': 'COMPLETE', 'http_status': code, 'completion_protocol_verified': True,
                'checked_at_utc': now(), 'expected_content_length': size, 'server_reported_size_bytes': reported_size,
                'server_size_metadata_verified': reported_size is not None,
                'server_md5_verified': server_md5 is not None and md5 is not None, 'server_sha256_verified': False}

    def probe_blob(self, proof, size, md5):
        require(isinstance(proof, dict) and isinstance(proof.get('token'), str) and proof['token']
            and proof.get('expected_content_length') == size, 'completed_blob_proof_invalid')
        created = proof.get('upload_started_epoch_seconds')
        require(type(created) is int and 0 <= time.time()-created < SESSION_MAX_AGE, 'blob_token_age_requires_operator')
        return self._probe(proof['create_url'], size, md5)

    def _owned_absent(self, ref):
        owner, _ = ref.split('/')
        require(self.api.get_config_value('username') == owner, 'authenticated_owner_not_proven')
        seen = set()
        for page in range(1, 101):
            rows = self.api.dataset_list(mine=True, page=page)
            require(isinstance(rows, list), 'owned_dataset_listing_incomplete')
            if not rows:
                require(bool(seen), 'owned_dataset_identity_unproven')
                return True
            for row in rows:
                candidate = getattr(row, 'ref', None)
                require(isinstance(candidate, str) and re.fullmatch(re.escape(owner)+r'/[A-Za-z0-9_.-]+', candidate),
                    'owned_dataset_listing_owner_mismatch')
                require(candidate not in seen, 'owned_dataset_listing_stalled')
                seen.add(candidate)
                if candidate == ref:return False
        raise PublishError('owned_dataset_listing_limit')

    def dataset_info(self, ref):
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest, ApiListTreeDatasetFilesRequest
        owner, slug = canonical_ref(ref).split('/')
        require(self.api.get_config_value('username') == owner, 'authenticated_owner_not_proven')
        request = ApiGetDatasetRequest();request.owner_slug = owner;request.dataset_slug = slug
        try:
            with self._native_client() as client:
                result = client.datasets.dataset_api_client.get_dataset(request)
        except Exception as error:
            code = getattr(getattr(error, 'response', None), 'status_code', None)
            if code == 404:return None
            if code == 403 and self._owned_absent(ref):return None
            raise
        native_ref = canonical_ref(result.ref or ref)
        require(native_ref == ref, 'dataset_read_identity_mismatch')
        version = positive_id(result.current_version_number)
        status = json.loads(self.api.dataset_status(ref, format='json'))
        require(positive_id(status.get('current_version_number')) == version, 'dataset_read_version_changed')
        name = str(status['status']).upper()
        require(re.fullmatch(r'[A-Z_]+', name), 'dataset_native_status_invalid')
        files = []
        if name == 'READY':
            directories, seen_directories = [''], {''}
            def child_path(parent, child):
                child = asset_path(child)
                if '/' in child:
                    require(str(PurePosixPath(child).parent) == (parent or '.'), 'dataset_tree_child_outside_parent')
                    return child
                return f'{parent}/{child}' if parent else child
            for directory in directories:
                token, seen_tokens = None, set()
                for _ in range(101):
                    listing = ApiListTreeDatasetFilesRequest();listing.owner_slug = owner;listing.dataset_slug = slug
                    listing.dataset_version_number = version;listing.path = directory
                    listing.page_size = 100;listing.page_token = token
                    with self._native_client() as client:
                        page = client.datasets.dataset_api_client.list_tree_dataset_files(listing)
                    files.extend({'name': child_path(directory, row.name), 'bytes': row.total_bytes} for row in page.files)
                    require(len(files) <= 10000, 'dataset_file_listing_limit')
                    for row in page.directories:
                        child = child_path(directory, row.name)
                        require(child not in seen_directories, 'dataset_tree_directory_repeated')
                        seen_directories.add(child);directories.append(child)
                        require(len(directories) <= 10000, 'dataset_directory_listing_limit')
                    token = page.next_page_token
                    if not token:break
                    require(token not in seen_tokens, 'dataset_file_listing_stalled')
                    seen_tokens.add(token)
                else:raise PublishError('dataset_file_listing_limit')
            with self._native_client() as client:
                final = client.datasets.dataset_api_client.get_dataset(request)
            require(canonical_ref(final.ref or ref) == native_ref and final.is_private is result.is_private
                and positive_id(final.current_version_number) == version, 'dataset_read_changed_during_inventory')
        return {'ref': native_ref, 'version': version,
            'is_private': result.is_private, 'status': name, 'files': files}

    @staticmethod
    def native_file_tree(leaves):
        """Real SDK tree fields preserve duplicate basenames in distinct dirs."""
        from kagglesdk.datasets.types.dataset_api_service import ApiDatasetNewFile, ApiUploadDirectoryInfo
        root = {'files': [], 'directories': {}}
        for item in leaves:
            parts = PurePosixPath(asset_path(item['path'])).parts
            current = root
            for part in parts[:-1]:
                current = current['directories'].setdefault(part, {'files': [], 'directories': {}})
            file = ApiDatasetNewFile();file.token = item['token'];current['files'].append(file)
        def convert(node):
            directories = []
            for name, child in sorted(node['directories'].items()):
                directory = ApiUploadDirectoryInfo();directory.name = name
                directory.files, directory.directories = convert(child)
                directories.append(directory)
            return node['files'], directories
        return convert(root)

    def publish_tokens(self, manifest, leaves, *, mode, version_notes=None):
        from kagglesdk.datasets.types.dataset_api_service import (
            ApiCreateDatasetRequest, ApiCreateDatasetVersionRequest, ApiCreateDatasetVersionRequestBody)
        manifest = normalize_manifest(manifest)
        require(isinstance(leaves, list) and len(leaves) == len(manifest['assets'])
            and {item['path'] for item in leaves} == {item['path'] for item in manifest['assets']}
            and len({item['path'] for item in leaves}) == len(leaves)
            and all(isinstance(item.get('token'), str) and item['token'] for item in leaves),
            'native_publication_token_inventory_mismatch')
        owner, slug = manifest['dataset_ref'].split('/')
        require(self.api.get_config_value('username') == owner, 'authenticated_owner_not_proven')
        files, directories = self.native_file_tree(leaves)
        if mode == 'create':
            request = ApiCreateDatasetRequest();request.owner_slug = owner;request.slug = slug
            request.title = manifest['title'];request.license_name = manifest['license_name']
            request.is_private = True;request.description = manifest['description']
            request.files = files;request.directories = directories
        else:
            require(mode == 'version' and version_notes, 'explicit_version_publication_required')
            request = ApiCreateDatasetVersionRequest();request.owner_slug = owner;request.dataset_slug = slug
            body = ApiCreateDatasetVersionRequestBody();body.version_notes = version_notes
            body.delete_old_versions = False;body.description = manifest['description']
            body.files = files;body.directories = directories;request.body = body
        # Native requests consume only previously uploaded tokens; no leaf file
        # or archive needs to remain on disk when this API is invoked.
        with self._native_client() as client:
            method = client.datasets.dataset_api_client.create_dataset if mode == 'create' else client.datasets.dataset_api_client.create_dataset_version
            response = method(request)  # NEVER with_retry on create/version
        raw = response.to_dict(ignore_defaults=False)
        write_json(self.work_dir / 'actual_publish_response_private.json', {'received_at_utc': now(), 'response': raw})
        require(not response.error and not response.invalid_tags and str(response.status).lower() not in ('error','failed'),
            'native_dataset_publication_rejected')
        return {'ref': canonical_ref(response.ref, response.url), 'status': str(response.status)}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument('command', choices=('plan','upload-next','upload-all','publish','reconcile','status'))
    root.add_argument('--inventory', type=Path, required=True)
    root.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    root.add_argument('--execute', action='store_true')
    root.add_argument('--local-root', type=Path, help='Optional local-source adapter; root may instead pass a remote downloader callback to Publisher')
    root.add_argument('--mode', choices=('create','version'), default='create')
    root.add_argument('--expected-base-version', type=int)
    root.add_argument('--version-notes')
    root.add_argument('--reserve-bytes', type=int, default=256*1024*1024)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        manifest = json.loads(args.inventory.read_text())
        publisher = Publisher(args.work_dir, manifest, reserve_bytes=args.reserve_bytes)
        if not args.execute or args.command == 'plan':
            print(json.dumps(publisher.plan(), sort_keys=True));return 0
        os.umask(0o077)
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            backend = OfficialBackend(args.work_dir);publisher.backend = backend
            if args.command in ('upload-next','upload-all'):
                require(args.local_root is not None and args.local_root.is_absolute(), 'local_source_or_programmatic_downloader_required')
                source_root = args.local_root.resolve()
                def download(asset, destination):
                    source = regular(source_root / asset['path'])
                    require(source.is_relative_to(source_root), 'local_source_escaped_root')
                    partial = destination.with_name(destination.name + '.parallel.partial')
                    require(not partial.is_symlink(), 'symlink_local_copy_partial')
                    if partial.exists():regular(partial, owner_only=True)
                    with source.open('rb') as src, partial.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 8*1024*1024);dst.flush();os.fsync(dst.fileno())
                    os.replace(partial, destination);fsync_directory(destination.parent)
                result = publisher.upload_next(download)
                if args.command == 'upload-all':
                    while result['released_assets'] != result['asset_count']:
                        result = publisher.upload_next(download)
            elif args.command == 'publish':
                result = publisher.publish(mode=args.mode, expected_base_version=args.expected_base_version,
                    version_notes=args.version_notes)
            elif args.command == 'reconcile':result = publisher.reconcile()
            else:result = publisher.status()
        print(json.dumps(result, sort_keys=True));return 0
    except Exception as error:
        result = {'status': 'PUBLISH_OPERATION_FAILED', 'error_class': type(error).__name__}
        if isinstance(error, PublishError):result['error_category'] = str(error)
        print(json.dumps(result, sort_keys=True), file=sys.stderr);return 1


if __name__ == '__main__':
    raise SystemExit(main())
