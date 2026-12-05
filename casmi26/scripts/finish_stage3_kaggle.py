#!/usr/bin/env python3
"""Stage3 Kaggle control plane with private runtime state; offline unless --execute.

No credential file is read here. Root supplies authenticated environment only
when deliberately executing. No archive is copied, extracted or rebuilt: upload
uses hard links to the one already verified returned ZIP. Raw API responses,
signed URLs, tokens and molecular rows are never printed or projected.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
import zipfile

PRIVATE = Path('/workspace/private-autodl')
PROJECT = Path(__file__).resolve().parents[1]
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
OWNER = 'zgs6666'
DATASET = OWNER + '/casmi26-stage3-private-gpu-assets'
KERNEL = OWNER + '/casmi26-stage3-five-fold-gpu-ensemble'
ARCHIVE = 'casmi26-stage3-runtime.zip'
WRAPPER = 'stage3_runtime_archive.json'
MANIFEST = 'stage3_bundle_manifest.json'
ASSERTIONS = frozenset(('pinned_rdkit_version', 'exact_two_column_schema', 'nonempty_submission',
    'nonempty_string_values', 'unique_molecule_ids', 'exact_query_id_coverage',
    'one_to_twenty_five_nonempty_candidates', 'all_candidates_have_valid_identity',
    'unique_canonical_candidates_per_molecule', 'csv_roundtrip_integrity'))
MODULES = frozenset(('numpy', 'polars', 'pyarrow', 'rdkit', 'numba', 'llvmlite', 'PIL', 'torch'))
SHA = re.compile('[0-9a-f]{64}')
OWNED_DATASET_MAX_PAGES = 100
PUBLIC_TEST_SHA256 = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
FAST_PUBLIC_STATUS = 'FAST_PUBLIC_COMMIT_SMOKE_VERIFIED'
PUBLIC_SMOKE_MOLECULES = 3


class FinishError(RuntimeError):
    """Only fixed, credential-free categories may be raised by this script."""


def require(condition, category):
    if not condition:
        raise FinishError(category)


def now():
    return datetime.now(timezone.utc).isoformat()


def regular(path, *, private=False):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'unsafe_path')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'symlink_path')
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), 'regular_file_required')
    if private:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, 'owner_only_file_required')
    return path


def private_directory(path):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'unsafe_directory')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'symlink_directory')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(path.is_dir() and path.stat().st_uid == os.geteuid(), 'owned_directory_required')
    path.chmod(0o700)
    return path


def read_json(path):
    path = regular(path, private=True)
    require(path.stat().st_size <= 32 * 1024 * 1024, 'json_size_limit')
    return json.loads(path.read_text())


def write_json(path, value, *, create=False):
    path = Path(path)
    private_directory(path.parent)
    require(not path.is_symlink(), 'symlink_output')
    if create:
        require(not path.exists(), 'immutable_receipt_exists')
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        if create:
            os.link(temporary, path)  # Atomic create-only publication.
            os.unlink(temporary)
        else:
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256(path):
    digest = hashlib.sha256()
    with regular(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def entity(path):
    value = regular(path).stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def code_sha256(notebook):
    value = json.loads(notebook) if isinstance(notebook, str) else notebook
    cells = [''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        for cell in value['cells'] if cell['cell_type'] == 'code']
    require(bool(cells), 'notebook_code_missing')
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def safe_entry(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and '..' not in p.parts and '\\' not in name and p.as_posix() == name


def inspect_assets(directory):
    directory = Path(directory)
    archive, wrapper_path = regular(directory / ARCHIVE, private=True), regular(directory / WRAPPER, private=True)
    wrapper = read_json(wrapper_path)
    require(wrapper.get('format') == 'casmi26-stage3-upload-v1' and wrapper.get('archive') == ARCHIVE,
            'upload_wrapper_invalid')
    before = entity(archive)
    require(type(wrapper.get('size_bytes')) is int and before[2] == wrapper['size_bytes'] > 0, 'archive_size_mismatch')
    require(SHA.fullmatch(wrapper.get('sha256', '')) is not None and sha256(archive) == wrapper['sha256'], 'archive_sha_mismatch')
    require(entity(archive) == before, 'archive_changed')
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        require(len({i.filename for i in entries}) == len(entries), 'archive_duplicate_entries')
        require(all(safe_entry(i.filename) and not i.is_dir() and
            ((i.external_attr >> 16) & 0o170000) != 0o120000 for i in entries), 'archive_unsafe_entries')
        info = z.getinfo(MANIFEST)
        require(info.file_size <= 16 * 1024 * 1024, 'manifest_size_limit')
        raw = z.read(MANIFEST)
        require(hashlib.sha256(raw).hexdigest() == wrapper.get('bundle_manifest_sha256'), 'bundle_manifest_sha_mismatch')
        manifest = json.loads(raw)
    require(manifest.get('format') == 'casmi26-stage3-offline-v1' and manifest.get('model_scope') == '5fold_ensemble'
        and manifest.get('torch_provider') == 'system_cuda' and manifest.get('cuda_required') is True
        and manifest.get('python_target') == '3.13' and manifest.get('rdkit_runtime') == '2026.03.3'
        and manifest.get('redistribution_scope') == 'private_competition' and manifest.get('public_release_allowed') is False
        and manifest.get('candidate_rows') == 4230315, 'bundle_scope_mismatch')
    files = manifest.get('files', [])
    require(isinstance(files, list) and len({i['path'] for i in files}) == len(files), 'manifest_files_invalid')
    required = {f'models/fold_{fold}/{kind}.pt' for fold in range(5) for kind in ('retriever', 'formula')} | {
        f'fold_embeddings/fold_{fold}/embeddings.npy' for fold in range(5)}
    require(required <= {i['path'] for i in files}, 'five_fold_assets_missing')
    expected = {i['path']: i['size_bytes'] for i in files}
    require(all(safe_entry(name) and type(size) is int and size >= 0 for name, size in expected.items()), 'manifest_asset_invalid')
    require(not any(PurePosixPath(name).name.lower().startswith(('torch-', 'triton-', 'nvidia_'))
        for name in expected), 'torch_replacement_forbidden')
    expected[MANIFEST] = len(raw)
    require({i.filename: i.file_size for i in entries} == expected, 'archive_inventory_mismatch')
    require(sum(expected.values()) == wrapper.get('uncompressed_bytes'), 'archive_uncompressed_size_mismatch')
    return {'archive_sha256': wrapper['sha256'], 'archive_bytes': wrapper['size_bytes'],
        'wrapper_sha256': sha256(wrapper_path), 'wrapper_bytes': wrapper_path.stat().st_size,
        'bundle_manifest_sha256': wrapper['bundle_manifest_sha256'], 'files': expected,
        'candidate_rows': 4230315, 'archive_entity': list(before)}


def asset_binding(value):
    return {key: value[key] for key in ('archive_sha256', 'archive_bytes', 'wrapper_sha256', 'bundle_manifest_sha256')}


def normalized_status(value):
    value = getattr(value, 'name', value)
    require(isinstance(value, str) and re.fullmatch('[A-Z_]{1,64}', value.upper()) is not None, 'status_invalid')
    return value.upper()


class Backend:
    """Thin adapter; SDK imports and credential authentication happen only here."""
    def __init__(self, api=None):
        if api is None:
            os.environ.setdefault('KAGGLE_CONFIG_DIR', str(PRIVATE / 'kaggle-config'))
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
        self.api = api

    def _owned_dataset_absent(self, ref):
        """Disambiguate an absent-owned-resource403 without weakening auth errors.

        Mine-only pagination must finish, contain positive identity evidence and
        stay entirely within the authenticated expected owner. No listed refs
        are printed or persisted. A denied/ambiguous/stalled listing fails shut.
        """
        owner, _ = ref.split('/')
        require(owner == OWNER and self.api.get_config_value('username') == owner,
                'owned_dataset_identity_unproven')
        seen = set()
        for page_number in range(1, OWNED_DATASET_MAX_PAGES + 1):
            rows = self.api.dataset_list(mine=True, page=page_number)
            require(isinstance(rows, list), 'owned_dataset_listing_incomplete')
            if not rows:
                require(bool(seen), 'owned_dataset_identity_unproven')
                return True
            for row in rows:
                owned_ref = getattr(row, 'ref', None)
                require(isinstance(owned_ref, str) and re.fullmatch(
                    re.escape(owner) + r'/[A-Za-z0-9_.-]{1,200}', owned_ref) is not None,
                    'owned_dataset_owner_mismatch')
                require(owned_ref not in seen, 'owned_dataset_pagination_stalled')
                seen.add(owned_ref)
                if owned_ref == ref:
                    return False
        raise FinishError('owned_dataset_pagination_limit')

    def dataset_info(self, ref):
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        owner, slug = ref.split('/')
        request = ApiGetDatasetRequest(); request.owner_slug = owner; request.dataset_slug = slug
        try:
            with self.api.build_kaggle_client() as client:
                result = client.datasets.dataset_api_client.get_dataset(request)
        except Exception as error:
            code = getattr(getattr(error, 'response', None), 'status_code', None)
            if code == 404:
                return None
            if code == 403 and self._owned_dataset_absent(ref):
                return None
            raise
        status_value = json.loads(self.api.dataset_status(ref, format='json'))
        files, token = [], None
        while normalized_status(status_value['status']) == 'READY':
            page = self.api.dataset_list_files(ref, page_token=token, page_size=100)
            require(not page.error_message, 'dataset_file_listing_failed')
            files.extend({'name': item.name, 'bytes': item.total_bytes} for item in page.files)
            token = page.next_page_token
            if not token:
                break
        return {'ref': ref, 'is_private': result.is_private, 'version': result.current_version_number,
                'status': normalized_status(status_value['status']), 'files': files}

    def create_dataset(self, folder):
        result = self.api.dataset_create_new(str(folder), public=False, quiet=True, convert_to_csv=False, dir_mode='skip')
        require(not result.error, 'dataset_create_rejected')
        return {'ref': result.ref, 'status': normalized_status(result.status or 'CREATED')}

    def quota(self):
        with self.api.build_kaggle_client() as client:
            result = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
        q = result.gpu_quota
        def seconds(value): return value.total_seconds() if value is not None else 0.
        return {'available_seconds': seconds(q.total_time_allowed) - seconds(q.time_used) - seconds(q.time_reserved)}

    def push(self, folder, timeout):
        result = self.api.kernels_push(str(folder), timeout=str(timeout), no_run=False)
        require(not result.error and not result.invalid_dataset_sources and not result.invalid_competition_sources
                and not result.invalid_kernel_sources, 'kernel_push_rejected')
        # SDK from_dict writes private fields directly: annotated int fields can
        # retain JSON strings. Normalize only an unambiguous positive version.
        version = result.version_number
        if isinstance(version, str) and re.fullmatch(r'[1-9][0-9]*', version):
            version = int(version)
        require(type(version) is int and version > 0, 'kernel_push_identity_invalid')
        ref = getattr(result, 'ref', '')
        ref = '' if ref is None else ref
        require(isinstance(ref, str), 'kernel_push_identity_invalid')
        if ref.startswith('/code/'):
            # SaveKernel may return its exact official path rather than the
            # canonical owner/slug. Accept no other prefix or extra component.
            match = re.fullmatch(r'/code/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)', ref)
            require(match is not None and all(part not in {'.', '..'} for part in match.groups()),
                    'kernel_push_identity_invalid')
            ref = '/'.join(match.groups())
        url = getattr(result, 'url', '')
        url = '' if url is None else url
        require(isinstance(url, str), 'kernel_push_identity_invalid')
        if url:
            match = re.fullmatch(r'https://(?:www\.)?kaggle\.com/code/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)', url)
            require(match is not None and all(part not in {'.', '..'} for part in match.groups()),
                    'kernel_push_identity_invalid')
            url_ref = '/'.join(match.groups())
            require(not ref or ref == url_ref, 'kernel_push_identity_invalid')
            ref = ref or url_ref
        require(bool(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', ref))
                and all(part not in {'.', '..'} for part in ref.split('/')), 'kernel_push_identity_invalid')
        # The caller still compares this canonical identity with its requested
        # owner/slug. Never infer a different kernel or query/push another one.
        return {'ref': ref, 'version': version}

    def kernel_status(self, ref, version):
        result = self.api.kernels_status(f'{ref}/{version}')
        return {'status': normalized_status(result.status), 'has_failure_message': bool(result.failure_message)}

    def kernel_info(self, ref, version):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        owner, slug = ref.split('/')
        request = ApiGetKernelRequest(); request.user_name = owner; request.kernel_slug = slug
        request.version_label = f'v{version}'
        with self.api.build_kaggle_client() as client:
            result = client.kernels.kernels_api_client.get_kernel(request)
        m = result.metadata
        return {'ref': m.ref, 'version': m.current_version_number, 'is_private': m.is_private,
            'enable_gpu': m.enable_gpu, 'enable_internet': m.enable_internet,
            'datasets': list(m.dataset_data_sources), 'competitions': list(m.competition_data_sources),
            'code_sha256': code_sha256(result.blob.source)}

    def download_outputs(self, ref, version, destination):
        files, token = self.api.kernels_output(f'{ref}/{version}', str(destination),
            file_pattern=r'(?:^|/)(submission\.csv|stage3_offline_inference_report\.json)$',
            force=True, quiet=True, page_size=100)
        require(not token, 'output_pagination_incomplete')
        return files

    def limits(self):
        value = self.api.competition_get_submission_limits(COMPETITION)
        return {'allowed_now': value.num_allowed_now}

    def submit(self, ref, version, message):
        value = self.api.competition_submit_code(file_name='submission.csv', message=message,
            competition=COMPETITION, kernel=ref, kernel_version=version, quiet=True)
        # SDK from_dict can retain a quoted numeric submission ID despite its
        # int annotation. It is a submission ID, never a kernel ref or URL.
        submission_ref = value.ref
        if isinstance(submission_ref, str) and re.fullmatch(r'[1-9][0-9]*', submission_ref):
            submission_ref = int(submission_ref)
        require(type(submission_ref) is int and submission_ref > 0, 'code_submission_rejected')
        return {'ref': submission_ref}

    def submission_info(self, submission_ref):
        value = self.api.get_submission(submission_ref)
        score = value.public_score
        require(score in (None, '') or (isinstance(score, str) and
            re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', score)), 'public_score_invalid')
        return {'submission_ref': submission_ref, 'status': normalized_status(value.status), 'public_score': score or None}


def dataset_matches(info, assets, ref):
    require(info is not None and info['ref'] == ref and info['is_private'] is True, 'dataset_not_private')
    require(type(info['version']) is int and info['version'] > 0 and info['status'] == 'READY', 'dataset_not_ready')
    files = info['files']
    require(len({i['name'] for i in files}) == len(files), 'dataset_duplicate_files')
    names = {i['name']: i['bytes'] for i in files}
    require(all(safe_entry(name) for name in names), 'dataset_unsafe_file_name')
    direct = {ARCHIVE: assets['archive_bytes'], WRAPPER: assets['wrapper_bytes']}
    layout = None
    if names == direct:
        layout = 'archive'
    else:
        for manifest_path in [name for name in names if name == MANIFEST or name.endswith('/' + MANIFEST)]:
            prefix = manifest_path[:-len(MANIFEST)]
            expected = {prefix + name: size for name, size in assets['files'].items()}
            for wrapper_name in (WRAPPER, prefix + WRAPPER):
                if names == {**expected, wrapper_name: assets['wrapper_bytes']}:
                    layout = 'server_expanded'
    require(layout is not None, 'dataset_inventory_mismatch')
    return {'dataset_ref': ref, 'dataset_version': info['version'], 'status': 'DATASET_READY_VERIFIED',
        'is_private': True, 'layout': layout, 'file_count': len(files),
        'server_file_sizes_verified': True, 'server_file_hashes_verified': False, **asset_binding(assets)}


def kernel_matches(info, pushed):
    require(info['ref'] == pushed['kernel_ref'] and info['version'] == pushed['kernel_version'], 'kernel_version_mismatch')
    require(info['is_private'] is True and info['enable_gpu'] is True and info['enable_internet'] is False,
            'kernel_flags_mismatch')
    # A version-qualified source is allowed, but no unrelated source may be attached.
    require(info['datasets'] in ([pushed['dataset_ref']], [pushed['dataset_ref'] + '/' + str(pushed['dataset_version'])]),
            'kernel_dataset_mismatch')
    require(info['competitions'] == [COMPETITION] and info['code_sha256'] == pushed['code_sha256'],
            'kernel_code_or_competition_mismatch')


def state_file(args, name):
    return Path(args.work_dir) / name


def load_upload(args):
    value = read_json(state_file(args, 'upload.json'))
    require(value['dataset_ref'] == args.dataset_ref, 'dataset_state_ref_mismatch')
    return value


def load_push(args):
    value = read_json(state_file(args, 'push.json'))
    require(value.get('status') == 'KERNEL_PUSHED' and value['kernel_ref'] == args.kernel_ref
        and type(value['kernel_version']) is int and value['kernel_version'] > 0, 'kernel_push_state_missing')
    return value


def _dataset_metadata(args):
    require(args.license_name is not None and re.fullmatch('[A-Za-z0-9_.-]{1,100}', args.license_name),
            'actual_license_name_required')
    return {'id': args.dataset_ref, 'title': 'CASMI26 Stage3 Private GPU Assets',
        'licenses': [{'name': args.license_name}],
        'description': 'Private competition inference assets: five outer-fold model pairs and 4,230,315 mixed-source structures. '
            'Source-specific licenses and provenance remain in the audited bundle; this aggregate is not a public relicensing.'}


def _resume_staging(args, prior, assets):
    staging = Path(args.work_dir) / 'upload'
    current = Path(staging.anchor)
    for part in staging.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'resume_staging_symlink')
    require(staging.is_dir() and staging.stat().st_uid == os.geteuid()
        and not staging.stat().st_mode & 0o077, 'existing_private_upload_staging_required')
    require({item.name for item in staging.iterdir()} == {ARCHIVE, WRAPPER, 'dataset-metadata.json'},
            'resume_staging_inventory_mismatch')
    for name in (ARCHIVE, WRAPPER):
        source = regular(Path(args.assets_dir) / name, private=True)
        staged = regular(staging / name, private=True)
        require(os.path.samefile(source, staged), 'resume_staging_hardlink_required')
    metadata_path = regular(staging / 'dataset-metadata.json', private=True)
    require(read_json(metadata_path) == _dataset_metadata(args), 'resume_dataset_metadata_mismatch')
    metadata_sha = sha256(metadata_path)
    if 'dataset_metadata_sha256' in prior:
        require(prior['dataset_metadata_sha256'] == metadata_sha, 'resume_dataset_metadata_sha_mismatch')
    return staging, metadata_sha


def _create_from_staging(args, backend, staging, record, path):
    # Same official SDK call and the same absolute staged paths. Its existing
    # private ResumableUploadContext can reuse cached signed sessions; this
    # controller never reads, copies, deletes or rewrites those token files.
    created = backend.create_dataset(staging)
    require(created['ref'] == args.dataset_ref, 'created_dataset_ref_mismatch')
    require(list(entity(Path(args.assets_dir) / ARCHIVE)) == record['assets']['archive_entity'],
            'archive_changed_during_upload')
    record.update(status='DATASET_CREATED_PENDING', created_at_utc=now())
    write_json(path, record)
    info = backend.dataset_info(args.dataset_ref)
    if info and info['status'] == 'READY':
        record['dataset'] = dataset_matches(info, record['assets'], args.dataset_ref)
        record['status'] = 'DATASET_READY_VERIFIED'
        write_json(path, record)
        return record['dataset']
    return {'status': 'DATASET_CREATED_PENDING', 'dataset_ref': args.dataset_ref, **asset_binding(record['assets'])}


def upload(args, backend):
    path = state_file(args, 'upload.json')
    resume = getattr(args, 'resume_upload', False)
    if resume:
        require(path.exists(), 'resume_upload_intent_required')
    assets = inspect_assets(args.assets_dir)
    if path.exists():
        prior = load_upload(args)
        require(asset_binding(prior['assets']) == asset_binding(assets), 'upload_assets_changed')
        info = backend.dataset_info(args.dataset_ref)
        if info is not None:
            verified = dataset_matches(info, assets, args.dataset_ref)
            prior.update(status='DATASET_READY_VERIFIED', dataset=verified)
            write_json(path, prior)
            return verified
        if not resume:
            raise FinishError('ambiguous_upload_reconcile_required')
        require(prior.get('status') == 'UPLOAD_STARTED', 'resume_upload_started_intent_required')
        staging, metadata_sha = _resume_staging(args, prior, assets)
        require(backend._owned_dataset_absent(args.dataset_ref), 'resume_owned_absence_unproven')
        history = prior.get('resume_history', [])
        require(isinstance(history, list) and len(history) < 100 and all(isinstance(item, dict) for item in history),
                'resume_history_invalid')
        resumed_at = now()
        prior['resume_history'] = [*history, {'resumed_at_utc': resumed_at, 'prior_status': 'UPLOAD_STARTED',
            'owned_target_absent_verified': True, 'existing_staging_hardlinks_verified': True,
            'dataset_metadata_sha256': metadata_sha, 'archive_sha256': assets['archive_sha256']}]
        prior['dataset_metadata_sha256'] = metadata_sha
        prior['assets']['archive_entity'] = assets['archive_entity']
        # Retain original started_at_utc and all pre-existing reconciliation
        # fields. The original intent remains UPLOAD_STARTED until actual API
        # create success; another interrupted resume remains explicitly gated.
        write_json(path, prior)
        return _create_from_staging(args, backend, staging, prior, path)
    metadata = _dataset_metadata(args)
    require(backend.dataset_info(args.dataset_ref) is None, 'new_dataset_ref_required')
    staging = private_directory(Path(args.work_dir) / 'upload')
    require(not any(staging.iterdir()), 'upload_staging_not_empty')
    for name in (ARCHIVE, WRAPPER):
        source = regular(Path(args.assets_dir) / name, private=True)
        before_link = entity(source)
        os.link(source, staging / name)  # No copy fallback, no ZIP extraction/rebuild.
        require(os.path.samefile(source, staging / name), 'hardlink_required')
        require(entity(source)[:4] == before_link[:4], 'asset_changed_during_link')
    assets['archive_entity'] = list(entity(Path(args.assets_dir) / ARCHIVE))
    write_json(staging / 'dataset-metadata.json', metadata, create=True)
    record = {'status': 'UPLOAD_STARTED', 'dataset_ref': args.dataset_ref, 'started_at_utc': now(), 'assets': assets,
        'dataset_metadata_sha256': sha256(staging / 'dataset-metadata.json')}
    write_json(path, record, create=True)
    return _create_from_staging(args, backend, staging, record, path)


def push(args, backend):
    path = state_file(args, 'push.json')
    if path.exists():
        return {key: load_push(args)[key] for key in ('status', 'kernel_ref', 'kernel_version', 'code_sha256')}
    uploaded = load_upload(args)
    dataset = dataset_matches(backend.dataset_info(args.dataset_ref), uploaded['assets'], args.dataset_ref)
    require(type(args.session_timeout_seconds) is int and 60 <= args.session_timeout_seconds <= 32400, 'explicit_session_timeout_required')
    quota = backend.quota()
    require(math.isfinite(quota['available_seconds']) and quota['available_seconds'] >= args.session_timeout_seconds,
            'insufficient_actual_gpu_quota')
    source = regular(args.notebook)
    notebook = json.loads(source.read_text())
    require(notebook.get('metadata', {}).get('gpu') is True, 'notebook_gpu_metadata_missing')
    code = code_sha256(notebook)
    staging = private_directory(Path(args.work_dir) / 'kernel')
    require(not any(staging.iterdir()), 'kernel_staging_not_empty')
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []; cell['execution_count'] = None
    write_json(staging / 'stage3_offline_submission.ipynb', notebook, create=True)
    metadata = {'id': args.kernel_ref, 'title': 'CASMI26 Stage3 Five Fold GPU Ensemble',
        'code_file': 'stage3_offline_submission.ipynb', 'language': 'python', 'kernel_type': 'notebook',
        'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [args.dataset_ref], 'competition_sources': [COMPETITION], 'kernel_sources': []}
    write_json(staging / 'kernel-metadata.json', metadata, create=True)
    record = {'status': 'PUSH_STARTED', 'kernel_ref': args.kernel_ref, 'dataset_ref': args.dataset_ref,
        'dataset_version': dataset['dataset_version'], 'code_sha256': code,
        'bundle_manifest_sha256': uploaded['assets']['bundle_manifest_sha256'], 'archive_sha256': uploaded['assets']['archive_sha256'],
        'session_timeout_seconds': args.session_timeout_seconds, 'started_at_utc': now()}
    write_json(path, record, create=True)
    result = backend.push(staging, args.session_timeout_seconds)
    require(result['ref'] == args.kernel_ref and type(result['version']) is int and result['version'] > 0, 'kernel_push_identity_invalid')
    record.update(status='KERNEL_PUSHED', kernel_version=result['version'], pushed_at_utc=now())
    write_json(path, record)
    return {key: record[key] for key in ('status', 'kernel_ref', 'kernel_version', 'code_sha256', 'bundle_manifest_sha256')}


def status(args, backend):
    result = {'checked_at_utc': now()}
    if state_file(args, 'upload.json').exists():
        uploaded = load_upload(args)
        info = backend.dataset_info(args.dataset_ref)
        result['dataset_ref'] = args.dataset_ref
        result['dataset_status'] = info['status'] if info else 'NOT_FOUND'
        if info and info['status'] == 'READY':
            result['dataset'] = dataset_matches(info, uploaded['assets'], args.dataset_ref)
    if state_file(args, 'push.json').exists():
        pushed = load_push(args)
        result.update(kernel_ref=pushed['kernel_ref'], kernel_version=pushed['kernel_version'])
        result['kernel'] = backend.kernel_status(pushed['kernel_ref'], pushed['kernel_version'])
    if state_file(args, 'submission.json').exists():
        submitted = read_json(state_file(args, 'submission.json'))
        require(submitted.get('status') == 'CODE_SUBMITTED', 'ambiguous_submission_reconcile_required')
        result['submission'] = backend.submission_info(submitted['submission_ref'])
    write_json(state_file(args, 'latest_status.json'), result)
    return result


def validate_output(report, csv_path, pushed):
    fast_public = report.get('status') == FAST_PUBLIC_STATUS
    require(report.get('status') in ('STAGE3_OFFLINE_INFERENCE_COMPLETED', FAST_PUBLIC_STATUS)
        and report.get('model_scope') == '5fold_ensemble'
        and type(report.get('test_molecules')) is int and report['test_molecules'] == 400, 'real_400_report_required')
    scope = {}
    if fast_public:
        # Only this exact public test may use three real queries plus explicit
        # fallback rows. A rerun or changed test must provide full inference.
        require(type(report.get('actual_inference_molecules')) is int
            and report['actual_inference_molecules'] == PUBLIC_SMOKE_MOLECULES
            and type(report.get('fallback_molecules')) is int
            and report['fallback_molecules'] == 400 - PUBLIC_SMOKE_MOLECULES
            and report.get('actual_400_inference_executed') is False, 'public_smoke_counts_invalid')
        gate = report.get('public_commit_gate')
        require(isinstance(gate, dict)
            and gate.get('actual_test_sha256') == PUBLIC_TEST_SHA256
            and gate.get('expected_public_test_sha256') == PUBLIC_TEST_SHA256
            and gate.get('kaggle_is_competition_rerun') is False
            and gate.get('public_test_hash_matched') is True, 'public_smoke_gate_invalid')
        smoke_sha = report.get('smoke_inference_report_sha256')
        require(isinstance(smoke_sha, str) and SHA.fullmatch(smoke_sha) is not None,
            'public_smoke_report_binding_invalid')
        timing = {}
        for key in ('cold_start_seconds', 'inference_loop_elapsed_seconds',
                'mean_inference_loop_seconds_per_query', 'estimated_400_inference_loop_seconds',
                'estimated_400_total_seconds'):
            value = report.get(key)
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                'public_smoke_timing_invalid')
            timing[key] = value
        require(timing['inference_loop_elapsed_seconds'] > 0, 'public_smoke_timing_invalid')
        mean = timing['inference_loop_elapsed_seconds'] / PUBLIC_SMOKE_MOLECULES
        expected = {'mean_inference_loop_seconds_per_query': mean,
            'estimated_400_inference_loop_seconds': mean * 400,
            'estimated_400_total_seconds': timing['cold_start_seconds'] + mean * 400}
        require(all(math.isclose(timing[key], value, rel_tol=1e-9, abs_tol=1e-6)
            for key, value in expected.items()), 'public_smoke_timing_formula_invalid')
        require(expected['estimated_400_total_seconds'] < 7200
            and report.get('estimated_400_under_two_hours') is True, 'public_smoke_runtime_health_failed')
        distribution = report.get('formula_ensemble_successful_models_distribution')
        require(type(report.get('formula_failure_queries')) is int and report['formula_failure_queries'] == 0
            and isinstance(distribution, dict) and set(distribution) == {'5'}
            and type(distribution['5']) is int and distribution['5'] == PUBLIC_SMOKE_MOLECULES,
            'public_smoke_formula_health_failed')
        scope = {'verification_scope': FAST_PUBLIC_STATUS, 'actual_inference_molecules': PUBLIC_SMOKE_MOLECULES,
            'fallback_molecules': 400 - PUBLIC_SMOKE_MOLECULES, 'actual_400_inference_executed': False,
            'public_test_sha256': PUBLIC_TEST_SHA256, 'smoke_inference_report_sha256': smoke_sha,
            **timing, 'estimated_400_under_two_hours': True,
            'runtime_estimate_scope': 'linear_three_query_extrapolation_not_guaranteed',
            'formula_failure_queries': 0, 'smoke_formula_all_five_models_successful': True}
    elif any(key in report for key in ('actual_inference_molecules', 'fallback_molecules',
            'actual_400_inference_executed', 'public_commit_gate', 'smoke_inference_report_sha256')):
        # Legacy full reports remain compatible; new explicit partial evidence
        # must never be accepted under the full-inference status.
        require(type(report.get('actual_inference_molecules')) is int and report['actual_inference_molecules'] == 400
            and type(report.get('fallback_molecules')) is int and report['fallback_molecules'] == 0
            and report.get('actual_400_inference_executed') is True, 'full_inference_counts_invalid')
    env = report.get('execution_environment', {})
    for key in ('fresh_python_process', 'cuda_available', 'system_cuda_torch_preserved', 'native_cuda_probe_passed'):
        require(env.get(key) is True, 'real_cuda_execution_required')
    require(env.get('python_target_executed') == '3.13' and env.get('cpu_only_torch') is False
        and env.get('torch_provider') == 'system_cuda' and env.get('inference_device') == 'cuda', 'cuda_provider_invalid')
    origins = env.get('module_origins_verified', {})
    require(set(origins) == MODULES and all(value is True for value in origins.values()), 'module_origin_proof_invalid')
    require(report.get('python_socket_network_blocked') is True and report.get('production_cv_blacklist_loaded') is False
        and report.get('kaggle_submitted') is False, 'inference_scope_invalid')
    proof = report.get('bundle_verification', {})
    require(proof.get('verified') is True and proof.get('model_scope') == '5fold_ensemble'
        and proof.get('bundle_manifest_sha256') == pushed['bundle_manifest_sha256'], 'executed_bundle_identity_mismatch')
    checks = report.get('submission_validation', {})
    require(checks.get('assertions_count') == 10 and checks.get('all_passed') is True
        and set(checks.get('assertions', {})) == ASSERTIONS
        and all(value is True for value in checks['assertions'].values()) and checks.get('molecules') == 400,
        'ten_actual_assertions_required')
    require(type(report.get('elapsed_seconds')) in (int, float) and math.isfinite(report['elapsed_seconds'])
        and 0 <= report['elapsed_seconds'] < 32400, 'actual_runtime_invalid')
    with regular(csv_path, private=True).open(newline='') as stream:
        rows = csv.DictReader(stream)
        require(rows.fieldnames == ['molecule_id', 'smiles'], 'csv_schema_invalid')
        values = list(rows)
    require(len(values) == 400 and len({row['molecule_id'] for row in values}) == 400, 'csv_400_unique_rows_required')
    count = 0
    for row in values:
        require(set(row) == {'molecule_id', 'smiles'} and all(isinstance(v, str) and v.strip() == v and v for v in row.values()), 'csv_empty_values')
        candidates = row['smiles'].split(';')
        require(1 <= len(candidates) <= 25 and all(value and value.strip() == value for value in candidates), 'csv_candidates_invalid')
        count += len(candidates)
    require(checks.get('candidates') == count, 'csv_report_candidate_count_mismatch')
    # Chemical identity and exact query-ID coverage are the ten actual worker
    # assertions, bound to this immutable version's verified source and outputs.
    # This standard-library controller does not pretend to rerun RDKit identity.
    return {'csv_sha256': sha256(csv_path), 'csv_bytes': Path(csv_path).stat().st_size,
        'test_molecules': 400, 'assertions_count': 10, 'elapsed_seconds': report['elapsed_seconds'], **scope}


def publish_verification_state(args, receipt_path):
    path = state_file(args, 'verification_state.json')
    expected = {'status': 'VERIFIED', 'verified_receipt_sha256': sha256(receipt_path)}
    if path.exists():
        require(read_json(path) == expected, 'verification_state_mismatch')
    else:
        write_json(path, expected, create=True)


def verify(args, backend):
    pushed = load_push(args)
    uploaded = load_upload(args)
    dataset = dataset_matches(backend.dataset_info(args.dataset_ref), uploaded['assets'], args.dataset_ref)
    require(dataset['dataset_version'] == pushed['dataset_version'], 'dataset_version_changed_since_push')
    require(backend.kernel_status(pushed['kernel_ref'], pushed['kernel_version'])['status'] == 'COMPLETE', 'kernel_not_complete')
    kernel_matches(backend.kernel_info(pushed['kernel_ref'], pushed['kernel_version']), pushed)
    destination = private_directory(Path(args.work_dir) / ('output-v' + str(pushed['kernel_version'])))
    receipt_path = state_file(args, 'verified.json')
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        require(receipt.get('status') == 'VERIFIED' and all(receipt.get(key) == pushed.get(key)
            for key in ('kernel_ref', 'kernel_version', 'dataset_ref', 'dataset_version',
                        'bundle_manifest_sha256', 'archive_sha256', 'code_sha256')), 'verification_receipt_invalid')
        require(sha256(destination / 'submission.csv') == receipt['csv_sha256']
            and sha256(destination / 'stage3_offline_inference_report.json') == receipt['report_sha256'], 'verified_outputs_changed')
        publish_verification_state(args, receipt_path)
        return receipt
    backend.download_outputs(pushed['kernel_ref'], pushed['kernel_version'], destination)
    # Only the exact top-level output names generated by the verified Notebook
    # are accepted, even if an API also returned a private execution log.
    csv_path, report_path = destination / 'submission.csv', destination / 'stage3_offline_inference_report.json'
    result = validate_output(read_json(report_path), csv_path, pushed)
    receipt = {'status': 'VERIFIED', 'verified_at_utc': now(), 'kernel_ref': pushed['kernel_ref'],
        'kernel_version': pushed['kernel_version'], 'dataset_ref': args.dataset_ref,
        'dataset_version': pushed['dataset_version'], 'bundle_manifest_sha256': pushed['bundle_manifest_sha256'],
        'archive_sha256': pushed['archive_sha256'], 'code_sha256': pushed['code_sha256'],
        'report_sha256': sha256(report_path), 'platform_private_gpu_internet_off_verified': True,
        'python_socket_audit_verified': True, 'native_external_network_isolation_retested_by_controller': False,
        'server_source_exact_version_verified': True, **result}
    write_json(receipt_path, receipt, create=True)
    publish_verification_state(args, receipt_path)
    return receipt


def submit(args, backend):
    receipt_path = state_file(args, 'verified.json')
    receipt = read_json(receipt_path)
    gate = read_json(state_file(args, 'verification_state.json'))
    require(gate.get('status') == 'VERIFIED' and gate.get('verified_receipt_sha256') == sha256(receipt_path)
        and receipt.get('status') == 'VERIFIED', 'true_verification_receipt_required')
    pushed = load_push(args)
    require(all(receipt.get(key) == pushed.get(key) for key in ('kernel_ref', 'kernel_version', 'dataset_ref',
        'dataset_version', 'bundle_manifest_sha256', 'archive_sha256', 'code_sha256')), 'verified_submission_binding_mismatch')
    destination = Path(args.work_dir) / ('output-v' + str(receipt['kernel_version']))
    require(sha256(destination / 'submission.csv') == receipt['csv_sha256']
        and sha256(destination / 'stage3_offline_inference_report.json') == receipt['report_sha256'], 'verified_outputs_changed')
    require(backend.kernel_status(receipt['kernel_ref'], receipt['kernel_version'])['status'] == 'COMPLETE', 'kernel_not_complete')
    kernel_matches(backend.kernel_info(receipt['kernel_ref'], receipt['kernel_version']), pushed)
    path = state_file(args, 'submission.json')
    if path.exists():
        prior = read_json(path)
        require(prior.get('status') == 'CODE_SUBMITTED', 'ambiguous_submission_reconcile_required')
        require(prior['verified_receipt_sha256'] == gate['verified_receipt_sha256'], 'submission_receipt_changed')
        return backend.submission_info(prior['submission_ref'])
    require(backend.limits()['allowed_now'] > 0, 'daily_submission_limit')
    record = {'status': 'SUBMIT_STARTED', 'kernel_ref': receipt['kernel_ref'], 'kernel_version': receipt['kernel_version'],
        'verified_receipt_sha256': gate['verified_receipt_sha256'], 'requested_at_utc': now()}
    if receipt.get('verification_scope') == FAST_PUBLIC_STATUS:
        record.update(verification_scope=FAST_PUBLIC_STATUS, actual_inference_molecules=PUBLIC_SMOKE_MOLECULES,
            fallback_molecules=400 - PUBLIC_SMOKE_MOLECULES, actual_400_inference_executed=False)
    write_json(path, record, create=True)
    description = ('Stage3 five-fold GPU ensemble; verified offline public smoke 3 actual, 397 fallback '
        if receipt.get('verification_scope') == FAST_PUBLIC_STATUS else
        'Stage3 five-fold GPU ensemble; verified offline runtime ')
    value = backend.submit(receipt['kernel_ref'], receipt['kernel_version'],
        description + gate['verified_receipt_sha256'][:12])
    require(type(value['ref']) is int and value['ref'] > 0, 'code_submission_rejected')
    record.update(status='CODE_SUBMITTED', submission_ref=value['ref'])
    write_json(path, record)
    return {**record, 'competition': COMPETITION}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--execute', action='store_true')
    common.add_argument('--work-dir', type=Path, default=PRIVATE / 'kaggle-finish')
    common.add_argument('--assets-dir', type=Path, default=PRIVATE / 'returned-assets')
    common.add_argument('--dataset-ref', default=DATASET)
    common.add_argument('--kernel-ref', default=KERNEL)
    common.add_argument('--notebook', type=Path, default=PROJECT / 'notebooks/stage3_offline_submission.ipynb')
    commands = root.add_subparsers(dest='command', required=True)
    for command in ('plan', 'upload', 'push', 'status', 'verify', 'submit'):
        p = commands.add_parser(command, parents=[common])
        if command == 'upload':
            p.add_argument('--license-name')
            p.add_argument('--resume-upload', action='store_true',
                help='Explicitly reconcile and resume the same interrupted UPLOAD_STARTED intent and SDK sessions')
        if command == 'push':
            p.add_argument('--session-timeout-seconds', type=int)
    return root


def run(args, backend=None):
    for ref in (args.dataset_ref, args.kernel_ref):
        require(re.fullmatch(OWNER + r'/casmi26-stage3-[a-z0-9-]+', ref) is not None, 'new_stage3_owner_ref_required')
    if not args.execute or args.command == 'plan':
        return {'status': 'OFFLINE_PLAN', 'operation': args.command, 'network_executed': False,
            'remote_write_executed': False, 'dataset_ref': args.dataset_ref, 'kernel_ref': args.kernel_ref,
            'competition': COMPETITION, 'requires_actual_return_archive': True,
            'archive_exists': (args.assets_dir / ARCHIVE).is_file(), 'wrapper_exists': (args.assets_dir / WRAPPER).is_file(),
            'archive_rebuilt_or_copied': False}
    os.umask(0o077)
    directory = private_directory(args.work_dir)
    # Official SDK resumable blob tokens stay under this private Cloud root.
    # Neither SDK temporary state nor this process ever receives AutoDL creds.
    tempfile.tempdir = str(private_directory(directory / 'sdk-temp'))
    with (directory / 'operation.lock').open('a') as lock:
        os.chmod(directory / 'operation.lock', 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FinishError('another_finish_operation_active') from None
        backend = backend or Backend()
        return globals()[args.command](args, backend)


def public_projection(result):
    # All public outputs are deliberately constructed aggregate facts. Raw API
    # responses are never accepted; nested statuses use the same allowlist.
    allowed = {'status', 'operation', 'network_executed', 'remote_write_executed', 'dataset_ref', 'dataset_version',
        'kernel_ref', 'kernel_version', 'competition', 'archive_sha256', 'archive_bytes', 'wrapper_sha256',
        'bundle_manifest_sha256', 'code_sha256', 'report_sha256', 'csv_sha256', 'csv_bytes', 'submission_ref',
        'public_score', 'layout', 'file_count', 'is_private', 'server_file_sizes_verified', 'server_file_hashes_verified',
        'requires_actual_return_archive', 'archive_exists', 'wrapper_exists', 'archive_rebuilt_or_copied',
        'checked_at_utc', 'dataset_status', 'dataset', 'kernel', 'submission', 'has_failure_message',
        'verified_at_utc', 'test_molecules', 'assertions_count', 'elapsed_seconds', 'requested_at_utc',
        'verified_receipt_sha256', 'platform_private_gpu_internet_off_verified', 'python_socket_audit_verified',
        'native_external_network_isolation_retested_by_controller', 'server_source_exact_version_verified'}
    allowed.update(('verification_scope', 'actual_inference_molecules', 'fallback_molecules',
        'actual_400_inference_executed', 'public_test_sha256', 'smoke_inference_report_sha256',
        'cold_start_seconds', 'inference_loop_elapsed_seconds', 'mean_inference_loop_seconds_per_query',
        'estimated_400_inference_loop_seconds', 'estimated_400_total_seconds', 'estimated_400_under_two_hours',
        'runtime_estimate_scope', 'formula_failure_queries', 'smoke_formula_all_five_models_successful'))
    return {key: public_projection(value) if isinstance(value, dict) else value
        for key, value in result.items() if key in allowed}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        # Suppress SDK progress/errors, which may otherwise include signed URLs
        # or raw response text. Final output below is an explicit projection.
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args)
        print(json.dumps(public_projection(result), sort_keys=True, allow_nan=False))
        return 0
    except Exception as error:
        output = {'status': 'FINISH_OPERATION_FAILED', 'error_class': type(error).__name__}
        if isinstance(error, FinishError):
            output['error_category'] = str(error)
        print(json.dumps(output, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
