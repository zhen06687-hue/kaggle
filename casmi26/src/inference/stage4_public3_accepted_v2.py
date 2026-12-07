"""Narrow continuation for the one actually accepted, renamed public3 v2.

Original Save request/response and controller journal remain immutable evidence.
No code path in this adapter may issue another NativeSave.
"""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path

OLD_REF = 'zgs6666/casmi26-stage4-np-ranking-gpu'
ACTUAL_REF = 'zgs6666/casmi26-stage4-public3-hidden-full-gpu'
ACTUAL_RAW_REF = '/' + ACTUAL_REF
ACTUAL_URL = 'https://www.kaggle.com/' + ACTUAL_REF
KERNEL_ID = 150187576
CODE_SHA = '363c552f4429c3dc39b126ba994ce4bfcf4efe0d4b46738e13db50bd339d9f22'
FORMAT = 'casmi26-stage4-public3-accepted-renamed-v2-v1'


def require(ok, category):
    if not ok:
        raise RuntimeError(category)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_accepted_event(C, original, *, journal_path, request_path, response_path, metadata_path, pins):
    paths = {'journal': Path(journal_path), 'request': Path(request_path),
        'response': Path(response_path), 'metadata': Path(metadata_path)}
    require(set(pins) == set(paths), 'all_four_actual_acceptance_evidence_pins_required')
    for name, path in paths.items():
        C.P.regular(path, owner_only=True)
        require(digest(path) == pins[name], 'accepted_event_actual_evidence_changed')
    state = original._load()  # Original EA5 binding, before changing its isolated logical ref.
    require(C.P.read_json(paths['journal']) == state and C.S.KERNEL == OLD_REF and state.get('binding_sha256') == original.binding_sha
        and state.get('format') == C.FORMAT and not state.get('verification') and not state.get('submission'),
        'unverified_original_public3_transaction_required')
    push = state.get('push', {})
    require(push.get('status') == 'PUSH_STARTED' and push.get('kernel_id') == KERNEL_ID
        and push.get('expected_base_version') == 1 and push.get('expected_version') == 2
        and push.get('dataset_version') == 1 and push.get('kernel_version') is None,
        'exact_original_once_only_v2_save_intent_required')
    recorded = C.P.read_json(paths['request']); request = recorded.get('request', {})
    require(recorded.get('code_sha256') == CODE_SHA == original.binding['code_sha256']
        and recorded.get('kernel_execution_type_numeric') == 1 and recorded.get('native_call_retried') is False
        and request.get('slug') == OLD_REF and request.get('kernelExecutionType') == 'SAVE_AND_RUN_ALL'
        and request.get('kernelType') == 'notebook' and request.get('language') == 'python'
        and request.get('isPrivate') is True and request.get('enableGpu') is True
        and request.get('enableTpu') is False and request.get('enableInternet') is False
        and request.get('datasetDataSources') == [C.S.DATASET + '/1']
        and request.get('competitionDataSources') == [C.S.COMPETITION]
        and request.get('kernelDataSources') == request.get('modelDataSources') == []
        and request.get('sessionTimeoutSeconds') == original.timeout
        and C.S.code_sha(request.get('text')) == CODE_SHA,
        'exact_original_native_save_request_required')
    response = C.P.read_json(paths['response'])
    require(type(response.get('kernelId')) is int and response['kernelId'] == KERNEL_ID
        and type(response.get('versionNumber')) is int and response['versionNumber'] == 2
        and response.get('ref') == ACTUAL_RAW_REF and response.get('url') == ACTUAL_URL
        and response.get('error') is None
        and all(response.get(key) == [] for key in ('invalidDatasetSources','invalidCompetitionSources',
            'invalidKernelSources','invalidModelSources','invalidTags')),
        'unique_real_renamed_v2_native_acceptance_required')
    actual = C.P.read_json(paths['metadata']); meta = actual.get('metadata', {})
    require(meta.get('ref') == ACTUAL_REF and type(meta.get('id')) is int and meta['id'] == KERNEL_ID
        and type(meta.get('currentVersionNumber')) is int and meta['currentVersionNumber'] == 2
        and meta.get('kernelType') == 'notebook' and meta.get('language') == 'python'
        and meta.get('isPrivate') is True and meta.get('enableGpu') is True and meta.get('enableInternet') is False
        and meta.get('datasetDataSources') == [C.S.DATASET]
        and meta.get('competitionDataSources') == [C.S.COMPETITION]
        and meta.get('kernelDataSources') == meta.get('modelDataSources') == []
        and C.S.code_sha(actual.get('blob', {}).get('source')) == CODE_SHA,
        'independent_actual_renamed_v2_metadata_required')
    return {'format': 'casmi26-public3-actual-accepted-rename-evidence-v1',
        'logical_original_ref': OLD_REF, 'actual_canonical_ref': ACTUAL_REF,
        'actual_provider_raw_ref': ACTUAL_RAW_REF, 'actual_provider_raw_url': ACTUAL_URL,
        'kernel_id': KERNEL_ID, 'kernel_version': 2, 'dataset_version': 1,
        'code_sha256': CODE_SHA, 'manifest_sha256': C.MANIFEST_SHA,
        'old_binding_sha256': original.binding_sha, 'evidence_sha256': dict(pins),
        'evidence_paths': {name: str(path) for name, path in paths.items()},
        'dataset_version_get_field_absent': True, 'get_claims_version_pin': False,
        'new_native_save_allowed': False, 'verification_or_submission_claimed': False}


def continuation_classes(C, evidence):
    """Mutate only this explicitly isolated EA5/670 module instance."""
    require(C.S.KERNEL == OLD_REF and evidence['actual_canonical_ref'] == ACTUAL_REF,
        'fresh_isolated_original_controller_required')
    original_canonical = C.S.canonical_kernel
    def canonical(value, url=None):
        if value in (ACTUAL_REF, ACTUAL_RAW_REF) and url in (None, ACTUAL_URL):
            return ACTUAL_REF
        return original_canonical(value, url)
    C.S.KERNEL = ACTUAL_REF
    C.S.canonical_kernel = canonical

    class AcceptedBackend(C.OfficialBackend):
        def push(self, *args, **kwargs):
            raise RuntimeError('accepted_v2_forbids_every_native_save')

    class AcceptedController(C.SmokeController):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.accepted_evidence = copy.deepcopy(evidence)
            self.binding.update(accepted_v2_adapter_sha256=digest(__file__),
                accepted_rename_evidence_sha256=C.P.binding(evidence),
                logical_original_kernel_ref=OLD_REF, actual_canonical_kernel_ref=ACTUAL_REF,
                immutable_accepted_kernel_id=KERNEL_ID, immutable_accepted_kernel_version=2)
            self.binding_sha = C.P.binding(self.binding)
        def plan(self):
            value = super().plan()
            value.update(status='OFFLINE_ACCEPTED_RENAMED_V2_CONTINUATION_PLAN',
                actual_canonical_ref=ACTUAL_REF, original_requested_ref=OLD_REF,
                native_save_allowed=False, existing_version_only=True)
            return value
        def _load(self):
            require(self.journal.exists(), 'explicit_local_accepted_v2_migration_required')
            state = C.P.read_json(self.journal)
            require(state.get('format') == FORMAT and state.get('binding_sha256') == self.binding_sha
                and state.get('accepted_rename_evidence_sha256') == C.P.binding(self.accepted_evidence),
                'accepted_v2_continuation_binding_changed')
            return state
        def migrate(self):
            C.P.private_dir(self.work_dir)
            lock = self.work_dir / 'operation.lock'
            require(not lock.is_symlink(), 'symlink_operation_lock')
            with lock.open('a') as stream:
                lock.chmod(0o600); fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if self.journal.exists():
                    return self.public_state(self._load())
                for name, source in self.accepted_evidence['evidence_paths'].items():
                    source = Path(source); pin = self.accepted_evidence['evidence_sha256'][name]
                    require(digest(source) == pin, 'accepted_evidence_changed_before_migration')
                    target = self.work_dir / {'journal':'original_controller_journal_private.json',
                        'request':'actual_save_request_before_call_private.json','response':'actual_push_response_private.json',
                        'metadata':'independent_actual_renamed_v2_metadata_private.json'}[name]
                    require(not target.is_symlink(), 'symlink_migrated_evidence_forbidden')
                    if not target.exists():
                        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                        with os.fdopen(fd, 'wb') as output:
                            output.write(source.read_bytes()); output.flush(); os.fsync(output.fileno())
                    require(digest(target) == pin, 'migrated_actual_raw_evidence_changed')
                C.P.write_json(self.work_dir / 'accepted_rename_evidence_private.json', self.accepted_evidence)
                state = {'format': FORMAT, 'binding_sha256': self.binding_sha, 'created_at_utc': C.S.now(),
                    'accepted_rename_evidence_sha256': C.P.binding(self.accepted_evidence),
                    'push': {'status':'ACCEPTED_V2_UNRECONCILED','dataset_version':1,'expected_base_version':1,
                        'expected_version':2,'kernel_version':2,'kernel_id':KERNEL_ID,
                        'provider_accepted_response_sha256':self.accepted_evidence['evidence_sha256']['response'],
                        'native_save_performed_by_this_controller':False}}
                self._save(state)
                return self.public_state(state)
        def push(self):
            raise RuntimeError('accepted_v2_forbids_every_native_save')
        def public_state(self, state):
            value = super().public_state(state)
            value.update(logical_original_kernel_ref=OLD_REF, actual_canonical_kernel_ref=ACTUAL_REF,
                resumed_existing_accepted_version=True, new_native_save_allowed=False)
            return value
    return AcceptedController, AcceptedBackend
