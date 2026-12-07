"""Narrow control-only handling of one observed lossy Kaggle GET projection.

The GET's unversioned Dataset reference is retained verbatim. This does not
claim that GET exposed a version pin. The unchanged controller still verifies
the actual runtime's content hashes, full400 CUDA output, and submission CSV.
This module is not part of the sealed Source12 inference/training runtime.
"""
from pathlib import Path
import hashlib, json, types, uuid

FORMAT='casmi26-stage4-kernel-dataset-projection15-v1'
CONTROLLER_SHA='67007f7b32d98e4a1ad25733898ef8a6cd16528c44d87fa0819792b660b01ce6'
PUBLIC_SHA='cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5'
KERNEL='zgs6666/casmi26-stage4-np-ranking-gpu'
DATASET='zgs6666/casmi26-stage4-private-gpu-assets'
COMPETITION='enveda-CASMI26-molecule-id-mass-spectra'
KERNEL_ID=150187576
CODE_SHA='71dd990c89ac92803916742b2ddd57ced55a32bd8cfd4b7255bd256836075e1a'
MANIFEST_SHA='79fb63cd0cfd99add99af9e4623b9a60b4f5471ef7506b6b4032fa25f68c87ab'
INVENTORY_BINDING='05dc4a66f4e9342cc4306b0e047e3bc4d1f25bd74ccdfa12e095dccc7b538d49'
CONTROLLER_BINDING='b2060afc748f90f779c32132251a9c73f5f4a55b6a92b3600a8df7f68f6564aa'
RAW_GET_SHA='b104357124f1b361301b06d72fd6443d39c1e8800ca36269d1a8f41af50f8462'
DIFFERENCE_SHA='acf3102f49f0424c958688fb38f0afbe84474c44f5e3afffe24e1d823a3609b2'
ACCEPTED_SHA='5b5814493daa490f256114037ae7a2ab6e74d6daa13bb2c7b1e07faeb2fa46da'
BOUND_NOTEBOOK_SHA='72dc2d4a90f8179e5ee024828ca078bd63e3a131e97a5cc10d38e1020db6150b'

class ProjectionRejected(RuntimeError):pass
def need(ok,category):
    if not ok:raise ProjectionRejected(category)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def document(path,pin):
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path)==pin,'actual_pinned_projection_evidence_required')
    return json.loads(path.read_text())

def evidence(submit,*,raw_get_path,difference_path,accepted_path,bound_notebook_path):
    need(sha(submit.__file__)==CONTROLLER_SHA and sha(submit.P.__file__)==PUBLIC_SHA,'unchanged_source12_control_sources_required')
    raw=document(raw_get_path,RAW_GET_SHA)['response'];metadata=raw['metadata']
    need(metadata.get('datasetDataSources')==[DATASET]
         and metadata.get('isPrivate') is True and metadata.get('enableGpu') is True
         and metadata.get('enableInternet') is False
         and metadata.get('id')==KERNEL_ID and metadata.get('currentVersionNumber')==1
         and submit.canonical_kernel(metadata.get('ref'))==KERNEL
         and submit.code_sha(raw['blob']['source'])==CODE_SHA,'observed_raw_get_identity_and_explicit_booleans_required')
    difference=document(difference_path,DIFFERENCE_SHA)
    need(difference['info']['datasets']==[DATASET]
         and difference['expected']['datasets']==[DATASET+'/1']
         and difference['equalities'].get('datasets') is False
         and all(v is True for k,v in difference['equalities'].items() if k!='datasets'),
         'only_observed_dataset_projection_may_differ')
    accepted=document(accepted_path,ACCEPTED_SHA)
    need(accepted.get('kernelId')==KERNEL_ID and accepted.get('versionNumber')==1
         and submit.canonical_kernel(accepted.get('ref'),accepted.get('url'))==KERNEL
         and accepted.get('error') is None
         and all(accepted.get(k)==[] for k in ('invalidDatasetSources','invalidCompetitionSources',
              'invalidKernelSources','invalidModelSources','invalidTags')),'actual_successful_original_save_response_required')
    notebook=document(bound_notebook_path,BOUND_NOTEBOOK_SHA)
    need(submit.code_sha(notebook)==CODE_SHA and notebook.get('metadata',{}).get('gpu') is True,
         'actual_accepted_bound_notebook_required')
    return {'format':FORMAT,'controller_source_sha256':CONTROLLER_SHA,'publisher_source_sha256':PUBLIC_SHA,
        'raw_get_evidence_sha256':RAW_GET_SHA,'difference_evidence_sha256':DIFFERENCE_SHA,
        'accepted_response_sha256':ACCEPTED_SHA,'accepted_bound_notebook_sha256':BOUND_NOTEBOOK_SHA,
        'kernel_id':KERNEL_ID,'kernel_version':1,'raw_get_dataset_sources':[DATASET],
        'get_attached_version_field_exposed':False,'get_version_pin_claimed':False,
        'requested_dataset_source_reconstructed':DATASET+'/1',
        'request_fact_source':'reconstructed_from_executed_frozen670_and_original_controller_binding_not_wire_capture',
        'runtime_content_gate':'unchanged original actual manifest/source SHA + full400 CUDA + independent CSV checks + whole25'}

def install(control,submit,*,raw_get_path,difference_path,accepted_path,bound_notebook_path,audit_directory):
    facts=evidence(submit,raw_get_path=raw_get_path,difference_path=difference_path,
                   accepted_path=accepted_path,bound_notebook_path=bound_notebook_path)
    policy_sha=sha(__file__)
    need(control.binding_sha==CONTROLLER_BINDING and control.binding.get('kernel_ref')==KERNEL
         and control.binding.get('dataset_ref')==DATASET and control.binding.get('manifest_sha256')==MANIFEST_SHA
         and control.binding.get('code_sha256')==CODE_SHA and control.binding.get('expected_base_version') is None,
         'original_accepted_controller_binding_required')
    need(control.publisher.manifest.get('dataset_ref')==DATASET
         and control.publisher.manifest.get('bundle_manifest_sha256')==MANIFEST_SHA
         and len(control.publisher.manifest.get('assets',[]))==123
         and submit.P.binding(control.publisher.manifest)==INVENTORY_BINDING,'exact_original123_release_inventory_required')
    state=control._load();push=state.get('push',{})
    need(push.get('kernel_id')==KERNEL_ID and push.get('kernel_version')==push.get('expected_version')==1
         and push.get('dataset_version')==1 and push.get('expected_base_version') is None
         and push.get('status')=='KERNEL_PUSHED','existing_successfully_saved_kernel1_required_no_repush')
    original=control._kernel_matches
    need(original.__func__ is submit.Controller._kernel_matches,'original_comparator_required')
    def checked(self,info,version,dataset_version,kernel_id=None):
        # Every other representation/identity remains on the original strict
        # path. In particular, no Dataset list is synthesized or modified.
        eligible=(isinstance(info,dict) and info.get('datasets')==[DATASET]
            and type(version) is int and type(dataset_version) is int and version==dataset_version==1
            and type(info.get('kernel_id')) is int and info.get('kernel_id')==KERNEL_ID
            and type(info.get('version')) is int and info.get('version')==1 and info.get('code_sha256')==CODE_SHA
            and (kernel_id is None or type(kernel_id) is int and kernel_id==KERNEL_ID))
        if not eligible:return original(info,version,dataset_version,kernel_id)
        need(self._dataset(1)==1,'original_live_exact_dataset_v1_reconciliation_required')
        # Same original predicate, replacing ONLY the datasets comparison with
        # the composite evidence above; absent booleans are never defaulted.
        submit.require(info is not None and submit.canonical_kernel(info.get('ref'))==submit.KERNEL
            and submit.P.positive_id(info.get('version'))==version
            and submit.P.positive_id(info.get('kernel_id'))>0
            and (kernel_id is None or info['kernel_id']==kernel_id)
            and info.get('is_private') is True and info.get('enable_gpu') is True
            and info.get('enable_internet') is False
            and info.get('competitions')==[submit.COMPETITION]
            and info.get('kernels')==[] and info.get('models')==[]
            and info.get('code_sha256')==self.binding['code_sha256'],
            'exact_private_gpu_offline_kernel_version_mismatch')
        record={**facts,'policy_source_sha256':policy_sha,'live_original_dataset_reconciliation_version':1,
            'manifest_sha256':MANIFEST_SHA,'inventory_binding_sha256':INVENTORY_BINDING,
            'raw_get_info_dataset_sources_retained':list(info['datasets']),
            'dataset_version_claim_basis':'original create-v1/current exact v1 + reconstructed requested v1; GET is unversioned',
            'runtime_execution_proved_by_this_metadata_check':False}
        submit.P.write_json(Path(audit_directory)/('projection15-check-'+uuid.uuid4().hex+'_private.json'),record)
    control._kernel_matches=types.MethodType(checked,control)
    return facts
