"""Source/logic fixtures only: these tests never claim actual GPU execution."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).parents[1]


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,ROOT/filename)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


hooks=load('_s6b_prod_gate_test','fusion_hooks.py')
builder=load('_s6b_prod_builder_test','production_builder.py')
runtime=load('_s6b_prod_runtime_test','production_runtime.py')


def diagnostic_fixture():
    # Schema fixture, not an actual diagnostic receipt and not persisted as one.
    return {'format':'stage6b-stage5-topk-gpu-diagnostic-v1','status':'ACTUAL_GPU_DIAGNOSTIC_COMPLETED',
        'molecules':8,'candidates_per_molecule':25,'actual_neural_candidate_scores':200,
        'adapter_source_sha256':hashlib.sha256((ROOT/'ours_adapter.py').read_bytes()).hexdigest(),
        'bundle_manifest_sha256':builder.MANIFEST_SHA256,'truth_columns_read_into_query_features':False,
        'gpus':[{'device':f'cuda:{i}','name':'Tesla T4','actual_matmul_completed':True}for i in range(2)],
        'actual_gpu_forward_audit':[{'fold':f,'component':c,'forward_calls':1,
            'forward_calls_in_inference_mode':1,'forward_calls_without_cuda_autocast':1,
            'tensor_devices':['cuda:1'],'floating_parameter_dtypes':['torch.float32']}
            for f in range(5)for c in ('spectrum','molecular','formula')],
        'adapter_report':{'folds':list(range(5)),'molecules':8,'cuda_used':True,'catalogue_or_embedding_index_opened':False},
        'baseline_rankings_modified':False,'submission_csv_created':False,
        'CV_or_leaderboard_gain_claimed':False,'full400_runtime_measured':False}


def test_fixed_prior_activation_is_separate_from_any_cv_gate():
    report=diagnostic_fixture()
    receipt=hooks.require_fixed_prior_diagnostic(report,
        expected_adapter_sha256=report['adapter_source_sha256'],expected_manifest_sha256=builder.MANIFEST_SHA256)
    assert receipt['mode']=='fixed_prior_online_experiment'
    assert receipt['new_250_np_validation_waived_by_user']
    assert not receipt['validation_or_leaderboard_gain_claimed']
    with pytest.raises(ValueError,match='GPU diagnostic'):
        hooks.require_actual_validation({},policy=hooks.FusionPolicy(enabled=True,validation_mode='fixed_prior_online_experiment'))


@pytest.mark.parametrize('field,value', [('molecules',3),('actual_neural_candidate_scores',25),
    ('adapter_source_sha256','changed'),('CV_or_leaderboard_gain_claimed',True)])
def test_wrong_or_incomplete_diagnostic_cannot_activate(field,value):
    report=diagnostic_fixture();expected=report['adapter_source_sha256'];report[field]=value
    with pytest.raises(ValueError):
        hooks.require_fixed_prior_diagnostic(report,expected_adapter_sha256=expected,
            expected_manifest_sha256=builder.MANIFEST_SHA256)


@pytest.mark.parametrize('elapsed,blocked', [(3601.,False),(10801.,False),
    (31500.,False),(31500.001,True)])
def test_final_evidence_time_gate_is_525_minutes_only(elapsed,blocked):
    """Execute only the pure final time gate; no models, files or GPU are used."""
    tree=ast.parse(builder.FINAL)
    matches=[node for node in tree.body if isinstance(node,ast.If) and
        'whole_notebook_elapsed_seconds_at_final_evidence' in ast.unparse(node.test)]
    assert len(matches)==1
    validation={'all_passed':True,'submission_ready':True,
        'submission_status':'READY_FOR_AUTHORIZED_SUBMISSION','status':'ACTUAL_PRODUCTION_RUN_VERIFIED',
        'technical_execution_passed':True}
    scope={'_S6B_EVIDENCE':{'whole_notebook_elapsed_seconds_at_final_evidence':elapsed},
        '_S6B_VALIDATION':validation}
    exec(compile(ast.Module(body=matches,type_ignores=[]),'isolated_final_time_gate','exec'),scope)
    assert validation['submission_ready'] is (not blocked)
    assert validation['all_passed'] is (not blocked)
    assert validation['technical_execution_passed'] is True
    if blocked:
        assert validation['submission_status']=='FULL400_TIME_LIMIT_EXCEEDED'
        assert validation['blocked_reasons']==['final_evidence_wall_time_exceeded_31500_seconds']
    else:
        assert 'blocked_reasons' not in validation


def test_real_frozen_source_build_preserves_mounts_and_full_input_scope():
    baseline=(ROOT/'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes()
    metadata=json.loads((ROOT/'baseline/kernel-metadata.json').read_text())
    notebook,new_metadata,receipt=builder.build_notebook(baseline,metadata,diagnostic_fixture())
    assert new_metadata['id']==builder.KERNEL!=metadata['id']
    assert new_metadata['is_private']and new_metadata['enable_gpu']and not new_metadata['enable_internet']
    assert set(metadata['dataset_sources'])<set(new_metadata['dataset_sources'])
    assert metadata['kernel_sources']==new_metadata['kernel_sources']
    assert metadata['competition_sources']==new_metadata['competition_sources']
    assert len(notebook['cells'])==45
    original_intro=json.loads(baseline)['cells'][0]['source']
    original_intro=''.join(original_intro)if isinstance(original_intro,list)else original_intro
    assert original_intro in notebook['cells'][2]['source']
    for cell in notebook['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source'])if isinstance(cell['source'],list)else cell['source'])
    assert 'create_shared_view' in notebook['cells'][0]['source']
    assert 'new_250_np_validation_run' in notebook['cells'][-1]['source']
    assert 'run_id=_S6B_RUN_ID' in notebook['cells'][38]['source']
    assert len(json.dumps(notebook,separators=(',',':')).encode())<1_000_000
    assert receipt['status']=='SOURCE_BUILT_NOT_EXECUTED'
    assert not receipt['models_executed_by_builder']
    assert not receipt['competition_submission_performed']


def test_shared_pruned_view_preserves_original_reference_file_and_all_ids(tmp_path):
    pa=pytest.importorskip('pyarrow');pq=pytest.importorskip('pyarrow.parquet')
    official=tmp_path/'official';official.mkdir()
    (official/'train.parquet').write_bytes(b'original-reference-file')
    (official/'sample_submission.csv').write_text('molecule_id,smiles\nm,CCO\n')
    table=pa.table({'molecule_id':['m']*5,'spectrum_id':[str(i)for i in range(5)],'precursor_mz':[100.]*5})
    pq.write_table(table,official/'test.parquet')
    class QualityFixture:
        @staticmethod
        def prune_arrow_table(table):return table.take(pa.array([0,1,2,3])),{'fixture':True,'removed':1}
    report=runtime.create_shared_view(official,tmp_path/'view',quality_module=QualityFixture,expected_queries=1)
    assert report['actual_removed_spectra']==1 and report['all_current_molecule_ids_preserved']
    assert (tmp_path/'view/train.parquet').samefile(official/'train.parquet')
    assert not report['production_reference_identities_removed']
    assert report['application']=='actual_row_pruning_not_0.1_aggregation'


def test_production_request_projection_has_no_truth_features_and_stable_candidate_union(tmp_path):
    pa=pytest.importorskip('pyarrow');pq=pytest.importorskip('pyarrow.parquet')
    path=tmp_path/'test.parquet'
    pq.write_table(pa.table({'molecule_id':['m'],'spectrum_id':['s'],'precursor_mz':[100.],
        'normalized_smiles':['do-not-read-this-truth-field']}),path)
    cache={'query_order':['m'],'scored_candidates':{'m':['A','B']},
        'fc_candidates':{'m':['B','C']},'pre_e160_lists':{'m':['A','C']}}
    requests=runtime.requests_from_cache(cache,path,expected_queries=1)
    assert requests[0]['candidates']==[{'candidate_id':str(i),'smiles':s}for i,s in enumerate(['A','B','C'])]
    assert 'normalized_smiles'not in requests[0]['spectra'][0]
