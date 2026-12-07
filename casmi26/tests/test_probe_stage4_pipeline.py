"""CPU fixtures test the diagnostic protocol; none claim an actual GPU run."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/probe_stage4_pipeline.py'
spec=importlib.util.spec_from_file_location('stage4_pipeline_probe',PATH)
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)


def arguments(tmp_path,extra=()):
    return P.parser().parse_args(['--bundle-root',str(tmp_path/'bundle'),'--test-path',str(tmp_path/'test'),
        '--output',str(tmp_path/'report.json'),'--baseline-purpose',P.BASELINE_PURPOSE,*extra])


def test_parser_requires_explicit_old_weight_baseline_and_has_no_candidate_cap(tmp_path):
    args=arguments(tmp_path)
    assert P.validate_args(args)is args and args.queries==3 and args.formula_workers==4
    assert args.fingerprint_pos_weight==1 and not hasattr(args,'candidate_limit')
    with pytest.raises(SystemExit):P.parser().parse_args(['--bundle-root','x','--test-path','x','--output','x'])


def test_probe_rejects_missing_actual_membership_or_disagreeing_model_sources(tmp_path):
    args=arguments(tmp_path)
    with pytest.raises(ValueError,match='Explicit --training-membership'):
        P.load_probe_membership(args,[],None,None)
    args.training_membership=tmp_path/'not-read'
    models=[{'retriever':{'metadata_sha256':'a'*64},'formula':{'metadata_sha256':'b'*64}}]
    with pytest.raises(ValueError,match='same clean metadata'):
        P.load_probe_membership(args,models,None,None)


@pytest.mark.parametrize('option,value',[('--queries','0'),('--queries','400'),('--formula-workers','0'),
    ('--target-seconds','nan'),('--fingerprint-pos-weight','-1')])
def test_bad_probe_inputs_fail_without_scientific_or_gpu_execution(tmp_path,option,value,capsys):
    argv=['--bundle-root',str(tmp_path),'--test-path',str(tmp_path/'test'),'--output',str(tmp_path/'proof.json'),
        '--baseline-purpose',P.BASELINE_PURPOSE,option,value]
    assert P.main(argv)==1
    report=json.loads((tmp_path/'proof.json').read_text())
    assert report['probe_passed']is False and report['actual_400_inference_completed']is False
    assert report['competition_submission_ready']is False and report['freeform_error_redacted']
    assert 'reason'not in capsys.readouterr().out
    assert (tmp_path/'.proof.json.private_error.txt').stat().st_mode&0o777==0o600


def test_nested_phase_timing_retains_inclusive_counts_and_restores_real_function():
    timing=P.Timings();target=SimpleNamespace(function=lambda value:value+1)
    original=target.function;observed=[]
    with timing.wrap(target,'function','actual_call',lambda a,k,result:observed.append(result)):
        with timing.phase('whole_pipeline'):assert target.function(2)==3
    assert target.function is original and observed==[3]
    assert timing.phases['actual_call']['calls']==1
    assert timing.phases['whole_pipeline']['seconds']>=timing.phases['actual_call']['seconds']>=0
    with pytest.raises(ValueError):
        with timing.wrap(target,'function','failure'):
            raise ValueError('fixture')
    assert target.function is original


def test_400_extrapolation_is_explicit_estimate_and_target_does_not_forge_pass():
    report=P.timing_estimate(cold_start_seconds=100.,feature_seconds=90.,final_seconds=1.,molecules=3,target_seconds=180.)
    assert report['measured_probe_within_target']is False
    assert report['measured_end_to_end_seconds']==191.
    assert report['linear_400_estimate_seconds']==pytest.approx(100.+91.*400/3)
    assert report['estimate_only_not_actual_400_pass']is True and len(report['estimate_limitations'])==3
    with pytest.raises(ValueError):P.timing_estimate(cold_start_seconds=-1.,feature_seconds=1.,final_seconds=0.,molecules=3,target_seconds=180.)


def test_stage2_inventory_does_real_full_sha_and_forbids_path_escape(tmp_path):
    import hashlib
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    content=b'actual tiny mechanical asset';(tmp_path/'tiny.bin').write_bytes(content)
    (tmp_path/'manifest.json').write_text(json.dumps({'files':[{'name':'tiny.bin','size_bytes':len(content),
        'sha256':hashlib.sha256(content).hexdigest()}]}))
    verifier=OnceSHA256Verifier();digest=P._verify_stage2(verifier,tmp_path)
    assert len(digest)==64 and verifier.hash_reads==1 and verifier.bytes_hashed==len(content)
    (tmp_path/'tiny.bin').write_bytes(b'tampered')
    with pytest.raises(ValueError):P._verify_stage2(verifier,tmp_path)
    with pytest.raises(ValueError):P._safe_asset(tmp_path,'../outside')


def test_script_uses_the_shared_engine_and_never_a_fake_ranker():
    source=PATH.read_text()
    for required in ('pipeline.Stage4FeatureEngine(', 'EnsembleFormula(formulas', 'VirtualNPExpander(seeds',
                     'MetFragShield()', 'engine.build_features(groups', "pipeline._rank(features[query],'fixed_untrained_prior')"):
        assert required in source
    assert "'trained_lightgbm_used':False"in source
    assert "usage='test_deployment_only'"in source
    assert 'fit_production_ranker('not in source and 'fit_fold_ranker('not in source


def test_no_cuda_does_not_silently_run_a_cpu_pipeline(tmp_path,monkeypatch,capsys):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    args=arguments(tmp_path)
    assert P.main(['--bundle-root',str(args.bundle_root),'--test-path',str(args.test_path),
        '--output',str(args.output),'--baseline-purpose',P.BASELINE_PURPOSE])==1
    report=json.loads(args.output.read_text())
    assert report['error_class']=='RuntimeError'and report['probe_passed']is False
    assert report['actual_400_inference_completed']is False and 'CPU fallback'not in capsys.readouterr().out
