"""Only parse/report/oracle logic is exercised; real CUDA proof is a remote task."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/probe_stage4_runtime.py'
spec=importlib.util.spec_from_file_location('stage4_baseline_probe',PATH)
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)


def test_parser_defaults_are_bounded_baseline_only(tmp_path):
    a=P.parser().parse_args(['--bundle-root',str(tmp_path/'bundle'),'--test-path',str(tmp_path/'test'), '--output',str(tmp_path/'proof.json')])
    assert a.queries==3 and a.candidate_limit==256 and a.parity_candidates==16
    assert P.validated_args(a) is a


@pytest.mark.parametrize('option,value',[('--queries','0'),('--candidate-limit','-1'),('--ppm','nan'),('--parity-candidates','0')])
def test_invalid_configuration_never_enters_a_cuda_run(tmp_path,option,value,capsys):
    output=tmp_path/'proof.json'
    code=P.main(['--bundle-root',str(tmp_path/'bundle'),'--test-path',str(tmp_path/'test'), '--output',str(output),option,value])
    assert code==1
    report=json.loads(output.read_text());assert report['smoke_passed'] is False
    assert report['stage4_formal_training_completed'] is False and report['freeform_error_redacted'] is True
    assert 'reason' not in report
    assert 'baseline_weights_execution_smoke_failed' in capsys.readouterr().out


def test_numeric_parity_records_real_differences_instead_of_changing_arrays():
    a=np.array([[.4,0.,0.,.1,.2],[.8,0.,0.,.2,.3]],dtype=np.float32)
    b=np.array([[.4002,.100001],[.8001,.200001]],dtype=np.float32)
    report=P.compare_reference([a],[b]);assert report['passed'] is True
    assert 1e-4<report['max_absolute_cosine_difference']<3e-4
    bad=b.copy();bad[0,0]+=.01
    assert P.compare_reference([a],[bad])['passed'] is False


@pytest.mark.parametrize('a,b',[(np.zeros((0,5)),np.zeros((0,2))),
    (np.zeros((1,5)),np.zeros((2,2))), (np.full((1,5),np.nan),np.zeros((1,2)))])
def test_no_empty_mismatched_or_nan_probe_can_report_pass(a,b):
    with pytest.raises(ValueError):P.compare_reference([a],[b])
