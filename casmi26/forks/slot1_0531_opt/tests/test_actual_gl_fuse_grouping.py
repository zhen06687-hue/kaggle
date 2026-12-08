"""Optional real mounted-source checks, never a model or leaderboard test."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SHA = 'ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e'


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


@pytest.fixture
def actual():
    path=Path(os.getenv('S6B_ACTUAL_GL_FUSE_SOURCE',
        '/workspace/private-autodl/stage6b-operator/runtime-sources-readonly/glacier-fusion/gl_fuse.py'))
    if not path.is_file():
        pytest.skip('Actual upstream gl_fuse source is an optional private integration fixture')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    return load('_stage6b_actual_gl_fuse_tested',path)


@pytest.fixture
def hooks():
    return load('_stage6b_actual_group_hooks',ROOT/'fusion_hooks.py')


def test_actual_gl_fuse_proves_constant_group_dilution_is_avoided(actual,hooks):
    smis=['a','b','c','d','e'];formulas=['A','A','A','B','B']
    prior=[1/2,1/3,1/4,1/5,1/6]
    original=[{'a':-1.,'b':.1,'c':.6,'d':0.,'e':1.}]
    ours={'a':7.,'b':7.,'c':7.,'d':0.,'e':2.}
    policy=hooks.FusionPolicy(enabled=True,validation_mode='exploratory',negative_weight=.15)
    baseline=actual.rerank_multi(smis,None,prior,formulas,original,[1.],top_n=5)
    global_channels,global_weights,_=hooks.add_orthogonal_channel(smis,original,[1.],ours,
        has_forward_model=False,policy=policy)
    unsafe=actual.rerank_multi(smis,None,prior,formulas,global_channels,global_weights,top_n=5)
    audit={}
    grouped=hooks.rerank_with_orthogonal(smis,None,prior,formulas,original,[1.],ours=ours,
        has_forward_model=False,policy=policy,original_rerank=actual.rerank_multi,top_n=5,audit=audit)
    assert unsafe[:3]!=baseline[:3], 'This measured fixture must expose the real dilution risk'
    assert grouped[:3]==baseline[:3]
    assert audit=={'uninformative_groups_exact_baseline':1,'informative_groups_fused':1}


def test_actual_groupwise_noop_retains_native_ties_and_noncontiguous_slots(actual,hooks):
    smis=['a','b','c','d','e'];formulas=['A','B','A','B','A']
    prior=[1/2,1/3,1/4,1/5,1/6]
    original=[{'a':-1.,'b':1.,'c':.1,'d':0.,'e':.6},
              {'a':1.,'b':None,'c':0.,'d':None,'e':-1.}]
    baseline=actual.rerank_multi(smis,None,prior,formulas,original,[.6,.4],top_n=5)
    policy=hooks.FusionPolicy(enabled=True,validation_mode='exploratory',negative_weight=.15)
    grouped=hooks.rerank_with_orthogonal(smis,None,prior,formulas,original,[.6,.4],
        ours={s:7. for s in smis},has_forward_model=False,policy=policy,
        original_rerank=actual.rerank_multi,top_n=5)
    assert grouped==baseline
    assert {grouped[i] for i in [0,2,4]}=={0,2,4}
    assert {grouped[i] for i in [1,3]}=={1,3}
