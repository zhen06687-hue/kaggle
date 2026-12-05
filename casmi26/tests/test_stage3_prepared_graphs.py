"""Mechanical prepared graph tensors equal the frozen legacy CPU graph adapter."""
from dataclasses import FrozenInstanceError,replace
import json
import pickle

import numpy as np
import pytest
import torch

from src.data import stage3_graph_cache as byte_cache
from src.data import stage3_prepared_graphs as prepared
from src.models import jestr_mist_retriever as model
from src.pipeline.stage3_evaluation import candidate_from_smiles


@pytest.fixture(autouse=True)
def isolated_disk_cache():
    model.configure_molecular_graph_disk_cache(None)
    yield
    model.configure_molecular_graph_disk_cache(None)


def candidates():
    return [candidate_from_smiles(smiles) for smiles in (
        'CCO','c1ccccc1','C=C(O)C','CC(C)=O',
        'CC(=O)[O-].[Na+]','C[Si](C)(C)C','[13CH3]CO','[He]')]


def equal_tensors(actual,expected):
    assert actual.keys()==expected.keys()
    for name in expected:
        assert actual[name].dtype==expected[name].dtype
        assert torch.equal(actual[name],expected[name]),name


def test_prepared_assembly_matches_original_for_salts_unknowns_isotopes_and_zero_edges():
    rows=candidates()
    cache=prepared.prepare_molecular_graph_features(rows)
    report=cache.report()
    assert report['candidate_inputs']==8 and report['unique_exact_smiles']==8
    assert report['allow_unknown_elements'] and not report['require_single_component']
    assert not report['learned_features'] and not report['fold_roles_used']
    # Arbitrary ordering, repeated rows and subsets preserve graph assignments.
    ordered=[rows[7],rows[4],rows[0],rows[5],rows[0],rows[6],rows[1]]
    reference=model.molecular_graph_batch([row.smiles for row in ordered])
    actual=prepared.assemble_prepared_graph_batch(ordered,cache)
    equal_tensors(actual,reference)
    # Every call owns its tensors; mutation cannot poison immutable graph bytes.
    actual['node_features'].fill_(99.)
    equal_tensors(prepared.assemble_prepared_graph_batch(ordered,cache),reference)


def test_exact_smiles_work_dedup_keeps_distinct_mass_tokens(monkeypatch):
    row=candidates()[0]
    override=replace(row,exact_mass=row.exact_mass+.002)
    original=model._immutable_molecular_features
    calls=[]
    def counted(*args):
        calls.append(args[0])
        return original(*args)
    counted.__wrapped__=original.__wrapped__
    monkeypatch.setattr(model,'_immutable_molecular_features',counted)
    cache=prepared.prepare_molecular_graph_features([row,row,override,row])
    assert calls==[row.smiles]
    assert cache.report()['candidate_inputs']==2
    assert cache.report()['unique_exact_smiles']==1
    assert cache.records[0].payload is cache.records[1].payload
    equal_tensors(prepared.assemble_prepared_graph_batch([override,row],cache),
                  model.molecular_graph_batch([row.smiles,row.smiles]))
    with pytest.raises(ValueError,match='not covered'):
        prepared.assemble_prepared_graph_batch([replace(row,exact_mass=row.exact_mass+.001)],cache)


def test_cached_assembly_calls_no_chemistry_or_graph_helpers(monkeypatch):
    from rdkit import Chem
    from src.chemistry import official_identity
    rows=candidates()[:3]
    cache=prepared.prepare_molecular_graph_features(rows)
    expected=model.molecular_graph_batch([row.smiles for row in rows])
    original=model._immutable_molecular_features
    def forbidden(*args,**kwargs):
        pytest.fail('Cached graph assembly must not call RDKit or graph helpers')
    forbidden.__wrapped__=original.__wrapped__
    monkeypatch.setattr(model,'_immutable_molecular_features',forbidden)
    monkeypatch.setattr(Chem,'MolFromSmiles',forbidden)
    monkeypatch.setattr(official_identity,'canonicalize_smiles_to_ik14',forbidden)
    equal_tensors(prepared.assemble_prepared_graph_batch(rows,cache),expected)


def test_pickle_merge_alignment_and_frozen_pickle_records():
    rows=candidates()
    left=prepared.prepare_molecular_graph_features(rows[:5])
    right=prepared.prepare_molecular_graph_features(rows[3:])
    restored=pickle.loads(pickle.dumps(left))
    assert restored==left
    with pytest.raises(FrozenInstanceError):
        restored.records=()
    with pytest.raises(TypeError):
        restored._lookup['bad']=None
    merged=prepared.merge_prepared_graphs([restored,right,left])
    assert merged.report()['candidate_inputs']==len(rows)
    equal_tensors(prepared.assemble_prepared_graph_batch(rows[::-1],merged),
                  model.molecular_graph_batch([row.smiles for row in rows[::-1]]))
    assert prepared.merge_prepared_graphs(merged) is merged


def test_wrong_input_key_and_payload_hash_are_rejected():
    rows=candidates()[:1]
    cache=prepared.prepare_molecular_graph_features(rows)
    with pytest.raises(ValueError,match='literal official identity'):
        prepared.prepare_molecular_graph_features([replace(rows[0],key='A'*14)])
    with pytest.raises(ValueError,match='not covered'):
        prepared.assemble_prepared_graph_batch([replace(rows[0],key='A'*14)],cache)
    record=cache.records[0]
    changed=replace(record,payload=record.payload[:-1]+bytes([record.payload[-1]^1]))
    with pytest.raises(ValueError,match='payload hash'):
        replace(cache,records=(changed,))
    with pytest.raises(ValueError,match='input key'):
        replace(cache,records=(replace(record,official_key='A'*14),))
    with pytest.raises(ValueError,match='record digest'):
        replace(cache,records_sha256='0'*64)


def test_source_schema_and_rdkit_bindings_are_checked_on_hits(monkeypatch):
    import rdkit
    rows=candidates()[:1]
    cache=prepared.prepare_molecular_graph_features(rows)
    binding=json.loads(cache.bindings_json)
    binding['graph_feature_schema']='oldschema'
    with pytest.raises(ValueError,match='source/schema/RDKit'):
        replace(cache,bindings_json=json.dumps(binding,sort_keys=True,separators=(',',':')))
    original=byte_cache.source_bindings
    def changed_source():
        return {**original(),'helper_source_sha256':'0'*64}
    monkeypatch.setattr(byte_cache,'source_bindings',changed_source)
    with pytest.raises(ValueError,match='source/schema/RDKit'):
        prepared.assemble_prepared_graph_batch(rows,cache)
    monkeypatch.setattr(byte_cache,'source_bindings',original)
    monkeypatch.setattr(rdkit,'__version__','changed')
    with pytest.raises(RuntimeError,match='required for official scoring'):
        prepared.assemble_prepared_graph_batch(rows,cache)


def test_policy_flags_are_bound_and_legacy_rejections_preserved():
    rows=candidates()
    strict=prepared.prepare_molecular_graph_features(rows[:1],require_single_component=True,
                                                    allow_unknown_elements=False)
    default=prepared.prepare_molecular_graph_features(rows[:1])
    with pytest.raises(ValueError,match='different source/policy'):
        prepared.merge_prepared_graphs([strict,default])
    with pytest.raises(ValueError,match='single-component'):
        prepared.prepare_molecular_graph_features([rows[4]],require_single_component=True)
    with pytest.raises(ValueError,match='unsupported graph element'):
        prepared.prepare_molecular_graph_features([rows[5]],allow_unknown_elements=False)
    with pytest.raises(ValueError,match='net-neutral'):
        prepared.prepare_molecular_graph_features([candidate_from_smiles('C[NH3+]')])
    with pytest.raises(ValueError,match='booleans'):
        prepared.prepare_molecular_graph_features(rows[:1],allow_unknown_elements=1)


def test_producer_can_use_verified_disk_bytes_without_calling_helper(tmp_path,monkeypatch):
    row=candidates()[0]
    schema=model.GRAPH_FEATURE_SCHEMA_VERSION
    features=model._immutable_molecular_features(row.smiles,False,True,schema)
    with byte_cache.GraphByteCache(tmp_path) as disk:
        disk.put(row.smiles,False,True,schema,features)
    model.configure_molecular_graph_disk_cache(tmp_path,read_only=True)
    original=model._immutable_molecular_features
    def forbidden(*args,**kwargs):
        pytest.fail('Verified graph disk hit must avoid the mechanical helper')
    forbidden.__wrapped__=original.__wrapped__
    monkeypatch.setattr(model,'_immutable_molecular_features',forbidden)
    cache=prepared.prepare_molecular_graph_features([row])
    assert cache.report()['candidate_inputs']==1
    assert model.molecular_graph_disk_cache_info()['hits']==1


def test_empty_inputs_and_aliases():
    empty=prepared.prepare_molecular_graph_features([])
    assert not empty.records
    assert not prepared.merge_prepared_graphs([]).records
    with pytest.raises(ValueError,match='At least one candidate'):
        prepared.assemble_prepared_graph_batch([],empty)
    rows=candidates()[:2]
    grouped=prepared.prepare_molecular_graphs([rows[:1],rows[1:]])
    equal_tensors(prepared.assemble_prepared_molecular_graphs(rows,grouped),
                  model.molecular_graph_batch([row.smiles for row in rows]))
    assert prepared.merge_prepared_molecular_graphs([grouped]).records==grouped.records
