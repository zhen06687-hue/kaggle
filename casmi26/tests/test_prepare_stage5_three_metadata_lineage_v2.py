"""Exact actual 90-edge metadata correction; no science or full-gate claim."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest
import os

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
EVIDENCE_ROOT=os.getenv('CASMI26_STAGE5_CF_TYPING_EVIDENCE_ROOT')
pytestmark=pytest.mark.skipif(not EVIDENCE_ROOT, reason='Optional actual CF metadata evidence is not configured')
O=Path(EVIDENCE_ROOT or '/unconfigured-evidence')
s=importlib.util.spec_from_file_location('metadata_cf_typing_v2',SCRIPTS/'prepare_stage5_three_metadata_lineage_v2.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
T=O/'r8_three_metadata_lineage_actual_return_r1/stage5/provenance/r8-three-metadata-lineage-v1/source_context_actual.json'

def diagnosis():
    d=json.loads((O/'r8_formal4_full_code_parent_diagnosis_v3_actual_private.json').read_bytes())
    assert d['ok'] is True and d['returncode']==0
    return json.loads(d['stdout'])

def template():
    assert m.base().sha(T)==m.TEMPLATE_SHA
    d=m.base().read(T)
    for p in d['producers']:
        if p.get('receipt',{}).get('sha256') in m.CF_RECEIPTS:
            remote=Path(p['receipt']['path']);p['receipt']['path']=str(O/'source-context-packet-r3/evidence'/remote.parts[-2]/remote.name)
    return d

def test_actual_five_receipts_and_all_ninety_errors_get_only_precise_type_corrections():
    c=template();before=copy.deepcopy(c);items=m.corrections(c,T,diagnosis())
    assert c==before and len(items)==5
    assert sum(x['evidence_guard_count'] for x in items)==90
    assert sum(x['code_guard_count'] for x in items)==685
    for item in items:
        assert len(item['corrected_spec']['inputs'])==157
        assert item['corrected_spec']['receipt']==item['original_spec']['receipt']
        assert item['corrected_spec']['inputs'][:2]==item['original_spec']['inputs'][:2]
        assert item['corrected_spec']['priority']==39 and item['original_spec']['priority']==40
        assert set(x['guarded_reference_path'] for x in item['reclassified_guarded_references'])==set(m.GUARDED_REFERENCES)
        assert item['original_spec_sha256']==m.base().commitment(item['original_spec'])

def test_base853_is_preserved_and_expanded_a1_is_not_used_as_template():
    c=template();items=m.corrections(c,T,diagnosis());new=m.extend(c,items,{'path':'/diagnosis.json','sha256':'a'*64})
    assert new['producers'][:-5]==c['producers'] and new['inventories']==c['inventories']
    assert new['source_registry']==c['source_registry']
    assert new['stage5_metadata_lineage_recovery']==c['stage5_metadata_lineage_recovery']
    assert new['stage5_cf_guarded_reference_typing_recovery']['full388_gate_still_required'] is True

@pytest.mark.parametrize('change',['missing_edge','extra_edge','unresolved','wrong_context','different_parent'])
def test_diagnostic_history_cannot_authorize_unknown_or_changed_edges(change):
    d=diagnosis()
    if change=='missing_edge':d['invalid_code_parent_edges'].pop()
    elif change=='extra_edge':d['invalid_code_parent_edges'].append(copy.deepcopy(d['invalid_code_parent_edges'][0]))
    elif change=='unresolved':d['unresolved'].append({'unresolved':'fixture'})
    elif change=='wrong_context':d['original_context_sha256']='0'*64
    else:d['invalid_code_parent_edges'][0]['code_parent_sha256']='0'*64
    with pytest.raises(ValueError):m.corrections(template(),T,d)

def test_existing_priority_override_requires_new_explicit_reconciliation():
    c=template();items=m.corrections(c,T,diagnosis());c['producers'].append(items[0]['corrected_spec'])
    with pytest.raises(ValueError,match='one_original|competing'):m.corrections(c,T,diagnosis())
