"""Small public contract tests; no private fixtures, launch or scientific run."""
import importlib.util
from pathlib import Path

import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
spec=importlib.util.spec_from_file_location('public_recovery_finalizer_v3',
    SCRIPTS/'stage5_recovery_finalizer_builder_v3.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def scope():
    return {'supported_numeric_claim':'Finite uncached parity and unchanged numerical path.',
        'error_boundary':'Explicit error injection checks propagation.',
        'unavailable_case':'Public counterexample does not identify a private failed request.',
        'old_contexts':'Historical producer receipts require new exact binding validation.',
        'training_or_indices_rebuilt':False,
        'full_CV_or_native400_or_Kaggle_success_claimed':False}

@pytest.fixture
def validate():
    def need(value,reason):
        if not value:raise ValueError(reason)
    namespace={'need':need}
    exec(compile(module.STRUCTURED_SCOPE_GUARD,'<public-scope-contract>','exec'),namespace)
    return namespace['r8_structured_scope_checks']

def test_bounded_structured_scope_preserves_historical_and_later_phase_limits(validate):
    value=scope();assert validate(value) is value

@pytest.mark.parametrize('change',[
    {'training_or_indices_rebuilt':True},
    {'full_CV_or_native400_or_Kaggle_success_claimed':0},
    {'supported_numeric_claim':' '},
    {'unreviewed_universal_parity':True},
])
def test_unbounded_or_ambiguous_scope_is_rejected(validate,change):
    value=scope();value.update(change)
    with pytest.raises(ValueError):validate(value)

def test_legacy_string_does_not_replace_six_field_scope(validate):
    with pytest.raises(ValueError):validate('legacy prose')

def test_exact_two_source_additions_remain_mandatory():
    v2=module.base()
    assert len(v2.R8_ADDITIONS)==2
    with pytest.raises(ValueError,match='exact_R8'):
        v2.additions({'r8_source_additions':{}})
