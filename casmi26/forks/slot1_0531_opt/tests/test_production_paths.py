import ast
import base64
import hashlib
import importlib.util
import json
import lzma
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location('stage6b_production_paths_tested', ROOT / 'production_paths.py')
paths = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paths
SPEC.loader.exec_module(paths)
ORIGINAL = ROOT / 'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb'


def _unpack(source):
    if not source.startswith('# Stage6B full-production routing'):
        return source
    payload = next(node.args[0].value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == 'b85decode')
    raw = lzma.decompress(base64.b85decode(payload))
    assert hashlib.sha256(raw).hexdigest() in source
    return raw.decode()


def test_mode_flag_enables_full_path_but_does_not_overwrite_platform_or_original_variable():
    source = "IS_RERUN = False\nselected = 'full' if IS_RERUN else 'smoke'\nvalue = globals().get('IS_RERUN')\nvalue2=scope['IS_RERUN']\n"
    result = paths.route_source(source)
    tree = ast.parse(result)
    assert tree.body[0].value.value is False
    assert result.count("environ.get('S6B_FULL_PRODUCTION_BENCHMARK')") == 3
    assert 'S6B_DEV_MODE' not in result
    assert "environ['KAGGLE_IS_COMPETITION_RERUN']" not in result


def test_optional_shared_view_routes_paths_but_none_preserves_all_original_file_resolutions():
    source = "COMP = next(iter([Path('/original')]))\na=glob.glob('/kaggle/input/**/test.parquet', recursive=True)\nb=list(Path('/kaggle/input').rglob('train.parquet'))\nc=find('sample_submission.csv')\nd=glob.glob('/kaggle/input/**/model.pt',recursive=True)\n"
    untouched = paths.route_source(source)
    assert '/kaggle/input/**/test.parquet' in untouched and "rglob('train.parquet')" in untouched
    view = '/kaggle/working/stage6b_shared_view'
    routed = paths.route_source(source, view)
    assert routed.count(view) == 4 and "glob.glob('/kaggle/input/**/model.pt'" in routed


def test_runtime_guard_allows_real_hidden_rerun_and_proves_unchanged_original_reference_file():
    source = paths.full_production_guard_source('/kaggle/working/stage6b_shared_view')
    ast.parse(source)
    assert "getenv('KAGGLE_IS_COMPETITION_RERUN')" in source
    assert "environ['KAGGLE_IS_COMPETITION_RERUN']" not in source
    assert 'samefile(_s6b_original_train, _s6b_view_train)' in source
    assert "file_digest(_s6b_stream, 'sha256')" in source
    assert '_s6b_view_ids == _s6b_current_ids' in source
    assert '== 400' not in source and 'S6B_DEV_MODE' not in source
    assert "environ.get('S6B_ORIGINAL_TEST_PATH'" in source
    assert "environ.get('S6B_SOURCE_TEST_SHA256')" in source
    assert "_s6b_original_test_sha != '2fa29c4" in source
    assert "'mode':'hidden_all' if _s6b_actual_hidden else 'full_public_benchmark'" in source


def test_exact_baseline_and_working_view_are_required():
    with pytest.raises(ValueError, match='Version 2'):
        paths.transform_notebook(b'{}')
    with pytest.raises(ValueError, match='working'):
        paths.full_production_guard_source('/kaggle/input/fake')


def test_preflight_preserves_official_mounts_allows_only_the_selected_view_and_rejects_others():
    original = (ROOT / 'inspection/frozen_pipeline_cells/cell_28.py').read_text()
    view = '/kaggle/working/stage6b_shared_view'
    patched = paths.patch_preflight_input_allowlist(original, view)
    function = next(node for node in ast.parse(patched).body if isinstance(node, ast.FunctionDef))
    predicate = next(node.test for node in function.body if isinstance(node, ast.Assert)
                     and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                     and node.test.left.id == 'comp')
    # Execute only the isolated allowlist predicate, never pipeline operations.
    expression = compile(ast.Expression(predicate), '<isolated-preflight-predicate>', 'eval')
    slug = 'enveda-CASMI26-molecule-id-mass-spectra'
    for comp, allowed in [(view, True), ('/kaggle/input/' + slug, True),
                          ('/kaggle/input/competitions/' + slug, True),
                          ('/kaggle/working/other_view', False), ('/tmp/unrelated', False)]:
        assert eval(expression, {'__builtins__': {}, 'os': os}, {'comp': comp, 'slug': slug}) is allowed
    assert paths.patch_preflight_input_allowlist(original, None) == original
    with pytest.raises(ValueError, match='allowlist anchor'):
        paths.patch_preflight_input_allowlist(original.replace('assert comp in {', 'assert comp not in {'), view)


def test_actual_fill_tracking_preserves_output_and_distinguishes_real_ccos_from_fills(tmp_path):
    import pandas as pd
    fixture = """promotion_audit = []
rows = []
for mid, final in candidates:
    if not final: final = ['CCO']
    rows.append((mid, ';'.join(final[:25])))
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
"""
    output = tmp_path / 'actual_fills.json'
    patched = paths.patch_actual_fallback_tracking(fixture, report_path=output)
    inputs = {'pd':pd, 'candidates':[('empty', []), ('real_ethanol', ['CCO'])],
              'samp':pd.DataFrame({'molecule_id':['empty','real_ethanol','missing']})}
    original_scope, patched_scope = dict(inputs), dict(inputs)
    # These are isolated synthetic fill fixtures, not baseline pipeline code.
    exec(compile(fixture, '<synthetic-original-fill-fixture>', 'exec'), original_scope)
    exec(compile(patched, '<synthetic-instrumented-fill-fixture>', 'exec'), patched_scope)
    assert original_scope['sub'].equals(patched_scope['sub'])
    report = json.loads(output.read_text())
    assert report['fallback_molecule_ids'] == ['empty','missing'] and report['count'] == 2
    assert report['branch_counts'] == {'empty_final_list':1,'sample_merge_missing':1}
    assert report['actual_fill_operations_observed'] and report['fresh_current_run_counters']
    assert len(patched_scope['sub']) == 3 and (patched_scope['sub'].smiles == 'CCO').all()
    # A later run must overwrite fresh counters, not read or reuse the old report.
    fresh = {'pd':pd,'candidates':[('real_ethanol',['CCO'])],
             'samp':pd.DataFrame({'molecule_id':['real_ethanol']})}
    exec(compile(patched, '<synthetic-fresh-fill-fixture>', 'exec'), fresh)
    assert json.loads(output.read_text())['count'] == 0


def test_actual_frozen_fill_anchors_are_preserved_and_changed_source_is_rejected():
    source = (ROOT / 'inspection/frozen_pipeline_cells/cell_43.py').read_text()
    patched = paths.patch_actual_fallback_tracking(source)
    ast.parse(patched)
    assert "final = ['CCO']" in patched
    assert "sub['smiles'] = sub['smiles'].fillna('CCO')" in patched
    assert 'baseline_fallback_actual.json' in patched
    with pytest.raises(ValueError, match='fill anchor'):
        paths.patch_actual_fallback_tracking(source.replace("    if not final: final = ['CCO']", "    if not final: final = ['CC']"))


def test_actual_baseline_nested_and_outer_full_modes_have_fresh_integrity_and_no_development_mask_hooks():
    before = ORIGINAL.read_bytes()
    original = json.loads(before)
    notebook, receipt = paths.transform_notebook(before, '/kaggle/working/stage6b_shared_view')
    assert ORIGINAL.read_bytes() == before and notebook['metadata'] == original['metadata']
    assert len(notebook['cells']) == 42 and not receipt['baseline_executed']
    assert not receipt['reference_masking_inserted'] and not receipt['query_identity_exclusions_applied']
    decoded_sources = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = _unpack(paths._text(cell))
            ast.parse(source)
            decoded_sources.append(source)
            assert 'S6B_DEV_MODE' not in source and 'import reference_masking' not in source
    body = _unpack(paths._text(notebook['cells'][7]))
    assignments = {}
    for node in ast.parse(body).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('FROZEN_B64','FROZEN_SHA256'):
            assignments[node.targets[0].id] = ast.literal_eval(node.value)
    raw = base64.b64decode(assignments['FROZEN_B64'])
    assert hashlib.sha256(raw).hexdigest() == assignments['FROZEN_SHA256']
    nested = json.loads(raw)
    assert "os.path.realpath('/kaggle/working/stage6b_shared_view')" in paths._text(nested['cells'][28])
    smoke = paths._text(nested['cells'][30])
    assert "environ.get('S6B_FULL_PRODUCTION_BENCHMARK')" in smoke
    assert 'reference_masking' not in paths._text(nested['cells'][36])
    assert 'extra_keys' not in paths._text(nested['cells'][36])
    assert "'added_rows': 751, 'added_keys': 469" in paths._text(nested['cells'][36])
    e160 = paths.decode_e160(paths._text(notebook['cells'][37]))
    assert "environ.get('S6B_FULL_PRODUCTION_BENCHMARK')" in e160
    c2 = paths._text(notebook['cells'][40])
    assert "environ.get('S6B_FULL_PRODUCTION_BENCHMARK')" in c2


def test_e160_c2_overrides_survive_routing_without_changing_the_original_baseline():
    before = ORIGINAL.read_bytes()
    original = json.loads(before)
    e160 = paths.decode_e160(paths._text(original['cells'][36])) + '\n_S6B_CAPTURE(dict(locals()))\n'
    c2 = paths._text(original['cells'][39]) + '\n_S6B_C2_CAPTURE(dict(locals()))\n'
    notebook, receipt = paths.transform_notebook(before, outer_source_overrides={36:paths._wrap_e160(e160),39:c2})
    assert '_S6B_CAPTURE(dict(locals()))' in paths.decode_e160(paths._text(notebook['cells'][37]))
    assert '_S6B_C2_CAPTURE(dict(locals()))' in paths._text(notebook['cells'][40])
    assert set(receipt['reviewed_outer_source_override_sha256']) == {'36','39'}
    with pytest.raises(ValueError, match='overrides'):
        paths.transform_notebook(before, outer_source_overrides={1:'print(1)'})
