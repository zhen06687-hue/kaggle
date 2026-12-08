import ast
import base64
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location('stage6b_validation_paths_tested', ROOT / 'validation_paths.py')
paths = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paths
SPEC.loader.exec_module(paths)


def test_synthetic_path_resolution_routes_all_three_names_without_changing_other_assets():
    source = '''import glob
from pathlib import Path
COMP = next(iter([Path('/old')]))
a = glob.glob('/kaggle/input/**/test.parquet', recursive=True)
b = list(Path('/kaggle/input').rglob('train.parquet'))
c = find('sample_submission.csv')
d = glob.glob('/kaggle/input/**/final_model.pt', recursive=True)
'''
    result = paths.route_source(source)
    tree = ast.parse(result)
    assert result.count(paths.DEFAULT_DEV_DIR) == 4
    assert "glob.glob('/kaggle/input/**/final_model.pt'" in result
    assert 'COMP =' in result
    assert not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == 'KAGGLE_IS_COMPETITION_RERUN' for t in n.targets) for n in ast.walk(tree))


def test_guard_is_development_only_and_never_sets_the_competition_rerun_environment():
    source = paths.development_guard_source()
    ast.parse(source)
    assert "getenv('KAGGLE_IS_COMPETITION_RERUN')" in source
    assert "environ['KAGGLE_IS_COMPETITION_RERUN']" not in source
    assert 'nunique() == 250' in source
    assert "'production_submission_allowed':False" in source


def test_explicit_development_flag_forces_full_branches_without_overwriting_original_mode():
    source = '''IS_RERUN = False
if not IS_RERUN:
    selected = 'smoke'
else:
    selected = 'full'
actual_mode = IS_RERUN
'''
    routed = paths.route_source(source)
    tree = ast.parse(routed)
    assignment = tree.body[0]
    assert isinstance(assignment.value, ast.Constant) and assignment.value.value is False
    assert "environ.get('S6B_DEV_MODE') == '1'" in routed
    assert "environ['KAGGLE_IS_COMPETITION_RERUN']" not in routed


def test_exact_baseline_and_development_directory_required():
    with pytest.raises(ValueError, match='Version 2'):
        paths.transform_notebook(b'{}')
    with pytest.raises(ValueError, match='working'):
        paths.development_guard_source('/kaggle/input/x')


def test_actual_frozen_notebook_transforms_without_executing_source_and_nested_hashes_match():
    original = (ROOT / 'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes()
    notebook, receipt = paths.transform_notebook(original)
    assert len(notebook['cells']) == 42
    assert receipt['input_routing_changes'] > 30
    assert not receipt['baseline_executed'] and not receipt['KAGGLE_IS_COMPETITION_RERUN_modified']
    assert not receipt['competition_submission_allowed']
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(paths._text(cell))
    # Outer compressed sources carry fresh hashes and the nested notebook is
    # independently committed by the updated FROZEN_SHA256/B64 assignment.
    wrapper = paths._text(notebook['cells'][7])
    tree = ast.parse(wrapper)
    payload = next(n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == 'b85decode')
    import lzma, hashlib
    decoded = lzma.decompress(base64.b85decode(payload)).decode()
    assert hashlib.sha256(decoded.encode()).hexdigest() in wrapper
    assignments = {}
    for node in ast.parse(decoded).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('FROZEN_B64', 'FROZEN_SHA256'):
            assignments[node.targets[0].id] = ast.literal_eval(node.value)
    raw = base64.b64decode(assignments['FROZEN_B64'])
    assert hashlib.sha256(raw).hexdigest() == assignments['FROZEN_SHA256']
    nested = json.loads(raw)
    assert len(nested['cells']) == 59
    assert paths.DEFAULT_DEV_DIR in paths._text(nested['cells'][4])
    assert paths.DEFAULT_DEV_DIR in paths._text(nested['cells'][26])


def test_reviewed_e160_c2_overrides_are_routed_and_callbacks_survive_static_transform():
    original = (ROOT / 'baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb').read_bytes()
    before = json.loads(original)
    e160 = paths._decode_e160(paths._text(before['cells'][36]))
    e160 += "\n_S6B_CAPTURE(dict(locals()))\n"
    override36 = paths._wrap_e160(e160)
    override39 = paths._text(before['cells'][39]) + "\n_S6B_C2_CAPTURE(dict(locals()))\n"
    notebook, receipt = paths.transform_notebook(original, outer_source_overrides={36: override36, 39: override39})
    decoded = paths._decode_e160(paths._text(notebook['cells'][37]))
    assert '_S6B_CAPTURE(dict(locals()))' in decoded
    assert paths.DEFAULT_DEV_DIR in decoded
    assert '_S6B_C2_CAPTURE(dict(locals()))' in paths._text(notebook['cells'][40])
    assert set(receipt['reviewed_outer_source_override_sha256']) == {'36', '39'}
    with pytest.raises(ValueError, match='overrides'):
        paths.transform_notebook(original, outer_source_overrides={0: 'print(1)'})


def test_reference_mask_runs_after_original_full_eligibility_checks_before_materialization():
    original = (ROOT / 'inspection/frozen_pipeline_cells/cell_36.py').read_text()
    patched = paths.patch_development_reference_cache(original)
    ast.parse(patched)
    assert "check(len(extra_meta) == pins['added_rows'] and len(used_keys) == pins['added_keys']" in patched
    assert patched.index('original_integrity_checks_passed=True') < patched.index('filter_external_extension(')
    assert patched.index('filter_external_extension(') < patched.index("target = Path(tempfile.mkdtemp(")
    assert "extra_keys.append(r['scorer_key'])" in patched
    assert "context=_s6b_reference_context" in patched
    assert "expected_extra_sids=[int(_r['sid']) for _r in extra_meta]" in patched
    assert "environ['S6B_REFERENCE_MASK_MODULE']" in patched
    assert "environ['S6B_REFERENCE_MASK_SOURCE_SHA256']" in patched
    assert "raise RuntimeError('Development external-reference" in patched
    # Provenance constants remain the original pins; no fabricated smaller count.
    assert "'added_rows': 751, 'added_keys': 469" in patched
    with pytest.raises(ValueError, match='anchor'):
        paths.patch_development_reference_cache(original.replace("'no eligible external references'", "'changed'"))


def test_apex_mask_runs_after_all_reference_arrays_have_been_indexed():
    original = (ROOT / 'inspection/cell_17_decoded.py').read_text()
    patched = paths.patch_development_apex_references(original)
    ast.parse(patched)
    assert patched.index('filter_reference_records(') > patched.index('Total references after Source C')
    assert patched.index('filter_reference_records(') < patched.index('  if not refs:')
    assert 'smiles_index=7' in patched
    assert "if os.environ.get('S6B_DEV_MODE') == '1':\n    raise" in patched
    assert 'mz_all[idx]' in patched and 'offsets2[idx]' in patched
