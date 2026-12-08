"""Static full-production routing of the protected 0.531 source.

The benchmark flag is separate from Kaggle's real rerun environment. No input
identity exclusions, development truth, reference masking, API calls, model
changes, or execution occur here. Production input validation runs in the new
Notebook, after the caller's optional shared-view bootstrap.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
from pathlib import PurePosixPath
import zlib

BASELINE_SHA256 = 'ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a'
FILENAMES = frozenset(('train.parquet', 'test.parquet', 'sample_submission.csv'))
FULL_FLAG = 'S6B_FULL_PRODUCTION_BENCHMARK'
PUBLIC_TEST_SHA256 = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'


def _text(cell):
    value = cell.get('source', '')
    return ''.join(value) if isinstance(value, list) else value


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _checked_view(value):
    if value is None:
        return None
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or not path.is_relative_to('/kaggle/working'):
        raise ValueError('The shared test view must be under /kaggle/working')
    return str(path)


def _suffix(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        return _suffix(node.right)
    if isinstance(node, ast.Call) and len(node.args) == 1:
        return _suffix(node.args[0])
    return None


def _filename(node):
    value = _suffix(node)
    if value is None:
        return None
    name = value.replace('\\', '/').rsplit('/', 1)[-1]
    return name if name in FILENAMES else None


class _ProductionRouter(ast.NodeTransformer):
    def __init__(self, view, changes):
        self.view, self.changes = view, changes

    def _path(self, name=None, *, as_string=False):
        value = self.view + ('/' + name if name else '')
        self.changes.append({'kind': 'shared_input_path', 'file': name or '<directory>'})
        return ast.Constant(value) if as_string else ast.parse(f"__import__('pathlib').Path({value!r})", mode='eval').body

    def _full(self, expression):
        self.changes.append({'kind': 'explicit_full_production_branch', 'file': '<mode>'})
        flag = ast.parse(f"__import__('os').environ.get({FULL_FLAG!r}) == '1'", mode='eval').body
        return ast.BoolOp(op=ast.Or(), values=[flag, expression])

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id == 'IS_RERUN':
            return self._full(node)
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant) and node.slice.value == 'IS_RERUN':
            return self._full(node)
        return node

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if self.view is not None and node.name == 'locate_data_dir':
            position = int(bool(node.body and isinstance(node.body[0], ast.Expr)
                                and isinstance(node.body[0].value, ast.Constant)
                                and isinstance(node.body[0].value.value, str)))
            node.body.insert(position, ast.Return(value=self._path()))
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if self.view is not None and any(isinstance(target, ast.Name) and target.id == 'COMP' for target in node.targets):
            node.value = self._path()
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        func = node.func
        if (isinstance(func, ast.Attribute) and func.attr == 'get' and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'IS_RERUN'):
            return self._full(node)
        if self.view is None:
            return node
        if isinstance(func, ast.Attribute) and func.attr in ('glob', 'rglob') and node.args:
            name = _filename(node.args[0])
            if name:
                strings = isinstance(func.value, ast.Name) and 'glob' in func.value.id.lower()
                return ast.List(elts=[self._path(name, as_string=strings)], ctx=ast.Load())
        if isinstance(func, ast.Name) and node.args and ('locate' in func.id.lower() or func.id.lower().endswith('find')):
            for arg in reversed(node.args):
                if isinstance(arg, ast.Constant) and arg.value in FILENAMES:
                    return self._path(arg.value, as_string=func.id.lower().endswith('find'))
        return node


def route_source(source, test_view_dir=None, *, changes=None):
    changes = [] if changes is None else changes
    tree = _ProductionRouter(_checked_view(test_view_dir), changes).visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree) + '\n'
    compile(result, '<stage6b-full-production-source>', 'exec')
    return result


def patch_preflight_input_allowlist(source, test_view_dir):
    """Permit only this validated shared view in addition to both original mounts."""
    view = _checked_view(test_view_dir)
    if view is None:
        return source
    original = "    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n"
    if source.count(original) != 1:
        raise ValueError('Frozen exact competition-input allowlist anchor changed')
    replacement = ("    assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}', "
                   f"os.path.realpath({view!r})" + "}\n")
    return source.replace(original, replacement, 1)


def patch_actual_fallback_tracking(source, *, report_path='/kaggle/working/stage6b_production/baseline_fallback_actual.json'):
    """Observe the original two CCO fill operations without changing predictions."""
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Frozen actual-fallback fill anchor changed or became ambiguous')
        source = source.replace(old, new, 1)

    replace('promotion_audit = []\n',
        "# Fresh per-run instrumentation of actual baseline fill operations.\n"
        "_s6b_fallback_ids = set()\n"
        "_s6b_fallback_branches = {'empty_final_list': 0, 'sample_merge_missing': 0}\n"
        'promotion_audit = []\n')
    replace("    if not final: final = ['CCO']\n",
        "    if not final:\n"
        "        _s6b_fallback_ids.add(str(mid))\n"
        "        _s6b_fallback_branches['empty_final_list'] += 1\n"
        "        final = ['CCO']\n")
    replace("sub['smiles'] = sub['smiles'].fillna('CCO')\n",
        "_s6b_missing_mask = sub['smiles'].isna()\n"
        "_s6b_fallback_ids.update(sub.loc[_s6b_missing_mask, 'molecule_id'].astype(str))\n"
        "_s6b_fallback_branches['sample_merge_missing'] += int(_s6b_missing_mask.sum())\n"
        "sub['smiles'] = sub['smiles'].fillna('CCO')\n"
        "from pathlib import Path as _s6b_fallback_Path\n"
        "import json as _s6b_fallback_json\n"
        f"_s6b_fallback_report_path = _s6b_fallback_Path({str(report_path)!r})\n"
        "_s6b_fallback_report_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "_s6b_fallback_actual = {'format': 'stage6b-baseline-fallback-events-v1',\n"
        "    'fallback_molecule_ids': sorted(_s6b_fallback_ids), 'count': len(_s6b_fallback_ids),\n"
        "    'fallback_molecule_count': len(_s6b_fallback_ids), 'branch_counts': dict(_s6b_fallback_branches),\n"
        "    'actual_fill_operations_observed': True, 'fresh_current_run_counters': True,\n"
        "    'fill_value': 'CCO', 'scope': 'nested_frozen_cell43_two_actual_fill_points',\n"
        "    'later_ranking_may_recover_or_replace_filled_candidates': True,\n"
        "    'final_singleton_structure_count_is_a_different_measure': True}\n"
        "_s6b_fallback_report_path.write_text(_s6b_fallback_json.dumps(_s6b_fallback_actual, indent=2)+'\\n')\n")
    return source


def _decode_wrapper(source):
    if not source.startswith('# Upstream V66AG'):
        return None
    tree = ast.parse(source)
    values = [node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute) and node.func.attr == 'b85decode' and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)]
    if len(values) != 1:
        raise ValueError('Exactly one frozen wrapper payload is required')
    decoder = lzma.LZMADecompressor()
    raw = decoder.decompress(base64.b85decode(values[0]), max_length=5_000_001)
    if len(raw) > 5_000_000 or not decoder.eof or decoder.unused_data or _sha(raw) not in source:
        raise ValueError('Original frozen wrapper integrity failed')
    return raw.decode()


def _wrap(source, label):
    raw = source.encode()
    encoded = base64.b85encode(lzma.compress(raw)).decode()
    return (f'# Stage6B full-production routing of {label}; original preserved separately.\n'
            'import base64 as _s6b_b64, lzma as _s6b_lz, hashlib as _s6b_hash\n'
            f'_s6b_body = _s6b_lz.decompress(_s6b_b64.b85decode({encoded!r}))\n'
            f'assert _s6b_hash.sha256(_s6b_body).hexdigest() == {_sha(raw)!r}\n'
            f'exec(compile(_s6b_body.decode(), {label!r}, "exec"), globals())\n')


def decode_e160(source):
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == '_E160_CELL35_Z' for target in node.targets)]
    if not nodes:
        return None
    if len(nodes) != 1 or not isinstance(nodes[0].value, ast.Constant) or not isinstance(nodes[0].value.value, str):
        raise ValueError('One static E160 payload is required')
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(nodes[0].value.value), 5_000_001)
    if len(raw) > 5_000_000 or not decoder.eof or decoder.unused_data:
        raise ValueError('Bounded E160 payload required')
    return raw.decode()


def _wrap_e160(source):
    payload = base64.b64encode(zlib.compress(source.encode(), level=9)).decode()
    return ('# Stage6B full-production E160 source; original preserved separately.\n'
            'import base64 as _e160_b64, zlib as _e160_z\n'
            f'_E160_CELL35_Z = {payload!r}\n'
            'exec(compile(_e160_z.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode(),'
            ' "stage6b_full_production_e160.py", "exec"), globals())\n')


def _embedded_sources(source, view, changes):
    tree = ast.parse(source)
    assignments, modules, module_nodes = {}, {}, {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in ('MODULE_SHA256', 'FROZEN_SHA256', 'FROZEN_B64'):
            assignments[target.id] = ast.literal_eval(node.value)
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'MODULES':
            name = ast.literal_eval(target.slice)
            modules[name], module_nodes[name] = ast.literal_eval(node.value), node
    if modules:
        if set(modules) != set(assignments.get('MODULE_SHA256', {})):
            raise ValueError('Embedded helper roster and SHA ledger differ')
        for name, text in modules.items():
            if _sha(text.encode()) != assignments['MODULE_SHA256'][name]:
                raise ValueError('Original embedded helper source SHA mismatch')
            routed = route_source(text, view, changes=changes)
            if name == 'runner.py':
                routed = routed.replace("source_adaptations=[]", "source_adaptations=['stage6b-full-production-routing']")
                routed = routed.replace("mode='submission'", "mode='stage6b-full-production'")
            modules[name] = routed
            module_nodes[name].value = ast.Constant(routed)
        assignments['MODULE_SHA256'] = {name: _sha(text.encode()) for name, text in modules.items()}
    if 'FROZEN_B64' in assignments:
        raw = base64.b64decode(assignments['FROZEN_B64'])
        if _sha(raw) != assignments.get('FROZEN_SHA256'):
            raise ValueError('Original nested frozen Notebook SHA mismatch')
        nested = json.loads(raw)
        _transform_cells(nested, view, changes, nested=True)
        raw = (json.dumps(nested, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
        assignments.update(FROZEN_B64=base64.b64encode(raw).decode(), FROZEN_SHA256=_sha(raw))
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assignments:
            node.value = ast.parse(repr(assignments[node.targets[0].id]), mode='eval').body
    return ast.unparse(tree) + '\n'


def _embedded_analog(source, view, changes):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Attribute) and isinstance(node.iter.func.value, ast.Dict)):
            continue
        try:
            rows = ast.literal_eval(node.iter.func.value)
        except (ValueError, TypeError):
            continue
        if not rows or not all(isinstance(name, str) and isinstance(value, tuple) and len(value) == 2 for name, value in rows.items()):
            continue
        rewritten = {}
        for name, (expected, payload) in rows.items():
            decoder = lzma.LZMADecompressor()
            raw = decoder.decompress(base64.b85decode(payload), max_length=5_000_001)
            if len(raw) > 5_000_000 or not decoder.eof or decoder.unused_data or _sha(raw) != expected:
                raise ValueError('Original embedded analog source integrity failed')
            text = route_source(raw.decode(), view, changes=changes) if name.endswith('.py') else raw.decode()
            raw = text.encode()
            rewritten[name] = (_sha(raw), base64.b85encode(lzma.compress(raw)).decode())
        node.iter.func.value = ast.parse(repr(rewritten), mode='eval').body
    return ast.unparse(tree) + '\n'


def _transform_cells(notebook, view, changes, *, nested=False):
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        source = _text(cell)
        decoded = _decode_wrapper(source)
        body = source if decoded is None else decoded
        if nested and index == 28 and view is not None:
            body = patch_preflight_input_allowlist(body, view)
            changes.append({'kind':'exact_shared_view_preflight_allowlist', 'file':'<nested28>'})
        if nested and index == 43:
            body = patch_actual_fallback_tracking(body)
            changes.append({'kind':'actual_baseline_fill_event_tracking', 'file':'<nested43>'})
        e160 = decode_e160(body)
        if e160 is not None:
            body = _wrap_e160(route_source(e160, view, changes=changes))
        else:
            body = _embedded_sources(body, view, changes)
            if not nested and index == 31:
                body = _embedded_analog(body, view, changes)
            body = route_source(body, view, changes=changes)
        cell['source'] = _wrap(body, f'stage6b_full_production_cell_{index}.py') if decoded is not None else body
        cell['outputs'], cell['execution_count'] = [], None


def full_production_guard_source(test_view_dir=None):
    """The optional view may change spectra, never train/reference data or IDs."""
    view = _checked_view(test_view_dir)
    return f'''# Full-production benchmark: platform rerun flag is read, never overwritten.
import os as _s6b_os, json as _s6b_json, hashlib as _s6b_hash, time as _s6b_time
from pathlib import Path as _s6b_Path
import pandas as _s6b_pd
S6B_FULL_PRODUCTION_BENCHMARK = True
_s6b_os.environ['S6B_FULL_PRODUCTION_BENCHMARK'] = '1'
_s6b_input_started = _s6b_time.monotonic()
_s6b_original_comp = next((p for p in (
    _s6b_Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    _s6b_Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'),
    _s6b_Path('/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'))
    if all((p / name).is_file() for name in ('train.parquet','test.parquet','sample_submission.csv'))), None)
assert _s6b_original_comp is not None, 'Current official competition input is required'
_s6b_view = _s6b_original_comp if {view!r} is None else _s6b_Path({view!r})
assert all((_s6b_view / name).is_file() for name in ('train.parquet','test.parquet','sample_submission.csv'))
_s6b_original_train = _s6b_Path(_s6b_os.environ.get('S6B_ORIGINAL_TRAIN_PATH', str(_s6b_original_comp / 'train.parquet')))
_s6b_original_test = _s6b_Path(_s6b_os.environ.get('S6B_ORIGINAL_TEST_PATH', str(_s6b_original_comp / 'test.parquet')))
assert _s6b_original_train.is_absolute() and _s6b_original_test.is_absolute()
assert _s6b_os.path.samefile(_s6b_original_train, _s6b_original_comp / 'train.parquet')
assert _s6b_os.path.samefile(_s6b_original_test, _s6b_original_comp / 'test.parquet')
_s6b_view_train = _s6b_view / 'train.parquet'
assert _s6b_os.path.samefile(_s6b_original_train, _s6b_view_train), 'The shared view must retain the original training/reference file'
assert _s6b_original_train.stat().st_size == _s6b_view_train.stat().st_size
with _s6b_original_train.open('rb') as _s6b_stream:
    _s6b_train_sha = _s6b_hash.file_digest(_s6b_stream, 'sha256').hexdigest()
with _s6b_original_test.open('rb') as _s6b_stream:
    _s6b_original_test_sha = _s6b_hash.file_digest(_s6b_stream, 'sha256').hexdigest()
with (_s6b_view / 'test.parquet').open('rb') as _s6b_stream:
    _s6b_view_test_sha = _s6b_hash.file_digest(_s6b_stream, 'sha256').hexdigest()
_s6b_expected_source_sha = _s6b_os.environ.get('S6B_SOURCE_TEST_SHA256')
if _s6b_expected_source_sha is not None:
    assert _s6b_expected_source_sha == _s6b_original_test_sha, 'Pre-pruning official input binding changed'
_s6b_actual_hidden = bool(_s6b_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _s6b_original_test_sha != {PUBLIC_TEST_SHA256!r}
_s6b_current_ids = set(_s6b_pd.read_parquet(_s6b_original_test, columns=['molecule_id']).molecule_id.astype(str))
_s6b_view_ids = set(_s6b_pd.read_parquet(_s6b_view / 'test.parquet', columns=['molecule_id']).molecule_id.astype(str))
_s6b_sample = _s6b_pd.read_csv(_s6b_view / 'sample_submission.csv', dtype=str)
assert _s6b_view_ids == _s6b_current_ids and len(_s6b_sample) == len(_s6b_current_ids)
assert _s6b_sample.molecule_id.is_unique and set(_s6b_sample.molecule_id.astype(str)) == _s6b_current_ids
assert (_s6b_view / 'sample_submission.csv').read_bytes() == (_s6b_original_comp / 'sample_submission.csv').read_bytes()
_s6b_os.environ['CASMI_TEST_PATH'] = str(_s6b_view / 'test.parquet')
_s6b_os.environ['CASMI_SAMPLE_PATH'] = str(_s6b_view / 'sample_submission.csv')
_s6b_input_receipt = {{'format':'stage6b-full-production-input-v1',
    'mode':'hidden_all' if _s6b_actual_hidden else 'full_public_benchmark',
    'actual_competition_rerun':bool(_s6b_os.getenv('KAGGLE_IS_COMPETITION_RERUN')),
    'original_official_test_sha256':_s6b_original_test_sha, 'shared_test_view_sha256':_s6b_view_test_sha,
    'input_mode_decided_from_original_official_test_not_pruned_view':True,
    'all_current_molecule_ids_preserved':True, 'input_molecules':len(_s6b_current_ids),
    'train_reference_same_file':True, 'train_reference_size_bytes':_s6b_original_train.stat().st_size,
    'original_train_sha256':_s6b_train_sha, 'view_train_sha256':_s6b_train_sha,
    'train_hash_scope':'one actual shared file read after samefile verification',
    'input_check_seconds':_s6b_time.monotonic()-_s6b_input_started,
    'query_identity_exclusions_applied':False, 'reference_masking_applied':False}}
_s6b_Path('/kaggle/working/stage6b_production_input_receipt.json').write_text(_s6b_json.dumps(_s6b_input_receipt, indent=2)+'\\n')
print(_s6b_json.dumps(_s6b_input_receipt), flush=True)
del _s6b_current_ids, _s6b_view_ids, _s6b_sample
'''


def transform_notebook(baseline_bytes, test_view_dir=None, *, outer_source_overrides=None):
    if _sha(baseline_bytes) != BASELINE_SHA256:
        raise ValueError('The exact frozen original Version 2 source is required')
    view = _checked_view(test_view_dir)
    notebook = json.loads(baseline_bytes)
    overrides = {} if outer_source_overrides is None else dict(outer_source_overrides)
    if not set(overrides).issubset({36, 39}) or any(type(index) is not int or not isinstance(source, str) for index, source in overrides.items()):
        raise ValueError('Only reviewed E160/C2 outer source overrides are allowed')
    for index, source in overrides.items():
        ast.parse(source)
        notebook['cells'][index]['source'] = source
    changes = []
    _transform_cells(notebook, view, changes)
    notebook['cells'].insert(0, {'cell_type':'code', 'execution_count':None, 'metadata':{},
                                'outputs':[], 'source':full_production_guard_source(view)})
    receipt = {'format':'stage6b-full-production-routing-v1', 'baseline_sha256':BASELINE_SHA256,
               'test_view_directory':view, 'full_benchmark_flag':FULL_FLAG,
               'KAGGLE_IS_COMPETITION_RERUN_modified':False,
               'original_IS_RERUN_assignments_preserved':True,
               'query_identity_exclusions_applied':False, 'reference_masking_inserted':False,
               'original_training_reference_file_required':True,
               'original_official_mount_allowlist_preserved':True,
               'exact_validated_shared_view_added_to_preflight':view is not None,
               'actual_baseline_fallback_fill_points_instrumented':True,
               'actual_baseline_fallback_event_count_verified_by_static_transform':False,
               'all_original_notebook_metadata_preserved':True,
               'reviewed_outer_source_override_sha256':{str(index):_sha(source.encode()) for index,source in overrides.items()},
               'routing_changes':changes, 'new_cell_count':len(notebook['cells']),
               'baseline_executed':False, 'actual_runtime_or_score_claimed':False}
    return notebook, receipt
