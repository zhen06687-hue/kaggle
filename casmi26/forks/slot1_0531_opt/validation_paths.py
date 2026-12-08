"""Static routing of the frozen baseline to an explicit development input view.

Only a separate development Notebook uses this transformer. It never executes
the baseline, edits original files, changes Kaggle rerun flags, contacts a
service, or alters model weights. Production notebooks retain original routing.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import lzma
from pathlib import PurePosixPath
import zlib

BASELINE_SHA256 = 'ad960bf93b412612ed26d4d9cc3fe0e7945ca9265da386f5aa4a73706221609a'
FILENAMES = frozenset(('train.parquet', 'test.parquet', 'sample_submission.csv'))
DEFAULT_DEV_DIR = '/kaggle/working/stage6b_validation/view'


def _text(cell):
    source = cell.get('source', '')
    return ''.join(source) if isinstance(source, list) else source


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _dev_dir(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or not path.is_relative_to('/kaggle/working'):
        raise ValueError('A physical /kaggle/working development view is required')
    return str(path)


def _literal_suffix(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        return _literal_suffix(node.right)
    if isinstance(node, ast.Call) and len(node.args) == 1:
        return _literal_suffix(node.args[0])
    return None


def _filename(node):
    suffix = _literal_suffix(node)
    if suffix is None:
        return None
    basename = suffix.replace('\\', '/').rsplit('/', 1)[-1]
    return basename if basename in FILENAMES else None


class _Router(ast.NodeTransformer):
    def __init__(self, dev_dir, changes):
        self.dev_dir = dev_dir
        self.changes = changes

    def _path(self, name=None, *, as_string=False):
        value = self.dev_dir + ('/' + name if name else '')
        self.changes.append({'kind': 'development_path', 'file': name or '<directory>'})
        return ast.Constant(value) if as_string else ast.parse(f"__import__('pathlib').Path({value!r})", mode='eval').body

    def _full_development(self, expression):
        self.changes.append({'kind': 'explicit_development_full_path', 'file': '<mode>'})
        flag = ast.parse("__import__('os').environ.get('S6B_DEV_MODE') == '1'", mode='eval').body
        return ast.BoolOp(op=ast.Or(), values=[flag, expression])

    def visit_Name(self, node):
        # Preserve every original IS_RERUN assignment and the actual platform
        # environment. Development is an additional, explicit execution mode.
        if isinstance(node.ctx, ast.Load) and node.id == 'IS_RERUN':
            return self._full_development(node)
        return node

    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant) and node.slice.value == 'IS_RERUN':
            return self._full_development(node)
        return node

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if node.name == 'locate_data_dir':
            position = 1 if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str) else 0
            node.body.insert(position, ast.Return(value=self._path()))
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if any(isinstance(target, ast.Name) and target.id == 'COMP' for target in node.targets):
            node.value = self._path()
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        func = node.func
        if (isinstance(func, ast.Attribute) and func.attr == 'get' and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'IS_RERUN'):
            return self._full_development(node)
        if isinstance(func, ast.Attribute) and func.attr in ('glob', 'rglob') and node.args:
            name = _filename(node.args[0])
            if name:
                # module.glob returns string paths; Path.glob/rglob returns Paths.
                module_glob = isinstance(func.value, ast.Name) and ('glob' in func.value.id.lower())
                self.changes.append({'kind': 'glob_to_explicit_view', 'file': name})
                return ast.List(elts=[self._path(name, as_string=module_glob)], ctx=ast.Load())
        if isinstance(func, ast.Name) and node.args and ('locate' in func.id.lower() or func.id.lower().endswith('find')):
            for arg in reversed(node.args):
                if isinstance(arg, ast.Constant) and arg.value in FILENAMES:
                    return self._path(arg.value, as_string=func.id.lower().endswith('find'))
        if isinstance(func, ast.Name) and func.id in ('open', 'str') and node.args:
            # str(Path / basename) must not be redirected solely for its suffix:
            # output paths can legitimately have the same names. COMP and search
            # routes above provide the explicit view instead.
            return node
        return node


def route_source(source, dev_dir=DEFAULT_DEV_DIR, *, changes=None):
    """Rewrite only path-resolution syntax; parse/compile without executing it."""
    dev_dir = _dev_dir(dev_dir)
    changes = [] if changes is None else changes
    tree = _Router(dev_dir, changes).visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree) + '\n'
    compile(result, '<stage6b-development-source>', 'exec')
    return result


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('A frozen development reference-mask anchor changed or became ambiguous')
    return source.replace(old, new, 1)


def _reference_loader_source(indent=''):
    code = '''import os as _s6b_mask_os, sys as _s6b_mask_sys, hashlib as _s6b_mask_hash
import importlib.util as _s6b_mask_ilu
from pathlib import Path as _s6b_mask_Path
_s6b_mask_path = _s6b_mask_Path(_s6b_mask_os.environ['S6B_REFERENCE_MASK_MODULE'])
_s6b_mask_expected = _s6b_mask_os.environ['S6B_REFERENCE_MASK_SOURCE_SHA256']
if not _s6b_mask_path.is_absolute() or _s6b_mask_path.is_symlink() or not _s6b_mask_path.resolve().is_relative_to('/kaggle/working'):
    raise RuntimeError('A physical private working-directory reference-mask module is required')
if _s6b_mask_hash.sha256(_s6b_mask_path.read_bytes()).hexdigest() != _s6b_mask_expected:
    raise RuntimeError('Development reference-mask module source SHA changed')
_s6b_mask_name = '_private_stage6b_reference_mask_bound'
_s6b_reference_mask = _s6b_mask_sys.modules.get(_s6b_mask_name)
if _s6b_reference_mask is None:
    _s6b_mask_spec = _s6b_mask_ilu.spec_from_file_location(_s6b_mask_name, _s6b_mask_path)
    _s6b_reference_mask = _s6b_mask_ilu.module_from_spec(_s6b_mask_spec)
    _s6b_mask_sys.modules[_s6b_mask_name] = _s6b_reference_mask
    _s6b_mask_spec.loader.exec_module(_s6b_reference_mask)
elif _s6b_mask_Path(_s6b_reference_mask.__file__).resolve() != _s6b_mask_path.resolve():
    raise RuntimeError('Reference-mask module namespace was replaced')
'''
    return ''.join(indent + line + '\n' for line in code.splitlines())


def patch_development_reference_cache(source):
    """Mask actual references after original source/SID integrity checks pass.

    This patch is applied only to nested development cell 36. The mounted
    structure table and model fingerprint rows remain unchanged. Metadata SID
    alignment and denied active identities are audited after each cache build.
    """
    anchor = "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')\n"
    source = _replace_once(source, anchor, anchor + _reference_loader_source() +
        "_s6b_reference_context = _s6b_reference_mask.load_context_from_env()\n"
        "_s6b_base_reference_audit = _s6b_reference_mask.audit_sid_alignment(\n"
        "    os.path.join(COMP, 'train.parquet'), 'work/train_structs.parquet',\n"
        "    spec_meta_path='work/spec_meta.parquet', train_fp_path='work/train_fp_sel.npy',\n"
        "    pool_meta_path='work/pool_meta.parquet', context=_s6b_reference_context)\n"
        "_s6b_reference_mask.record_event('base_spec_cache_sid_alignment', _s6b_base_reference_audit)\n")
    anchor = "        extra_meta, extra_mz, extra_it, used_keys = [], [], [], set()\n"
    source = _replace_once(source, anchor, anchor + "        extra_keys = []\n")
    anchor = "                extra_meta.append(d); extra_mz.append(x); extra_it.append(y); used_keys.add(r['scorer_key'])\n"
    source = _replace_once(source, anchor, anchor + "                extra_keys.append(r['scorer_key'])\n")
    anchor = "        check(len(extra_meta) > 0, 'no eligible external references')\n"
    source = _replace_once(source, anchor, anchor +
        "        _s6b_reference_mask.record_event('external_delta_original_eligible_verified', dict(\n"
        "            original_eligible_rows=len(extra_meta), original_eligible_keys=len(used_keys),\n"
        "            original_expected_rows=pins['added_rows'], original_expected_keys=pins['added_keys'],\n"
        "            original_integrity_checks_passed=True))\n"
        "        _s6b_original_structs = pq.read_table(base / 'train_structs.parquet', columns=['sid','smiles']).to_pylist()\n"
        "        _s6b_sid_to_smiles = {int(_r['sid']): _r['smiles'] for _r in _s6b_original_structs}\n"
        "        extra_meta, extra_mz, extra_it, used_keys, _s6b_extension_mask_audit = (\n"
        "            _s6b_reference_mask.filter_external_extension(extra_meta, extra_mz, extra_it, extra_keys,\n"
        "                context=_s6b_reference_context, sid_to_smiles=_s6b_sid_to_smiles))\n"
        "        _s6b_reference_mask.record_event('external_extension_identity_masked', _s6b_extension_mask_audit)\n"
        "        del _s6b_original_structs, _s6b_sid_to_smiles\n")
    anchor = "        check(pq.ParquetFile(target / 'spec_meta.parquet').metadata.num_rows == n + len(extra_meta), 'extended metadata size differs')\n"
    source = _replace_once(source, anchor, anchor +
        "        _s6b_extension_cache_audit = _s6b_reference_mask.audit_sid_alignment(\n"
        "            os.path.join(COMP, 'train.parquet'), target / 'train_structs.parquet',\n"
        "            spec_meta_path=target / 'spec_meta.parquet', train_fp_path=base / 'train_fp_sel.npy',\n"
        "            pool_meta_path=base / 'pool_meta.parquet', context=_s6b_reference_context,\n"
        "            expected_extra_sids=[int(_r['sid']) for _r in extra_meta])\n"
        "        _s6b_reference_mask.record_event('external_extension_cache_sid_alignment', _s6b_extension_cache_audit)\n")
    anchor = "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)\n"
    source = _replace_once(source, anchor, anchor +
        "if _EXTERNAL_REFERENCE_STATE.get('error') is not None:\n"
        "    raise RuntimeError('Development external-reference construction/masking failed: ' + str(_EXTERNAL_REFERENCE_STATE['error']))\n")
    return source


def patch_development_apex_references(source):
    """Filter completed reference tuples, retaining mmap/metadata row alignment."""
    anchor = "  if not refs:\n    print('[apex-extlib] No external reference spectra available; keeping submission untouched.')\n"
    source = _replace_once(source, anchor,
        _reference_loader_source('  ') +
        "  _s6b_reference_context = _s6b_reference_mask.load_context_from_env()\n"
        "  refs, _s6b_apex_mask_audit = _s6b_reference_mask.filter_reference_records(\n"
        "      refs, context=_s6b_reference_context, smiles_index=7)\n"
        "  _s6b_reference_mask.record_event('apex_extlib_reference_identity_masked', _s6b_apex_mask_audit)\n"
        + anchor)
    anchor = "  print('[apex-extlib] overlay failed; existing submission preserved.')\n"
    source = _replace_once(source, anchor,
        "  if os.environ.get('S6B_DEV_MODE') == '1':\n"
        "    raise\n" + anchor)
    return source


def _decode_lzma_wrapper(source):
    if not source.startswith('# Upstream V66AG'):
        return None
    tree = ast.parse(source)
    payloads = [node.args[0].value for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'b85decode' and node.args
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)]
    if len(payloads) != 1:
        raise ValueError('One reviewed compressed source payload is required')
    decoder = lzma.LZMADecompressor()
    raw = decoder.decompress(base64.b85decode(payloads[0]), max_length=5_000_001)
    if len(raw) > 5_000_000 or not decoder.eof or decoder.unused_data or _hash(raw) not in source:
        raise ValueError('Compressed source integrity or size check failed')
    return raw.decode()


def _wrap_lzma(source, label):
    raw = source.encode()
    encoded = base64.b85encode(lzma.compress(raw)).decode()
    return (f'# Stage6B development routing of {label}; original preserved in baseline/.\n'
            'import base64 as _s6b_b64, lzma as _s6b_lz, hashlib as _s6b_hash\n'
            f'_s6b_body = _s6b_lz.decompress(_s6b_b64.b85decode({encoded!r}))\n'
            f'assert _s6b_hash.sha256(_s6b_body).hexdigest() == {_hash(raw)!r}\n'
            f'exec(compile(_s6b_body.decode(), {label!r}, "exec"), globals())\n')


def _decode_e160(source):
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.Assign)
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
    return ('# Stage6B development routing of E160; original preserved in baseline/.\n'
            'import base64 as _e160_b64, zlib as _e160_z\n'
            f'_E160_CELL35_Z = {payload!r}\n'
            'exec(compile(_e160_z.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode(),'
            ' "stage6b_dev_e160.py", "exec"), globals())\n')


def _replace_assignments(tree, replacements):
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in replacements:
            node.value = ast.parse(repr(replacements[target.id]), mode='eval').body


def _route_embedded_sources(source, dev_dir, changes):
    tree = ast.parse(source)
    assignments = {}
    modules = {}
    module_nodes = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in ('MODULE_SHA256', 'FROZEN_SHA256', 'FROZEN_B64'):
            assignments[target.id] = ast.literal_eval(node.value)
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'MODULES':
            name = ast.literal_eval(target.slice)
            modules[name] = ast.literal_eval(node.value)
            module_nodes[name] = node
    if modules:
        if set(modules) != set(assignments.get('MODULE_SHA256', {})):
            raise ValueError('Embedded source roster differs from its integrity ledger')
        for name, text in modules.items():
            if _hash(text.encode()) != assignments['MODULE_SHA256'][name]:
                raise ValueError('Original embedded helper source SHA mismatch')
            routed = route_source(text, dev_dir, changes=changes)
            if name == 'runner.py':
                routed = routed.replace("source_adaptations=[]", "source_adaptations=['stage6b-development-view-routing']")
                routed = routed.replace("mode='submission'", "mode='stage6b-development'")
            modules[name] = routed
            module_nodes[name].value = ast.Constant(routed)
        assignments['MODULE_SHA256'] = {name: _hash(text.encode()) for name, text in modules.items()}
    if 'FROZEN_B64' in assignments:
        raw = base64.b64decode(assignments['FROZEN_B64'])
        if _hash(raw) != assignments.get('FROZEN_SHA256'):
            raise ValueError('Nested frozen Notebook SHA mismatch')
        nested = json.loads(raw)
        _transform_cells(nested, dev_dir, changes, nested=True)
        raw = (json.dumps(nested, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
        assignments.update(FROZEN_B64=base64.b64encode(raw).decode(), FROZEN_SHA256=_hash(raw))
    if assignments:
        _replace_assignments(tree, assignments)
        source = ast.unparse(tree) + '\n'
    return source


def _route_analog_files(source, dev_dir, changes):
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
            raw = lzma.LZMADecompressor().decompress(base64.b85decode(payload), max_length=5_000_001)
            if len(raw) > 5_000_000 or _hash(raw) != expected:
                raise ValueError('Embedded analog source integrity or bounds mismatch')
            try:
                text = route_source(raw.decode(), dev_dir, changes=changes) if name.endswith('.py') else raw.decode()
            except SyntaxError:
                raise ValueError('Expected a static analog Python source') from None
            raw = text.encode()
            rewritten[name] = (_hash(raw), base64.b85encode(lzma.compress(raw)).decode())
        node.iter.func.value = ast.parse(repr(rewritten), mode='eval').body
    return ast.unparse(tree) + '\n'


def _transform_cells(notebook, dev_dir, changes, *, nested=False):
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        text = _text(cell)
        decoded = _decode_lzma_wrapper(text)
        body = text if decoded is None else decoded
        if nested and index == 36:
            body = patch_development_reference_cache(body)
            changes.append({'kind': 'actual_reference_mask_and_sid_audit_hooks', 'file': '<nested36>'})
        if not nested and index == 17:
            body = patch_development_apex_references(body)
            changes.append({'kind': 'actual_apex_reference_mask_hook', 'file': '<outer17>'})
        e160 = _decode_e160(body)
        if e160 is not None:
            body = _wrap_e160(route_source(e160, dev_dir, changes=changes))
        else:
            body = _route_embedded_sources(body, dev_dir, changes)
            if not nested and index == 31:
                body = _route_analog_files(body, dev_dir, changes)
            body = route_source(body, dev_dir, changes=changes)
        cell['source'] = _wrap_lzma(body, f'stage6b_dev_cell_{index}.py') if decoded is not None else body
        cell['outputs'] = []
        cell['execution_count'] = None


def development_guard_source(dev_dir=DEFAULT_DEV_DIR):
    dev_dir = _dev_dir(dev_dir)
    return f'''# Explicit development-only entry point: never submit this Notebook to competition.
import os as _s6b_os, json as _s6b_json
import hashlib as _s6b_hashlib
from pathlib import Path as _s6b_Path
import pandas as _s6b_pd
if bool(_s6b_os.getenv('KAGGLE_IS_COMPETITION_RERUN')):
    raise RuntimeError('Development input view must never replace hidden competition input')
S6B_DEV_MODE = True
S6B_DEV_DIR = _s6b_Path({dev_dir!r})
assert all((S6B_DEV_DIR / name).is_file() for name in ('train.parquet', 'test.parquet', 'sample_submission.csv'))
_s6b_test = _s6b_pd.read_parquet(S6B_DEV_DIR / 'test.parquet')
_s6b_sample = _s6b_pd.read_csv(S6B_DEV_DIR / 'sample_submission.csv', dtype=str)
assert _s6b_test.molecule_id.astype(str).nunique() == 250
assert len(_s6b_sample) == 250 and _s6b_sample.molecule_id.is_unique
assert set(_s6b_test.molecule_id.astype(str)) == set(_s6b_sample.molecule_id.astype(str))
assert _s6b_hashlib.md5(','.join(sorted(_s6b_test.spectrum_id.astype(str))).encode()).hexdigest() != '654e030e4173780e945252b4a5adf70b'
assert not (set(_s6b_test.columns) & {{'normalized_smiles', 'smiles', 'truth_key', 'label', 'ground_truth'}})
_s6b_os.environ['S6B_DEV_MODE'] = '1'
_s6b_os.environ['S6B_DEV_DIR'] = str(S6B_DEV_DIR)
_s6b_os.environ['CASMI_TEST_PATH'] = str(S6B_DEV_DIR / 'test.parquet')
_s6b_os.environ['CASMI_SAMPLE_PATH'] = str(S6B_DEV_DIR / 'sample_submission.csv')
print(_s6b_json.dumps({{'mode':'stage6b_exploratory_development', 'unique_queries':250,
    'spectra':len(_s6b_test), 'actual_competition_rerun':False, 'production_submission_allowed':False}}), flush=True)
del _s6b_test, _s6b_sample
'''


def transform_notebook(baseline_bytes, dev_dir=DEFAULT_DEV_DIR, *, outer_source_overrides=None):
    """Return an isolated development Notebook and an honest static receipt."""
    if _hash(baseline_bytes) != BASELINE_SHA256:
        raise ValueError('The exact frozen original Version 2 source is required')
    dev_dir = _dev_dir(dev_dir)
    notebook = json.loads(baseline_bytes)
    overrides = {} if outer_source_overrides is None else dict(outer_source_overrides)
    if not set(overrides).issubset({36, 39}) or any(type(index) is not int or not isinstance(source, str) for index, source in overrides.items()):
        raise ValueError('Only reviewed E160/C2 outer source overrides are allowed')
    for index, source in overrides.items():
        ast.parse(source)
        notebook['cells'][index]['source'] = source
    changes = []
    _transform_cells(notebook, dev_dir, changes)
    guard = development_guard_source(dev_dir)
    notebook['cells'].insert(0, {'cell_type': 'code', 'execution_count': None,
                                'metadata': {}, 'outputs': [], 'source': guard})
    receipt = {'format': 'stage6b-development-input-routing-v1', 'baseline_sha256': BASELINE_SHA256,
               'development_directory': dev_dir, 'expected_unique_queries': 250,
               'KAGGLE_IS_COMPETITION_RERUN_modified': False,
               'production_notebook_modified': False, 'competition_submission_allowed': False,
               'baseline_executed': False, 'input_routing_changes': len(changes),
               'reviewed_outer_source_override_sha256': {str(index): _hash(source.encode()) for index, source in overrides.items()},
               'routes': changes, 'new_cell_count': len(notebook['cells']),
               'checkpoint_training_exclusion_proven_by_routing': False,
               'reference_identity_filtering_owned_by_evaluation_helper': True,
               'reference_masking_hooks_instrumented': True,
               'reference_masking_actual_execution_verified_by_static_transform': False,
               'reference_masking_expected_events': [
                   'base_spec_cache_sid_alignment', 'external_delta_original_eligible_verified',
                   'external_extension_identity_masked', 'external_extension_cache_sid_alignment',
                   'apex_extlib_reference_identity_masked'],
               'development_full_path_is_separate_from_original_IS_RERUN_assignments': True,
               'inherited_hash_triggered_IS_RERUN_does_not_prove_hidden_competition_run': True}
    return notebook, receipt
