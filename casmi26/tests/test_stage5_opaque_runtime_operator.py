"""Local contract tests; no API, remote job, inference, power or Git operation."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

BASE = Path(__file__).resolve().parents[1] / 'scripts'
WRAPPER = BASE / 'stage5_opaque_release_runtime_dag_remote.py'
OLD = BASE / 'stage5_recovery_release_runtime_dag_remote_v2.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load(WRAPPER, 'opaque_runtime_candidate')
old = load(OLD, 'runtime2_immutable_contract')


def planned(tmp_path):
    p = tmp_path / 'plan.json'
    m.make_plan({'root': str(tmp_path / 'compute'), 'phase_id': m.PHASE,
                 'wrapper': {'path': str(WRAPPER), 'sha256': m.sha(WRAPPER)},
                 'release_helper': {'path': str(BASE / 'prepare_stage5_opaque_release_remote.py'),
                                    'sha256': m.sha(BASE / 'prepare_stage5_opaque_release_remote.py')}}, p)
    return p, m.load_plan(p)


def test_plan_only_has_new_identity_and_no_completion_or_compute_side_effect(tmp_path):
    _, d = planned(tmp_path)
    assert d['phase_id'] == 'stage5-r8-release-runtime-v4'
    assert d['planned_only'] is True and d['scientific_completion_claimed'] is False
    assert not (tmp_path / 'compute').exists()
    assert d['previous_dev_spec']['sha256'] == m.PREVIOUS_DEV_SPEC_SHA
    assert d['ancestry_helper']['sha256'] == m.ANCESTRY_HELPER_SHA
    assert d['opaque_ancestry_root'] == str(Path(d['work']) / 'opaque-ancestry')


@pytest.mark.parametrize('change', [
    {'phase_id': 'stage5-r8-release-runtime-v3'},
    {'previous_dev_spec': {'path': '/tmp/old-spec.json', 'sha256': m.PREVIOUS_DEV_SPEC_SHA}},
    {'previous_dev_spec': {'path': '/tmp/old-spec.json', 'sha256': 'f' * 64}},
    {'ancestry_helper': {'path': '/tmp/helper.py', 'sha256': 'f' * 64}},
    {'release_helper': {'path': '/tmp/helper.py', 'sha256': '0' * 64}},
    {'release_helper': {'path': '/tmp/helper.py', 'sha256': 'd3f70b9d8fd4d9548f4829b160cb9c9662b4b1b64474c48b06238d82ec6ed4af'}},
    {'release_helper': {'path': 'relative.py', 'sha256': m.sha(WRAPPER)}},
    {'opaque_ancestry_root': '/tmp/shared-cache'},
])
def test_stale_or_unbound_opaque_inputs_rejected(tmp_path, change):
    p, d = planned(tmp_path)
    d.update(change)
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        m.load_plan(p)


def test_new_build_command_uses_actual_serializer_inputs_not_candidate_receipt(tmp_path):
    _, d = planned(tmp_path)
    p = m.paths(d, 'build-dev')
    command = m.phase_command(d, 'build-dev', p)
    assert command == [d['python'], d['release_helper']['path'], '--source', d['source'],
                       '--previous-dev-spec', d['previous_dev_spec']['path'],
                       '--previous-dev-spec-sha256', d['previous_dev_spec']['sha256'],
                       '--ancestry-helper', d['ancestry_helper']['path'],
                       '--ancestry-source-root', d['membership_root'],
                       '--ancestry-root', d['opaque_ancestry_root'],
                       '--output', str(p['spec']), '--build-output', str(p['bundle']),
                       '--notebook', str(p['notebook']), '--python', d['python']]
    assert '--ancestry-relocation-receipt' not in command


def test_original_scientific_guards_and_dependency_protocol_are_retained(tmp_path):
    assert m.sha(OLD) == '27e21438be733ca569341ad020ca666e0712572f46f57f8b6c5a53a0f7733225'
    assert m.SOURCE_PINS == old.SOURCE_PINS
    assert m.STEPS == old.STEPS and m.EXTERNAL == old.EXTERNAL
    assert m.SUPERVISOR_SHA == old.SUPERVISOR_SHA
    names = {'validate_runtime', 'verify_supervision', 'verify_exit', 'verify_dependencies', 'job_spec'}
    def functions(path):
        return {x.name: ast.dump(x, include_attributes=False)
                for x in ast.parse(path.read_text()).body if isinstance(x, ast.FunctionDef) and x.name in names}
    assert functions(WRAPPER) == functions(OLD)
    pth, d = planned(tmp_path)
    paths = m.paths(d, 'build-dev')
    smoke = m.phase_command(d, 'bundle-smoke24', paths, 'a' * 64)
    native = m.phase_command(d, 'native400', paths, 'a' * 64)
    assert smoke == old.phase_command(d, 'bundle-smoke24', paths, 'a' * 64)
    assert native == old.phase_command(d, 'native400', paths, 'a' * 64)
    previous = None
    for step in m.STEPS:
        spec = m.job_spec(d, step, pth, m.sha(pth), tmp_path / 'binding.json', 'f' * 64)
        assert spec['gpu_lock'] == d['gpu_lock']
        assert spec['smoke_only'] is (step == 'bundle-smoke24')
        assert spec['deps'] == ([{'exit_path': str(Path(d['jobs']) / (x + '.exit.json')), 'required_code': 0}
                                 for x in m.EXTERNAL] if previous is None
                                else [{'exit_path': previous['exit'], 'required_code': 0}])
        previous = spec


def test_numba_cache_is_forced_outside_bundle_for_all_phase_subprocesses(tmp_path, monkeypatch):
    _, d = planned(tmp_path)
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(Path(d['work']) / 'dev-bundle' / 'bad-inherited-cache'))
    captured = []
    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **kw: captured.append(kw) or SimpleNamespace(returncode=0))
    for step in m.STEPS:
        p = m.paths(d, step)
        m.run(m.phase_command(d, step, p, 'a' * 64), cwd=d['source'], plan=d)
    assert len(captured) == 3
    for kwargs in captured:
        env = kwargs['env']
        assert env['NUMBA_CACHE_DIR'] == str(Path(d['work']) / 'numba-cache')
        assert not Path(env['NUMBA_CACHE_DIR']).is_relative_to(Path(d['work']) / 'dev-bundle')
        assert env['PYTHONDONTWRITEBYTECODE'] == '1'
    # Supervisor launch must call this same environment constructor, not os.environ alone.
    tree = ast.parse(WRAPPER.read_text())
    launch = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'launch')
    popen = next(x for x in ast.walk(launch) if isinstance(x, ast.Call)
                 and isinstance(x.func, ast.Attribute) and x.func.attr == 'Popen')
    env = next(k.value for k in popen.keywords if k.arg == 'env')
    assert ast.dump(env, include_attributes=False) == ast.dump(ast.parse('phase_environment(plan)', mode='eval').body)


def test_symlink_numba_cache_cannot_redirect_into_bundle(tmp_path):
    _, d = planned(tmp_path)
    work = Path(d['work']); bundle = work / 'dev-bundle'
    bundle.mkdir(parents=True)
    (work / 'numba-cache').symlink_to(bundle, target_is_directory=True)
    with pytest.raises(ValueError, match='NUMBA_cache'):
        m.phase_environment(d)


def derivation(tmp_path):
    root = tmp_path / 'opaque-ancestry'; root.mkdir()
    def write(path, value):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value))
        return m.evidence(path)
    previous = tmp_path / 'old-spec.json'; write(previous, {'fixture': 'historical input'})
    helper = tmp_path / 'helper.py'; helper.write_text('# fixture only\n')
    serializer = BASE / 'prepare_stage5_opaque_ancestry_layout.py'
    plan = {'opaque_ancestry_root': str(root), 'membership_root': str(tmp_path / 'historical-ancestry'),
            'release_helper': {'path': str(helper), 'sha256': m.sha(helper)},
            'ancestry_helper': {'path': str(serializer), 'sha256': m.sha(serializer)},
            'previous_dev_spec': {'path': str(previous), 'sha256': m.sha(previous)}}
    spec = tmp_path / 'dev-spec.json'; write(spec, {'fixture': 'new opaque input'})
    mp = root / 'manifest.json'; write(mp, {'fixture': 'derived ancestry'})
    rp = root / 'opaque_ancestry_relocation_receipt.json'
    r = {'status': 'ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED', 'delivery_root': str(root),
         'source_root': plan['membership_root'], 'serializer_source_sha256': m.ANCESTRY_HELPER_SHA,
         'derived_manifest': m.evidence(mp), 'renamed_pool_files': 10, 'all_declared_files': 31,
         'compressed_pool_bytes_changed': False, 'original_source_bytes_changed': False}
    write(rp, r)
    prep = spec.with_suffix(spec.suffix + '.actual_receipt.json')
    d = {'status': 'ACTUAL_STAGE5_RELEASE_SPEC_PREPARED', 'wrapper_sha256': m.sha(helper),
         'spec': m.evidence(spec), 'original_actual_dev_spec': m.evidence(previous),
         'ancestry_serializer_execution': {'actual_exit_code': 0, 'serializer': m.evidence(serializer),
                                         'receipt': m.evidence(rp)},
         'renamed_compressed_files': 11, 'compressed_payload_bytes_changed': False,
         'training_or_embedding_or_CV_repeated': False}
    write(prep, d)
    return plan, {'spec': spec}, {'preparation_receipt': m.evidence(prep)}, prep, rp


def test_derivation_binds_real_bytes_and_exit_zero_instead_of_candidate_json(tmp_path):
    d, p, br, prep, rp = derivation(tmp_path)
    assert m.verify_opaque_derivation(d, p, br) == [prep, rp, Path(d['opaque_ancestry_root']) / 'manifest.json']
    original = json.loads(prep.read_text())
    for actual_code in [1, 143, None]:
        failed = copy.deepcopy(original)
        failed['ancestry_serializer_execution']['actual_exit_code'] = actual_code
        prep.write_text(json.dumps(failed)); br['preparation_receipt'] = m.evidence(prep)
        with pytest.raises(ValueError, match='actual_ancestry_serializer_exit0'):
            m.verify_opaque_derivation(d, p, br)
    prep.write_text(json.dumps(original)); br['preparation_receipt'] = m.evidence(prep)
    (Path(d['opaque_ancestry_root']) / 'relocation_failed.json').write_text('{}')
    with pytest.raises(ValueError, match='actual_ancestry_serializer_exit0'):
        m.verify_opaque_derivation(d, p, br)


def test_changed_derived_manifest_is_rejected_without_rewriting_receipt(tmp_path):
    d, p, br, _, _ = derivation(tmp_path)
    (Path(d['opaque_ancestry_root']) / 'manifest.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='actual_opaque_ancestry_receipt'):
        m.verify_opaque_derivation(d, p, br)
