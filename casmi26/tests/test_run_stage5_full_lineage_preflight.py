"""Preflight pin, isolation, and real subprocess-observation tests only.

The tiny child scripts below are orchestration fixtures, not scientific audits.
No full-lineage/CUDA/native400 success proof is simulated or produced here.
"""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / 'scripts'
SPEC = importlib.util.spec_from_file_location('full_lineage_preflight_runner',
    HERE / 'run_stage5_full_lineage_preflight.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


def test_actual_pinned_operator_loads_with_its_own_file_identity():
    path = HERE / 'stage5_recovery_formal_close_dag_remote_v3.py'
    operator = M.load_operator(path)
    assert Path(operator.__file__) == path
    assert M.sha(operator.__file__) == M.OPERATOR_SHA256


def test_changed_operator_rejected_before_import(tmp_path):
    path = tmp_path / 'wrong.py'
    path.write_text('raise RuntimeError("MUST_NOT_IMPORT_UNPINNED_SOURCE")\n')
    with pytest.raises(ValueError, match='exact_unchanged'):
        M.load_operator(path)


def test_cloning_changes_only_source_context_and_does_not_reidentify_formal_plan():
    original = {'source_context': {'path': 'old', 'sha256': 'a'*64},
                'phase_id': 'stage5-r8-formal-close-v4', 'runtime_work': 'original-native400',
                'nested': {'do_not_change': ['original']}}
    before = copy.deepcopy(original)
    descriptor = {'path': 'new', 'sha256': 'b'*64, 'size_bytes': 10}
    clone = M.clone_context_only(original, descriptor)
    assert original == before
    assert clone['source_context'] == descriptor
    assert {k:v for k,v in clone.items() if k != 'source_context'} == {
        k:v for k,v in original.items() if k != 'source_context'}
    clone['nested']['do_not_change'].append('isolate')
    assert original == before


def test_only_three_output_paths_redirected_and_old_terminal_paths_preserved(tmp_path):
    operator = M.load_operator(HERE / 'stage5_recovery_formal_close_dag_remote_v3.py')
    plan = {'work': str(tmp_path/'formal'), 'runtime_work': str(tmp_path/'runtime')}
    original = operator.paths(plan, 'machine-gate')
    new = M.preflight_paths(operator, plan, tmp_path / 'fresh')
    changed = {key for key in original if original[key] != new[key]}
    assert changed == {'context_work', 'review_work', 'compliance'}
    for key in ('dev', 'dev_spec', 'native', 'native_proof', 'receipt', 'failure'):
        assert new[key] == original[key]


def test_fresh_preflight_directory_reserved_and_existing_failure_preserved(tmp_path):
    parent = tmp_path / 'stage5/preflight'; parent.mkdir(parents=True)
    plan = {'root': str(tmp_path)}
    out = parent / 'full-lineage-preflight-v1'
    assert M.reserve_output(plan, out) == out
    marker = out / 'preflight_failed_receipt.json'; marker.write_text('original failure')
    with pytest.raises(ValueError, match='preserve_existing'):
        M.reserve_output(plan, out)
    assert marker.read_text() == 'original failure'


@pytest.mark.parametrize('name', ['other-root', '../formal-close-v4', 'full-lineage-preflight-X'])
def test_arbitrary_output_scopes_refused(tmp_path, name):
    parent = tmp_path / 'stage5/preflight'; parent.mkdir(parents=True)
    with pytest.raises(ValueError, match='dedicated_fresh'):
        M.reserve_output({'root': str(tmp_path)}, parent / name)


def fake_operator(tmp_path, exits=(0, 0, 0), invalid_last=False):
    class FixtureBlocked(ValueError):
        pass
    module = SimpleNamespace(subprocess=subprocess, Blocked=FixtureBlocked)
    scripts = []
    for index, code in enumerate(exits):
        path = tmp_path / ('fixture_actor_' + str(index) + '.py')
        path.write_text('raise SystemExit(' + str(code) + ')\n'); scripts.append(path)
    plan = {'python': sys.executable, 'source': str(tmp_path),
            **{key: {'path': str(path)} for key,path in zip(('finalizer','review_builder','gate'),scripts)}}
    def machine_commands(plan, paths, manifest):
        for index,path in enumerate(scripts):
            yield [sys.executable, str(tmp_path/'forbidden.py') if invalid_last and index==2 else str(path)]
    def run(command, cwd):
        value = module.subprocess.run(command, cwd=cwd)
        if value.returncode == 78:
            raise FixtureBlocked('actual_fixture_child_BLOCKED78')
        if value.returncode:
            raise ValueError('actual_fixture_child_failed')
        return {'command': command, 'actual_exit_code': value.returncode}
    module.machine_commands = machine_commands; module.run = run
    return module,plan


def test_observes_three_actual_fixture_children_once_and_restores_operator(tmp_path):
    module,plan = fake_operator(tmp_path); records = []
    original = module.subprocess
    result = M.execute_machine_chain(module, plan, {}, 'a'*64, records)
    assert len(result) == len(records) == 3
    assert [row['actual_exit_code'] for row in records] == [0,0,0]
    assert module.subprocess is original


@pytest.mark.parametrize('code', [1,78])
def test_failed_child_actual_exit_recorded_without_running_later_children(tmp_path, code):
    module,plan = fake_operator(tmp_path, exits=(0,code,0)); records = []
    original = module.subprocess
    with pytest.raises(ValueError):
        M.execute_machine_chain(module, plan, {}, 'a'*64, records)
    assert [row['actual_exit_code'] for row in records] == [0,code]
    assert module.subprocess is original


def test_unexpected_child_is_refused_before_execution(tmp_path):
    module,plan = fake_operator(tmp_path, invalid_last=True); records=[]
    with pytest.raises(ValueError, match='only_three_unchanged'):
        M.execute_machine_chain(module, plan, {}, 'a'*64, records)
    assert [row['actual_exit_code'] for row in records] == [0,0]


def test_wrong_formal_plan_SHA_rejected_without_creating_output(tmp_path):
    args = SimpleNamespace(plan_sha256='0'*64, plan=tmp_path/'no-plan',
        source_context_sha256='b'*64, source_context=tmp_path/'no-context',
        operator=tmp_path/'no-operator', output=tmp_path/'no-output')
    with pytest.raises(ValueError, match='exact_original_actual_formal4'):
        M.run(args)
    assert not args.output.exists()


def test_proof_writer_never_overwrites_existing_receipt(tmp_path):
    path = tmp_path/'proof.json'; path.write_text('preserve original')
    with pytest.raises(FileExistsError):
        M.write_new(path, {'changed':True})
    assert path.read_text() == 'preserve original'
