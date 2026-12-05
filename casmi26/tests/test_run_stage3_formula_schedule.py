"""Bounded adaptive orchestration with fake processes; no model execution."""
import json
from pathlib import Path
import signal
import subprocess
import sys

import pytest
from scripts.run_stage3_formula_schedule import FormulaScheduler, ScheduleError, GIB, PROJECT, file_sha256


class FakeClock:
    def __init__(self):
        self.value = 0.
    def now(self):
        return self.value
    def sleep(self, seconds):
        self.value += seconds


class FakeProcess:
    def __init__(self, pid):
        self.pid, self.returncode = pid, None
    def poll(self):
        return self.returncode
    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired('fake child', timeout)
        return self.returncode


class FakeChildren:
    def __init__(self):
        self.calls, self.processes, self.signals, self.ignore_term = [], {}, [], set()
        self.descendant_groups = set()
    def popen(self, argv, **kwargs):
        assert kwargs['start_new_session'] is True and kwargs['stderr'] == subprocess.STDOUT
        process = FakeProcess(5000 + len(self.calls))
        self.calls.append((argv, kwargs))
        self.processes[process.pid] = process
        kwargs['stdout'].write(b'fake-private-log-token\n')
        return process
    def signal_group(self, pid, signum):
        assert pid in self.processes  # Never signal an unrelated NN process.
        self.signals.append((pid, signum))
        process = self.processes[pid]
        if signum == signal.SIGKILL:
            self.descendant_groups.discard(pid)
        if process.returncode is None and not (signum == signal.SIGTERM and pid in self.ignore_term):
            process.returncode = -signum
    def group_alive(self, pid):
        return self.processes[pid].returncode is None or pid in self.descendant_groups


def _fixture(tmp_path):
    jobs = []
    for fold in range(5):
        source = tmp_path / f'models/fold_{fold}/retriever/retriever_weights.pt'
        jobs.append({'name': f'fold_{fold}_formula', 'kind': 'formula', 'excluded_training_folds': [fold],
            'argv': [sys.executable, str(PROJECT / 'scripts/train_stage3_formula.py'), '--mode', 'train',
                     '--init-spectrum-checkpoint', str(source)],
            'expected_checkpoint': str(tmp_path / f'models/fold_{fold}/formula/formula_weights.pt')})
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'jobs': jobs}))
    exits = [tmp_path / 'session' / (name + '.pid.exit') for name in ('retriever-shard0', 'retriever-shard1', 'retriever-tail-parallel')]
    children, clock, space = FakeChildren(), FakeClock(), {'free': 100 * GIB}
    scheduler = FormulaScheduler(root=tmp_path, plan_path=plan, journal_path=tmp_path / 'session/schedule.json',
        output_dir=tmp_path / 'session', nn_exit_files=exits, popen_factory=children.popen,
        disk_free=lambda: space['free'], monotonic=clock.now, sleep=clock.sleep,
        signal_group=children.signal_group, group_alive=children.group_alive, terminate_grace_seconds=.2)
    return scheduler, children, space, jobs, exits, plan


def _ready(job):
    source = Path(job['argv'][job['argv'].index('--init-spectrum-checkpoint') + 1])
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b'fake valid source identity ' + job['name'].encode())
    (source.parent / 'training_report.json').write_text(json.dumps({
        'kind': 'retriever_training', 'completed_phases': ['pretrain', 'domain_finetune'],
        'config': {'smoke_seconds': None}, 'optimizer_steps': 12000,
        'checkpoint_sha256': file_sha256(source),
        'training_provenance': {'excluded_training_folds': job['excluded_training_folds']}}))


def _nn_done(exits):
    for path in exits:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('0\n')


def test_scheduler_has_no_scientific_parent_imports_and_waits_for_exact_source(tmp_path):
    script = PROJECT / 'scripts/run_stage3_formula_schedule.py'
    result = subprocess.run([sys.executable, '-c',
        "import runpy,sys;runpy.run_path(sys.argv[1],run_name='import_only');assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules", str(script)],
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    scheduler, children, _, jobs, _, plan = _fixture(tmp_path)
    assert scheduler.tick() is False and not children.calls
    source = Path(jobs[1]['argv'][-1])
    source.parent.mkdir(parents=True)
    source.write_bytes(b'checkpoint without report')
    assert scheduler.tick() is False and not children.calls
    _ready(jobs[1])
    assert scheduler.tick() is False and len(children.calls) == 1
    argv = children.calls[0][0]
    assert argv[argv.index('--include') + 1] == 'fold_1_formula'
    assert '--cleanup-examples' in argv and '--evaluate-single-folds' in argv
    assert 'fold_0_formula' not in {j['name'] for j in scheduler.jobs}
    scheduler.terminate_owned()
    data = json.loads(plan.read_text())
    data['jobs'].append(data['jobs'][1])
    plan.write_text(json.dumps(data))
    with pytest.raises(ScheduleError, match='invalid_formula_job_names'):
        FormulaScheduler(root=tmp_path, plan_path=plan, journal_path=tmp_path / 'other.json',
                         output_dir=tmp_path, nn_exit_files=[tmp_path / 'nn.exit'])


def test_concurrency_adapts_only_after_all_nn_success_and_third_respects_disk_reserve(tmp_path):
    scheduler, children, space, jobs, exits, _ = _fixture(tmp_path)
    for job in jobs[1:]:
        _ready(job)
    assert scheduler.tick() is False and len(scheduler.active) == 1
    _nn_done(exits[:2])
    scheduler.tick()
    assert len(scheduler.active) == 1
    _nn_done(exits)
    space['free'] = 32 * GIB  # Strictly greater than32GiB is required for third.
    scheduler.tick()
    assert len(scheduler.active) == 2 and scheduler.last_blocked == 'third_child_disk_reserve'
    space['free'] = 33 * GIB
    scheduler.tick()
    assert len(scheduler.active) == 3
    space['free'] = GIB
    scheduler.tick()
    assert len(scheduler.active) == 3 and not children.signals
    first = next(iter(scheduler.active.values()))['process']
    first.returncode = 0
    scheduler.tick()
    assert len(scheduler.active) == 2  # No third while low disk; ongoing jobs live.
    space['free'] = 64 * GIB
    scheduler.tick()
    assert len(scheduler.active) == 3
    for record in scheduler.active.values():
        record['process'].returncode = 0
    assert scheduler.tick() is True


def test_failed_nn_phase_aborts_and_terminates_only_owned_cf_groups(tmp_path, capsys):
    scheduler, children, _, jobs, exits, _ = _fixture(tmp_path)
    _ready(jobs[1])
    scheduler.tick()
    owned_pid = next(iter(scheduler.active.values()))['process'].pid
    exits[0].write_text('7\n')
    with pytest.raises(ScheduleError, match='nn_phase_failed'):
        scheduler.run()
    assert children.signals == [(owned_pid, signal.SIGTERM)] and not scheduler.active
    assert scheduler.journal['status'] == 'failed'
    printed = capsys.readouterr().out
    assert 'fake-private-log-token' not in printed
    assert (tmp_path / 'session/fold_1_formula.log').read_bytes() == b'fake-private-log-token\n'


def test_failed_child_cleans_own_groups_with_bounded_escalation_and_no_raw_tail(tmp_path, capsys):
    scheduler, children, _, jobs, exits, _ = _fixture(tmp_path)
    for job in jobs[1:]:
        _ready(job)
    _nn_done(exits)
    scheduler.tick()
    owned = [record['process'].pid for record in scheduler.active.values()]
    children.processes[owned[0]].returncode = 9
    children.descendant_groups.add(owned[0])  # Failed leader still has a live CPU worker.
    children.ignore_term.add(owned[1])
    with pytest.raises(ScheduleError, match='formula_child_failed'):
        scheduler.run()
    assert {pid for pid, _ in children.signals} == set(owned)
    assert (owned[1], signal.SIGKILL) in children.signals
    assert (owned[0], signal.SIGKILL) in children.signals and not children.descendant_groups
    assert not scheduler.active and scheduler.journal['status'] == 'failed'
    assert 'fake-private-log-token' not in capsys.readouterr().out
    assert len(children.calls) == 3  # Failed child never causes further launch.
