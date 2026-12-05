from pathlib import Path
import signal
import pytest

from scripts.evaluate_stage3 import outer_context_tasks, run_context_workers, stop_owned_workers


def test_only_five_outer_tasks_are_scheduled_in_original_manifest_order():
    spec = {"folds": [{"fold": n} for n in (2, 0, 4, 1, 3)],
            "nested": [{"outer_fold": 0, "query_fold": 1}, {"broken_unused_old_entry": True}]}
    tasks = outer_context_tasks(spec)
    assert [task["scope"] for task in tasks] == [f"fold_{n}" for n in (2, 0, 4, 1, 3)]
    assert all(task["outer_fold"] is None for task in tasks)
    assert all(task["excluded_folds"] == [task["query_fold"]] for task in tasks)
    with pytest.raises(ValueError):
        outer_context_tasks({"folds": [{"fold": n} for n in (0, 1, 2, 3)]})


def test_bounded_subprocesses_use_argv_and_owned_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.evaluate_stage3.time.sleep", lambda _: None)
    processes, running, maximum = [], set(), [0]
    class Process:
        def __init__(self, name):
            self.pid = 10000 + len(processes)
            self.name, self.polls = name, 0
        def poll(self):
            self.polls += 1
            if self.polls < 2:
                return None
            running.discard(self.pid)
            return 0
    def popen(argv, **kwargs):
        assert isinstance(argv, list) and kwargs["start_new_session"] is True
        assert kwargs["stderr"] is not None
        process = Process(argv[-1])
        processes.append(process)
        running.add(process.pid)
        maximum[0] = max(maximum[0], len(running))
        return process
    tasks = [{"scope": f"fold_{i}"} for i in range(5)]
    completed = run_context_workers(tasks, lambda task: ["python", "worker.py", task["scope"]],
                                    tmp_path, max_workers=3, popen=popen)
    assert maximum[0] == 3
    assert set(completed) == {task["scope"] for task in tasks}
    assert all(process.polls >= 2 for process in processes)


def test_child_failure_stops_dispatch_and_cleans_only_its_owned_active_groups(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.evaluate_stage3.time.sleep", lambda _: None)
    started, cleaned = [], []
    class Process:
        def __init__(self, scope):
            self.pid, self.scope = 20000 + len(started), scope
        def poll(self):
            return 9 if self.scope == "fold_0" else None
    def popen(argv, **kwargs):
        process = Process(argv[-1])
        started.append(process.scope)
        return process
    monkeypatch.setattr("scripts.evaluate_stage3.stop_owned_workers", lambda active: cleaned.extend(active))
    with pytest.raises(RuntimeError, match="fold_0, exit=9"):
        run_context_workers([{"scope": f"fold_{i}"} for i in range(5)],
            lambda task: ["python", task["scope"]], tmp_path, max_workers=2, popen=popen)
    assert started == ["fold_0", "fold_1"]
    assert cleaned == ["fold_1"]


def test_owned_cleanup_never_signals_a_finished_or_unowned_process(tmp_path):
    class Process:
        def __init__(self, pid, code):
            self.pid, self.code = pid, code
        def poll(self):
            return self.code
    running, completed = Process(301, None), Process(302, 0)
    signals = []
    def kill(pid, code):
        signals.append((pid, code))
        running.code = -code
    first = (tmp_path / "first").open("wb")
    second = (tmp_path / "second").open("wb")
    stop_owned_workers({"running": (running, first), "completed": (completed, second)}, kill_group=kill)
    assert signals == [(301, signal.SIGTERM)]
    assert first.closed and second.closed


@pytest.mark.parametrize("workers", [0, 5, True])
def test_invalid_concurrency_fails_before_dispatch(tmp_path, workers):
    with pytest.raises(ValueError):
        run_context_workers([], lambda task: [], tmp_path, max_workers=workers)
