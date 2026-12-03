from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.utils import runtime


def test_generic_cloud_never_shutdown(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "is_autodl_gpu_host", lambda: False)
    shutdown = Mock()
    monkeypatch.setattr(runtime, "shutdown_task_gpu", shutdown)
    assert runtime.run_guarded(lambda: 7, repo_root=tmp_path, error_log=tmp_path / "err") == 7
    shutdown.assert_not_called()
    with pytest.raises(RuntimeError, match="identified AutoDL"):
        runtime.run_guarded(lambda: 7, repo_root=tmp_path, error_log=tmp_path / "err", autodl_shutdown=True)
    shutdown.assert_not_called()


def test_gpu_exception_archives_then_stops_even_if_sync_fails(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(runtime, "is_autodl_gpu_host", lambda: True)
    monkeypatch.setattr(runtime, "shutdown_task_gpu", lambda: events.append("shutdown"))
    def sync(*args, **kwargs):
        events.append("sync")
        raise RuntimeError("network failure")
    monkeypatch.setattr(runtime, "sync_git", sync)
    def fail():
        raise ValueError("fixture error")
    with pytest.raises(RuntimeError, match="network failure"):
        runtime.run_guarded(fail, repo_root=tmp_path, error_log=tmp_path / "error.log",
                            sync=True, autodl_shutdown=True)
    assert events == ["sync", "shutdown"]
    assert "fixture error" in (tmp_path / "error.log").read_text()


def test_known_tokens_redacted_from_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "is_autodl_gpu_host", lambda: False)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "synthetic-test-secret")
    def fail():
        raise ValueError("synthetic-test-secret")
    with pytest.raises(ValueError):
        runtime.run_guarded(fail, repo_root=tmp_path, error_log=tmp_path / "error.log")
    assert "synthetic-test-secret" not in (tmp_path / "error.log").read_text()


def test_autodl_gpu_automatically_enables_finally_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "is_autodl_gpu_host", lambda: True)
    sync, shutdown = Mock(), Mock()
    monkeypatch.setattr(runtime, "sync_git", sync)
    monkeypatch.setattr(runtime, "shutdown_task_gpu", shutdown)
    runtime.run_guarded(lambda: None, repo_root=tmp_path, error_log=tmp_path / "error.log")
    sync.assert_called_once()
    shutdown.assert_called_once()


def test_git_operations_cannot_wait_forever_or_prompt_for_credentials(monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runtime.subprocess, "run", run)
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *args, **kwargs: b"")
    runtime.sync_git(tmp_path, "fixture")
    assert calls
    assert all(0 < kwargs["timeout"] <= 60 for _, kwargs in calls)
    assert all(kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0" for _, kwargs in calls)


def test_shutdown_falls_back_when_binary_missing(monkeypatch):
    monkeypatch.setattr(runtime, "is_autodl_gpu_host", lambda: True)
    run = Mock(side_effect=[FileNotFoundError(), SimpleNamespace(returncode=0)])
    monkeypatch.setattr(runtime.subprocess, "run", run)
    runtime.shutdown_task_gpu()
    assert run.call_args_list[1].args[0] == ["sudo", "shutdown", "-h", "now"]


def test_explicit_kaggle_credential_directory_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "existing"))
    env = runtime.kaggle_environment(tmp_path / "fallback")
    assert env["KAGGLE_CONFIG_DIR"] == str(tmp_path / "existing")
    assert not (tmp_path / "fallback").exists()
