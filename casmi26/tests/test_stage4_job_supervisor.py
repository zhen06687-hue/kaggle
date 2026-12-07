"""Real short CPU subprocesses exercise supervision; no GPU/API is invoked."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/supervise_stage4_job.py'


def specification(tmp_path, code, *, name='job', deps=()):
    value = {'job_id':name, 'command':[sys.executable,'-c',code], 'cwd':str(tmp_path),
        'log':str(tmp_path / f'{name}.log'), 'running':str(tmp_path / f'{name}.running.json'),
        'exit':str(tmp_path / f'{name}.exit.json'), 'gpu_lock':str(tmp_path / 'gpu.lock'),
        'smoke_only':False, 'deps':list(deps), 'poll_seconds':.02}
    path=tmp_path / f'{name}.spec.json';path.write_text(json.dumps(value))
    return path,value


def launch(path):
    return subprocess.Popen([sys.executable,str(SCRIPT),'--spec',str(path)],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE)


def run(path):
    return subprocess.run([sys.executable,str(SCRIPT),'--spec',str(path)],
        capture_output=True,timeout=5)


def wait_for(predicate):
    limit=time.monotonic()+4
    while time.monotonic()<limit:
        try:
            if predicate():return
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(.01)
    raise AssertionError('Expected subprocess state did not arrive')


def test_success_waits_with_heartbeat_and_does_not_forward_credentials(tmp_path, monkeypatch):
    for name in ['KAGGLE_API_TOKEN','GH_TOKEN','GITHUB_TOKEN','AUTODL_JUPYTER_URL','CUSTOM_PASSWORD']:
        monkeypatch.setenv(name,'synthetic-private-value')
    monkeypatch.setenv('UNRELATED_URL','https://synthetic-user:synthetic-password@example.invalid')
    monkeypatch.setenv('OMP_NUM_THREADS','3')
    dep=tmp_path/'dep.exit'
    code="import os,json;from pathlib import Path;print('private child output');Path('environment.json').write_text(json.dumps({k:os.environ.get(k) for k in ['KAGGLE_API_TOKEN','GH_TOKEN','GITHUB_TOKEN','AUTODL_JUPYTER_URL','CUSTOM_PASSWORD','UNRELATED_URL','OMP_NUM_THREADS']}))"
    path,spec=specification(tmp_path,code,deps=[{'exit_path':str(dep),'required_code':0}])
    process=launch(path)
    wait_for(lambda:json.loads(Path(spec['running']).read_text())['status']=='WAITING_DEPENDENCIES')
    assert not (tmp_path/'environment.json').exists()
    dep.write_text('0\n')
    out,err=process.communicate(timeout=5)
    assert process.returncode==0 and not out and not err
    state=json.loads(Path(spec['exit']).read_text())
    assert state['status']=='SUCCEEDED' and state['exit_code']==state['child_returncode']==0
    assert state['smoke_only'] is False and state['scientific_completion_verified'] is False
    environment=json.loads((tmp_path/'environment.json').read_text())
    assert environment.pop('OMP_NUM_THREADS')=='3' and all(v is None for v in environment.values())
    assert Path(spec['log']).read_text()=='private child output\n'
    assert all(Path(spec[name]).stat().st_mode & 0o777 == 0o600 for name in ('log','running','exit'))


def test_failed_child_records_real_code_and_cannot_implicitly_retry(tmp_path):
    path,spec=specification(tmp_path,"from pathlib import Path;Path('count').write_text(str(int(Path('count').read_text())+1) if Path('count').exists() else '1');raise SystemExit(7)")
    result=run(path)
    state=json.loads(Path(spec['exit']).read_text());before=Path(spec['exit']).read_bytes()
    assert result.returncode==7 and state['status']=='FAILED'
    assert state['exit_code']==state['child_returncode']==7
    assert run(path).returncode==73 and (tmp_path/'count').read_text()=='1'
    assert Path(spec['exit']).read_bytes()==before


def test_completed_job_is_idempotent_and_smoke_cannot_be_relabelled_formal(tmp_path):
    path,spec=specification(tmp_path,"from pathlib import Path;Path('count').write_text(str(int(Path('count').read_text())+1) if Path('count').exists() else '1')")
    assert run(path).returncode==0
    before=Path(spec['exit']).read_bytes()
    assert run(path).returncode==0 and (tmp_path/'count').read_text()=='1'
    assert Path(spec['exit']).read_bytes()==before
    spec['smoke_only']=True;path.write_text(json.dumps(spec))
    assert run(path).returncode==73 and Path(spec['exit']).read_bytes()==before


def test_failed_dependency_blocks_without_launching_a_child_or_writing_zero(tmp_path):
    dep=tmp_path/'dep.exit';dep.write_text(json.dumps({'exit_code':11}))
    path,spec=specification(tmp_path,"from pathlib import Path;Path('must-not-exist').touch()",
        deps=[{'exit_path':str(dep),'required_code':0}])
    assert run(path).returncode==78
    state=json.loads(Path(spec['exit']).read_text())
    assert state['status']=='BLOCKED' and state['exit_code']==78
    assert state['dependency_exit_code']==11 and state['child_returncode'] is None
    assert not (tmp_path/'must-not-exist').exists()


def test_sigterm_only_forwards_to_owned_group_and_preserves_actual_child_result(tmp_path):
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],start_new_session=True)
    path,spec=specification(tmp_path,"import os,time;from pathlib import Path;Path('child.pid').write_text(str(os.getpid()));time.sleep(20)")
    process=launch(path)
    try:
        wait_for(lambda:(tmp_path/'child.pid').exists())
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=5)
        state=json.loads(Path(spec['exit']).read_text())
        assert process.returncode==143 and state['status']=='CANCELLED'
        assert state['exit_code']==143 and state['child_returncode']==-signal.SIGTERM
        assert unrelated.poll() is None
    finally:
        if process.poll() is None:process.terminate();process.wait(timeout=5)
        unrelated.terminate();unrelated.wait(timeout=5)


def test_shared_gpu_lock_serializes_different_jobs_and_per_job_lock_rejects_duplicate(tmp_path):
    first,spec1=specification(tmp_path,"import time;from pathlib import Path;Path('first-started').touch();\nwhile not Path('release-first').exists():time.sleep(.02)",name='first')
    second,spec2=specification(tmp_path,"from pathlib import Path;Path('second-started').touch()",name='second')
    a,b=launch(first),None
    try:
        wait_for(lambda:(tmp_path/'first-started').exists())
        assert run(first).returncode==75
        b=launch(second)
        wait_for(lambda:json.loads(Path(spec2['running']).read_text())['status']=='WAITING_GPU')
        assert not (tmp_path/'second-started').exists()
        (tmp_path/'release-first').touch()
        a.communicate(timeout=5);b.communicate(timeout=5)
        assert a.returncode==b.returncode==0
        assert (tmp_path/'second-started').exists()
    finally:
        for process in (a,b):
            if process is not None and process.poll() is None:
                process.terminate();process.wait(timeout=5)
