"""Subprocess instrumentation preserves stock audit behavior and real exits."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

O=Path(__file__).resolve().parents[1]/'scripts'
spec=importlib.util.spec_from_file_location('full_lineage_preflight_v2',O/'run_stage5_full_lineage_preflight_v2.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

def test_proxy_forwards_constants_and_real_subprocess_api():
    def observed(*args,**kwargs):return subprocess.run(*args,**kwargs)
    proxy=M.ObservedSubprocessProxy(subprocess,observed)
    for name in ('DEVNULL','STDOUT','PIPE','Popen','CalledProcessError','TimeoutExpired','CompletedProcess'):
        assert getattr(proxy,name) is getattr(subprocess,name)
    with pytest.raises(AttributeError):getattr(proxy,'attribute_that_does_not_exist')

@pytest.mark.parametrize('code',[0,1,78])
def test_actual_original_operator_run_keeps_DEVNULL_and_records_true_exit_once(tmp_path,code):
    operator=M.load_operator(O/'stage5_recovery_formal_close_dag_remote_v3.py')
    original=operator.subprocess;records=[]
    command=[sys.executable,'-c',f'import sys; assert sys.stdin.read()==""; raise SystemExit({code})']
    with M.observe_real_child_exits(operator,records):
        assert operator.subprocess.DEVNULL==original.DEVNULL
        assert operator.subprocess.STDOUT==original.STDOUT
        assert operator.subprocess.PIPE==original.PIPE
        if code==0:
            result=operator.run(command,str(tmp_path));assert result['actual_exit_code']==0
        elif code==78:
            with pytest.raises(operator.Blocked):operator.run(command,str(tmp_path))
        else:
            with pytest.raises(ValueError):operator.run(command,str(tmp_path))
    assert operator.subprocess is original and len(records)==1
    assert records[0]['actual_exit_code']==code and records[0]['command']==command

def test_instrumentation_preserves_PIPE_and_STDOUT_for_real_child(tmp_path):
    operator=M.load_operator(O/'stage5_recovery_formal_close_dag_remote_v3.py')
    original=operator.subprocess;records=[]
    with M.observe_real_child_exits(operator,records):
        result=operator.subprocess.run([sys.executable,'-c','import sys; print("out"); print("err", file=sys.stderr)'],
            cwd=tmp_path,stdin=operator.subprocess.DEVNULL,stdout=operator.subprocess.PIPE,
            stderr=operator.subprocess.STDOUT,text=True)
        assert set(result.stdout.splitlines())=={'out','err'} and result.returncode==0
    assert operator.subprocess is original and [x['actual_exit_code'] for x in records]==[0]

def test_v2_only_adds_transparent_proxy_and_preserves_original_runner():
    old=O/'run_stage5_full_lineage_preflight.py';raw=old.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='81ddbbcdee260c0a26d52a2a6ce0af573e50416bd497f6990b741293951a38c5'
    new=(O/'run_stage5_full_lineage_preflight_v2.py').read_text()
    start=new.index('class ObservedSubprocessProxy:')
    end=new.index('@contextmanager\ndef observe_real_child_exits',start)
    restored=new[:start]+new[end:]
    restored=restored.replace('module.subprocess = ObservedSubprocessProxy(original, observed)',
        'module.subprocess = SimpleNamespace(run=observed)')
    assert restored==raw.decode()
