"""Fast bootstrap mechanics only: no interpreter installation or external downloads."""
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import build_opener, ProxyHandler
import zipfile

import pytest

SPEC = importlib.util.spec_from_file_location('stage3_runtime_bootstrap', Path(__file__).parents[1] / 'scripts/prepare_stage3_runtime.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _artifact(name, data=b'fixture', **extra):
    return {'name': name, 'sha256': MODULE.hashlib.sha256(data).hexdigest(), 'bytes': len(data),
            'urls': ['https://files.pythonhosted.org/packages/' + name], 'upstream_hash_verified': True,
            'metadata_url': 'https://pypi.org/pypi/fixture/json', **extra}


def _spec():
    uv = _artifact('uv-0.13.9-py3-none-manylinux_2_17_x86_64.whl', version='0.13.9')
    python = _artifact('cpython-3.13.5+20250723-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz',
                       version='3.13.5', release='20250723')
    wheels = [_artifact('torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl', distribution='torch', version='2.15.0+cpu'),
              _artifact('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl', distribution='rdkit', version='2026.3.3')]
    return {'format': MODULE.FORMAT, 'python_target': '3.13', 'cpu_only': True, 'uv': uv,
            'controller_inventory_sha256': 'a' * 64,
            'portable_python': python, 'wheels': wheels, 'requirements': ['torch==2.15.0+cpu', 'rdkit==2026.3.3']}


def test_spec_requires_exact_hash_inventory_and_cpu_torch():
    spec = _spec()
    assert len(MODULE.validate_spec(spec)) == 4
    spec['requirements'][0] = 'torch==2.15.0'
    with pytest.raises(MODULE.BootstrapError, match='closure'):
        MODULE.validate_spec(spec)


@pytest.mark.parametrize('mutation', [
    lambda spec: spec['uv'].update(name='../escape.whl'),
    lambda spec: spec['uv'].update(sha256='not-a-sha'),
    lambda spec: spec['uv'].update(urls=['http://files.pythonhosted.org/uv.whl']),
    lambda spec: spec['uv'].update(urls=['https://private.example/uv.whl?token=secret']),
    lambda spec: spec['requirements'].append('nvidia-cudnn-cu12==1'),
])
def test_unsafe_spec_inputs_are_rejected_without_echoing_urls(mutation):
    spec = _spec()
    mutation(spec)
    with pytest.raises(MODULE.BootstrapError) as error:
        MODULE.validate_spec(spec)
    assert 'private.example' not in str(error.value) and 'token=secret' not in str(error.value)


def test_uploaded_artifacts_are_reused_only_after_exact_hash_check(tmp_path, monkeypatch):
    uploaded, cache = tmp_path / 'uploads', tmp_path / 'cache'
    uploaded.mkdir()
    artifact = _artifact('verified.whl')
    (uploaded / artifact['name']).write_bytes(b'fixture')
    network = Mock(side_effect=AssertionError('No external request'))
    monkeypatch.setattr(MODULE, 'urlopen', network)
    target, journal = MODULE.acquire(artifact, cache, offline_assets=uploaded, offline=True)
    assert target.read_bytes() == b'fixture' and journal['source'] == 'verified_upload'
    assert MODULE.acquire(artifact, cache, offline=True)[1]['source'] == 'verified_cache'
    target.unlink()
    (uploaded / artifact['name']).write_bytes(b'bad')
    with pytest.raises(MODULE.BootstrapError, match='unavailable'):
        MODULE.acquire(artifact, cache, offline_assets=uploaded, offline=True)
    network.assert_not_called()


def test_mirror_downloads_require_exact_bytes_and_hash(tmp_path, monkeypatch):
    artifact = _artifact('verified.whl')
    artifact['urls'] = ['https://pypi.tuna.tsinghua.edu.cn/packages/verified.whl',
                        'https://files.pythonhosted.org/packages/verified.whl']
    class Response(io.BytesIO):
        def geturl(self): return 'https://files.pythonhosted.org/packages/verified.whl'
    requests = Mock(side_effect=[Response(b'bad'), Response(b'fixture')])
    monkeypatch.setattr(MODULE, 'urlopen', requests)
    target, journal = MODULE.acquire(artifact, tmp_path)
    assert target.read_bytes() == b'fixture' and requests.call_count == 2
    assert journal['source'] == 'public_mirror_1'
    assert not (tmp_path / 'verified.whl.pending').exists()


def test_failed_download_drops_external_error_body(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, 'urlopen', Mock(side_effect=OSError('<html>secret proxy credentials</html>')))
    with pytest.raises(MODULE.BootstrapError) as error:
        MODULE.acquire(_artifact('verified.whl'), tmp_path)
    assert 'secret proxy credentials' not in str(error.value)
    assert 'OSError' in str(error.value)


def test_extracts_only_private_uv_executable(tmp_path):
    archive = tmp_path / 'uv.whl'
    with zipfile.ZipFile(archive, 'w') as wheel:
        wheel.writestr('uv-0.13.9.data/scripts/uv', b'private executable fixture')
        wheel.writestr('../../unrelated', b'never extracted')
    target = MODULE.extract_uv(archive, tmp_path / 'runtime/tools/uv')
    assert target.read_bytes() == b'private executable fixture'
    assert target.stat().st_mode & 0o777 == 0o700
    assert not (tmp_path / 'unrelated').exists()


def test_loopback_mirror_exposes_only_verified_archive_and_shuts_down(tmp_path):
    archive = tmp_path / 'portable.tar.gz'
    archive.write_bytes(b'only verified artifact')
    opener = build_opener(ProxyHandler({}))
    with MODULE.verified_archive_mirror(archive, archive.name) as url:
        with opener.open(url + '/20250723/' + archive.name, timeout=2) as response:
            assert response.read() == archive.read_bytes()
        with pytest.raises(Exception) as error:
            opener.open(url + '/etc/passwd', timeout=2)
        assert getattr(error.value, 'code', None) == 404


def test_child_environment_preserves_proxy_but_isolates_existing_cuda_python(tmp_path, monkeypatch):
    monkeypatch.setenv('HTTP_PROXY', 'http://configured-proxy.example')
    monkeypatch.setenv('PYTHONPATH', '/old/cuda-training')
    monkeypatch.setenv('PYTHONHOME', '/old/python')
    monkeypatch.setenv('VIRTUAL_ENV', '/old/venv')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/old/cuda/lib')
    before_home = os.environ.get('HOME')
    environment = MODULE.runtime_environment(tmp_path, tmp_path / 'runtime', tmp_path / 'cache')
    assert environment['HTTP_PROXY'] == 'http://configured-proxy.example'
    assert '127.0.0.1' in environment['NO_PROXY'] and 'localhost' in environment['no_proxy']
    assert all(key not in environment for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_LIBRARY_PATH'))
    assert environment['TMPDIR'].startswith(str(tmp_path)) and environment['UV_CACHE_DIR'].startswith(str(tmp_path))
    assert os.environ['PYTHONPATH'] == '/old/cuda-training' and os.environ.get('HOME') == before_home


def test_subprocess_errors_are_categorical_and_do_not_disclose_service_output(monkeypatch):
    monkeypatch.setattr(MODULE.subprocess, 'run', Mock(return_value=SimpleNamespace(returncode=1,
                       stdout='credential-body', stderr='private URL and token')))
    with pytest.raises(MODULE.BootstrapError) as error:
        MODULE.run_checked(['unused'], environment={}, stage='native_validation')
    assert str(error.value) == 'Runtime subprocess failed at native_validation (exit 1)'



@pytest.mark.parametrize('wrong_existing_base', [False, True])
def test_installation_routes_only_to_verified_private_python_without_network(monkeypatch, tmp_path, wrong_existing_base):
    from contextlib import contextmanager
    persistent = tmp_path / 'persistent'
    persistent.mkdir()
    monkeypatch.setattr(MODULE, 'PERSISTENT', persistent)
    root = persistent / 'casmi26'
    runtime = root / 'release/python313'
    managed = runtime / 'managed/cpython-3.13.5-linux-x86_64-gnu'
    venv = runtime / 'venv'
    spec = _spec()
    spec['controller_inventory_sha256'] = 'a' * 64
    spec_path = tmp_path / 'spec.json'
    spec_path.write_text(json.dumps(spec))
    assets = {}
    for artifact in [spec['uv'], spec['portable_python'], *spec['wheels']]:
        path = tmp_path / artifact['name']
        path.write_bytes(b'fixture')
        assets[artifact['name']] = path
    def extract(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'uv fixture')
        return target
    monkeypatch.setattr(MODULE, 'extract_uv', extract)
    @contextmanager
    def mirror(*args):
        yield 'http://127.0.0.1:12345'
    monkeypatch.setattr(MODULE, 'verified_archive_mirror', mirror)
    calls = {}
    def run(command, *, environment, stage, timeout):
        calls[stage] = (command, dict(environment))
        if stage == 'uv_version': return 'uv 0.13.9 (fixture)'
        if stage == 'portable_asset_selection':
            return json.dumps([{'os':'linux','arch':'x86_64','libc':'gnu','variant':'default',
                                'url':spec['portable_python']['urls'][0]}])
        if stage == 'portable_python_install':
            (managed / 'bin').mkdir(parents=True)
            (managed / 'bin/python3.13').write_bytes(b'portable Python fixture')
        if stage == 'portable_python_native_probe':
            return json.dumps({'version':[3,13,5], 'libc':['glibc','2.35'], 'prefix':str(managed)})
        if stage == 'private_venv':
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin/python').write_bytes(b'private Python fixture')
            (venv / 'pyvenv.cfg').write_text('home = fixture')
        if stage == 'private_venv_base_probe':
            return json.dumps({'version':[3,13,5], 'prefix':str(venv),
                               'base_prefix':'/usr' if wrong_existing_base else str(managed)})
        if stage == 'native_cpu_validation':
            return json.dumps({'status':'PYTHON313_CPU_RUNTIME_READY','base_prefix':str(managed),
                               'actual_test_inference_executed':False})
        return ''
    monkeypatch.setattr(MODULE, 'run_checked', run)
    if wrong_existing_base:
        with pytest.raises(MODULE.BootstrapError, match='Existing private venv'):
            MODULE.install_runtime(spec, assets, root, spec_path=spec_path)
        assert 'private_offline_cpu_wheels' not in calls
        return
    report = MODULE.install_runtime(spec, assets, root, spec_path=spec_path)
    command, env = calls['private_offline_cpu_wheels']
    assert command[command.index('--python') + 1] == str(venv / 'bin/python')
    assert {'--offline','--no-index','--require-hashes','--only-binary'} <= set(command)
    assert '--clear' not in calls['private_venv'][0] and '--system-site-packages' not in calls['private_venv'][0]
    assert env['UV_PYTHON_DOWNLOADS'] == 'never'
    hashed = (runtime / 'offline_requirements_hashed.txt').read_text()
    assert hashed.count('--hash=sha256:') == 2 and 'torch==2.15.0+cpu' in hashed
    assert report['global_environment_modified'] is False and report['actual_test_inference_executed'] is False
    compile(MODULE.NATIVE_VALIDATION, '<native validation>', 'exec')
