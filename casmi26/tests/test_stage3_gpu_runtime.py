"""Private GPU runtime routing and provenance checks; no CUDA/network/install."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts import prepare_stage3_gpu_runtime as gpu
from scripts.prepare_stage3_runtime import FORMAT as CPU_FORMAT


def artifact(name, **extra):
    return dict(name=name,sha256=hashlib.sha256(b'fixture').hexdigest(),bytes=7,
        urls=['https://files.pythonhosted.org/packages/'+name],upstream_hash_verified=True,
        metadata_url='https://pypi.org/pypi/fixture/json',**extra)


def specification(tmp_path):
    wheels=[artifact('torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl',distribution='torch',version='2.15.0+cpu'),
        artifact('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl',distribution='rdkit',version='2026.3.3')]
    spec=dict(format=CPU_FORMAT,python_target='3.13',cpu_only=True,
        uv=artifact('uv-0.13.9-py3-none-manylinux_2_17_x86_64.whl',version='0.13.9'),
        portable_python=artifact('cpython-3.13.5+20250723-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz',version='3.13.5',release='20250723'),
        controller_inventory_sha256='a'*64,wheels=wheels,requirements=['torch==2.15.0+cpu','rdkit==2026.3.3'])
    path=tmp_path/'cpu_spec.json';path.write_text(json.dumps(spec))
    return path,spec


def test_default_cli_plans_without_mutating_or_starting_process(tmp_path,monkeypatch,capsys):
    spec,_=specification(tmp_path)
    root=tmp_path/'not-created'
    monkeypatch.setattr(gpu,'run_checked',lambda *a,**k:pytest.fail('Plan cannot execute a process'))
    assert gpu.main(['--cpu-spec',str(spec),'--root',str(root)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['status']=='GPU_RUNTIME_PLANNED_NOT_EXECUTED'
    assert not result['download_or_install_performed'] and not root.exists()
    assert not result['cuda_wheels_for_kaggle_bundle']
    assert [a['distribution'] for a in result['scientific_wheels']]==['rdkit']
    command=result['commands']['install_pinned_cuda_torch']
    assert gpu.TORCH['url']+'#sha256='+gpu.TORCH['sha256'] in command
    for name,argv in result['commands'].items():
        if name.startswith('install'):
            assert argv[argv.index('--python')+1].endswith('/gpu-venv/bin/python')


def test_public_index_and_source_cpu_spec_validation(tmp_path):
    spec,data=specification(tmp_path)
    with pytest.raises(gpu.BootstrapError,match='approved public'):
        gpu.build_plan(spec,tmp_path,index_url='https://private.invalid/simple?token=secret')
    data['requirements'][0]='torch==2.15.0+cu128'
    spec.write_text(json.dumps(data))
    with pytest.raises(gpu.BootstrapError):gpu.build_plan(spec,tmp_path)


def make_remote_layout(tmp_path,monkeypatch):
    persistent=tmp_path/'persistent';persistent.mkdir()
    monkeypatch.setattr(gpu,'PERSISTENT',persistent)
    root=persistent/'casmi26';layout=gpu.Layout(root)
    (layout.old_cpu/'bin').mkdir(parents=True)
    (layout.old_cpu/'bin/python').write_bytes(b'CPU interpreter unchanged')
    layout.uv.parent.mkdir();layout.uv.write_bytes(b'private uv')
    layout.wheels.mkdir()
    spec,data=specification(tmp_path)
    for item in data['wheels']:(layout.wheels/item['name']).write_bytes(b'fixture')
    return layout,spec


def test_execute_routes_install_only_to_new_gpu_env_and_validates_cuda(tmp_path,monkeypatch):
    layout,spec=make_remote_layout(tmp_path,monkeypatch)
    calls=[]
    old=layout.old_cpu/'bin/python'
    before=old.read_bytes()
    managed=layout.portable/'managed/cpython-3.13.5-linux-x86_64-gnu'
    def run(command,*,environment,stage,timeout):
        calls.append((stage,command,environment))
        if stage in {'old_cpu_base_probe','old_cpu_unchanged_probe'}:
            return json.dumps(dict(version=[3,13,5],prefix=str(layout.old_cpu),base_prefix=str(managed),torch='2.15.0+cpu'))
        if stage=='independent_gpu_venv':
            (layout.target/'bin').mkdir(parents=True);(layout.target/'bin/python').write_bytes(b'GPU interpreter')
            (layout.target/'pyvenv.cfg').write_text('home = managed')
        if stage=='gpu_venv_base_probe':
            return json.dumps(dict(version=[3,13,5],prefix=str(layout.target),base_prefix=str(managed)))
        if stage=='native_gpu_validation':
            return json.dumps(dict(status='PYTHON313_GPU_RUNTIME_READY',actual_cuda_matmul_verified=True,actual_test_inference_executed=False))
        return ''
    monkeypatch.setattr(gpu,'run_checked',run)
    report=gpu.execute(spec,layout.root,minimum_free_gib=0)
    assert report['runtime_executed'] and report['old_cpu_runtime_unchanged']
    assert not report['cuda_wheels_for_kaggle_bundle'] and not report['actual_test_inference_executed']
    assert old.read_bytes()==before
    for stage,command,environment in calls:
        if stage in {'reuse_scientific_wheels','install_private_cuda_wheels'}:
            assert command[command.index('--python')+1]==str(layout.target/'bin/python')
            assert str(layout.root/'venv/bin/python') not in command
    constraints=(layout.control/'scientific_constraints.txt').read_text()
    assert constraints=='rdkit==2026.3.3\n' and 'torch' not in (layout.control/'scientific_hashed.txt').read_text()
    assert not (layout.root/'release/stage3_bundle').exists()


@pytest.mark.parametrize('alias', ['gpu-venv','gpu_runtime'])
def test_execution_rejects_environment_alias_before_subprocess(tmp_path,monkeypatch,alias):
    layout,spec=make_remote_layout(tmp_path,monkeypatch)
    (layout.portable/alias).symlink_to(layout.old_cpu,target_is_directory=True)
    monkeypatch.setattr(gpu,'run_checked',lambda *a,**k:pytest.fail('Alias must fail before process execution'))
    with pytest.raises(gpu.BootstrapError,match='separate directory'):
        gpu.execute(spec,layout.root,minimum_free_gib=0)


def test_execution_checks_original_wheel_hash_before_subprocess(tmp_path,monkeypatch):
    layout,spec=make_remote_layout(tmp_path,monkeypatch)
    next(p for p in layout.wheels.iterdir() if p.name.startswith('rdkit')).write_bytes(b'corrupt')
    monkeypatch.setattr(gpu,'run_checked',lambda *a,**k:pytest.fail('Corrupt wheel must fail before installation'))
    with pytest.raises(gpu.BootstrapError,match='SHA/size'):
        gpu.execute(spec,layout.root,minimum_free_gib=0)


def test_gpu_environment_uses_new_caches_and_drops_stale_python_and_cuda_bindings(tmp_path,monkeypatch):
    monkeypatch.setattr(gpu,'PERSISTENT',tmp_path)
    monkeypatch.setenv('PYTHONPATH','/old/training')
    monkeypatch.setenv('VIRTUAL_ENV','/old/cpu/venv')
    monkeypatch.setenv('LD_LIBRARY_PATH','/old/training/site-packages/torch/lib')
    monkeypatch.setenv('UV_INDEX_URL','https://private.invalid/token')
    layout=gpu.Layout(tmp_path/'casmi26')
    result=gpu.gpu_environment(layout)
    assert all(key not in result for key in ['PYTHONPATH','VIRTUAL_ENV','UV_INDEX_URL'])
    assert '/old/' not in result.get('LD_LIBRARY_PATH','')
    assert result['UV_CACHE_DIR'].startswith(str(layout.cache)) and result['UV_LINK_MODE']=='hardlink'
    assert os.environ['PYTHONPATH']=='/old/training'


def test_uploaded_torch_requires_exact_public_sha_and_size(tmp_path,monkeypatch):
    layout,spec=make_remote_layout(tmp_path,monkeypatch)
    wheel=tmp_path/gpu.TORCH['name'];wheel.write_bytes(b'not the public CUDA wheel')
    with pytest.raises(gpu.BootstrapError,match='public SHA/size'):
        gpu.execute(spec,layout.root,torch_wheel=wheel,minimum_free_gib=0)


def test_failed_subprocess_keeps_raw_output_only_in_owner_private_files(tmp_path,monkeypatch):
    from types import SimpleNamespace
    logs=tmp_path/'private'
    raw='proxy password and private URL must never enter stdout'
    monkeypatch.setattr(gpu.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=2,stdout='private stdout',stderr=raw))
    with pytest.raises(gpu.BootstrapError) as caught:
        gpu.run_checked(['unused'],environment={'CASMI_STAGE3_GPU_DIAGNOSTIC_DIR':str(logs)},stage='cuda_install')
    assert raw not in str(caught.value) and 'private diagnostics:' in str(caught.value)
    stderr=list(logs.glob('*.stderr.log'))
    assert len(stderr)==1 and stderr[0].read_text()==raw
    assert logs.stat().st_mode&0o777==0o700
    assert all(path.stat().st_mode&0o777==0o600 for path in logs.iterdir())


def test_timeout_also_preserves_private_diagnostic_bytes(tmp_path,monkeypatch):
    logs=tmp_path/'private'
    def failed(*a,**k):
        raise gpu.subprocess.TimeoutExpired('unused',1,output=b'partial private output',stderr=b'partial private stderr')
    monkeypatch.setattr(gpu.subprocess,'run',failed)
    with pytest.raises(gpu.BootstrapError,match='timed out') as caught:
        gpu.run_checked(['unused'],environment={'CASMI_STAGE3_GPU_DIAGNOSTIC_DIR':str(logs)},stage='cuda_install')
    assert 'partial private' not in str(caught.value)
    assert next(logs.glob('*.stderr.log')).read_text()=='partial private stderr'


def provider_inventory(tmp_path):
    base=tmp_path/'old_site_packages';base.mkdir()
    items=[]
    for name,version in gpu.CUDA_DEPENDENCIES.items():
        if name=='triton':continue
        dist_info=name.replace('-','_')+'-'+version+'.dist-info'
        meta=base/dist_info;meta.mkdir()
        (meta/'METADATA').write_text('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+version+'\n')
        (meta/'WHEEL').write_text('Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-manylinux_2_17_x86_64\n')
        (meta/'RECORD').write_text('fixture record\n')
        library=base/'nvidia'/name/'libfixture.so'
        library.parent.mkdir(parents=True);library.write_bytes(name.encode())
        items.append(dict(name=name,version=version,source_site_packages=str(base),dist_info=dist_info,
            wheel_tags=['py3-none-manylinux_2_17_x86_64'],files=[str(p.relative_to(base)) for p in [meta/'METADATA',meta/'WHEEL',meta/'RECORD',library]]))
    return dict(provider_python='/read-only/provider/python',provider_python_version=[3,12,1],
        provider_torch_version=gpu.TORCH['version'],distributions=items)


def test_exact_abi_neutral_cuda_provider_is_copied_independently_and_source_unchanged(tmp_path):
    inventory=provider_inventory(tmp_path)
    source=Path(inventory['distributions'][0]['source_site_packages'])
    before={str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    target=tmp_path/'new_gpu_site'
    result=gpu._copy_provider_inventory(inventory,target)
    assert len(result['distributions'])==14 and result['copy_method']=='independent_files'
    assert result['copied_bytes']>0 and result['source_modified'] is False
    for relative,data in before.items():
        assert (target/relative).read_bytes()==data
        assert (source/relative).read_bytes()==data
        assert not os.path.samefile(source/relative,target/relative)
    assert not (target/'torch').exists() and not (target/'triton').exists()
    resumed=gpu._copy_provider_inventory(inventory,target)
    assert resumed['copied_bytes']==0 and resumed['reused_identical_bytes']==result['copied_bytes']


@pytest.mark.parametrize('mutation,match',[
    (lambda inv:inv['distributions'][0].update(version='wrong'),'fourteen NVIDIA'),
    (lambda inv:inv['distributions'][0].update(wheel_tags=['cp312-cp312-linux_x86_64']),'CPython-specific'),
    (lambda inv:inv['distributions'][0]['files'].append('../old_site_packages/private'),'escaped'),
    (lambda inv:inv['distributions'][0]['files'].append('torch/_C.cpython-312.so'),'escaped'),
])
def test_cuda_provider_rejects_version_abi_or_path_escape(tmp_path,mutation,match):
    inventory=provider_inventory(tmp_path);mutation(inventory)
    with pytest.raises(gpu.BootstrapError,match=match):gpu._copy_provider_inventory(inventory,tmp_path/'new_gpu_site')


def test_provider_copy_breaks_existing_source_hardlink_without_modifying_source(tmp_path):
    inventory=provider_inventory(tmp_path)
    item=inventory['distributions'][0];relative=next(x for x in item['files'] if x.startswith('nvidia/'))
    source=Path(item['source_site_packages'])/relative
    target=tmp_path/'new_gpu_site';destination=target/relative;destination.parent.mkdir(parents=True)
    os.link(source,destination)
    before=source.read_bytes()
    gpu._copy_provider_inventory(inventory,target)
    assert source.read_bytes()==before and destination.read_bytes()==before
    assert not os.path.samefile(source,destination)


def test_provider_plan_requires_local_cp313_torch_and_keeps_all_cuda_dependency_installs_offline(tmp_path):
    spec,_=specification(tmp_path)
    with pytest.raises(gpu.BootstrapError,match='local SHA-pinned'):
        gpu.build_plan(spec,tmp_path,cuda_provider_python='/old/python')
    plan=gpu.build_plan(spec,tmp_path,cuda_provider_python='/old/python',
        torch_wheel=tmp_path/gpu.TORCH['name'],triton_wheel=tmp_path/gpu.TRITON['name'])
    for key in ['install_pinned_cuda_torch','install_cp313_triton']:
        command=plan['commands'][key]
        assert '--no-deps' in command and '--offline' in command and '--no-index' in command
        assert command[command.index('--python')+1].endswith('/gpu-venv/bin/python')
    assert plan['cuda_provider_python']=='/old/python'
