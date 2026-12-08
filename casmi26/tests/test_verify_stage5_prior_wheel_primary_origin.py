"""Mocked primary-metadata tests; no API, wheel install or model execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

MODULE = (Path(__file__).resolve().parents[1] / 'scripts' / 'verify_stage5_prior_wheel_primary_origin.py')


def fixture(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('prior_wheel_primary_unit', MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    name, version = 'unitpkg', '1.2.3'
    filename = 'unitpkg-1.2.3-py3-none-any.whl'
    path = tmp_path/filename
    license_ = b'UNIT_LICENSE_ORIGINAL_BYTES\r\n'
    metadata = b'Metadata-Version: 2.1\nName: unitpkg\nVersion: 1.2.3\nLicense: MIT\n\nunit fixture\n'
    member = 'unitpkg-1.2.3.dist-info/licenses/LICENSE'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('unitpkg-1.2.3.dist-info/METADATA', metadata)
        z.writestr(member, license_)
    row = {'name':name,'version':version,'filename':filename,'sha256':m.sha(path),'size_bytes':path.stat().st_size,
           'acquisition':m.ACQUISITION,'license_files':[{'path_in_wheel':member,
            'sha256':hashlib.sha256(license_).hexdigest(),'size_bytes':len(license_)}]}
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'wheels':[row]}))
    fragment = tmp_path/'fragment.json'
    fragment.write_text(json.dumps({'installation_policy':{'torch_provider':'system_cuda','torch_wheels_allowed':False},
        'assets':[{'source':str(path),'path':'wheels/'+filename,'role':'wheel','sha256':row['sha256']}]}))
    prior = tmp_path/'prior.json'
    prior.write_text(json.dumps({'wheels':[{k:row[k] for k in ['name','version','filename','sha256','size_bytes']}],
        'new_pypi_verification':[]}))
    monkeypatch.setattr(m,'EXPECTED',{name:version})
    monkeypatch.setattr(m,'MANIFEST_SHA',m.sha(manifest))
    monkeypatch.setattr(m,'FRAGMENT_SHA',m.sha(fragment))
    monkeypatch.setattr(m,'PRIOR_SHA',m.sha(prior))
    args = SimpleNamespace(manifest=manifest,fragment=fragment,prior_receipt=prior,output=tmp_path/'output')
    body = {'info':{'name':name,'version':version}, 'urls':[{'filename':filename,'size':row['size_bytes'],
        'packagetype':'bdist_wheel','digests':{'sha256':row['sha256']},
        'url':'https://files.pythonhosted.org/packages/unit/'+filename}]}
    return m,args,row,body,metadata,license_


def test_mocked_api_exact_wheel_and_original_license_bytes_are_preserved(tmp_path,monkeypatch):
    m,args,row,body,metadata,license_ = fixture(tmp_path,monkeypatch)
    calls = []
    original = (json.dumps(body,separators=(',',':'))+'\n').encode()
    def mocked_fetch(url):
        calls.append(url)
        return original
    result = m.execute(args,fetcher=mocked_fetch)
    assert calls == ['https://pypi.org/pypi/unitpkg/1.2.3/json']
    receipt = json.loads(Path(result['receipt']['path']).read_text())
    wheel = receipt['wheels'][0]
    assert Path(wheel['api_response']['path']).read_bytes() == original
    assert wheel['api_response_sha256'] == hashlib.sha256(original).hexdigest()
    evidence = wheel['license_evidence_files']
    assert Path(evidence[0]['path']).read_bytes() == metadata
    assert Path(evidence[1]['path']).read_bytes() == license_
    assert wheel['sha256'] == row['sha256']
    assert not wheel['wheel_downloaded_installed_imported_or_executed']
    assert receipt['new_wheel_downloads'] == 0


def test_plan_only_reads_pinned_local_roster_and_calls_no_api(tmp_path,monkeypatch):
    m,args,_,_,_,_ = fixture(tmp_path,monkeypatch)
    def forbidden(*args):
        raise AssertionError('no API is allowed while planning')
    monkeypatch.setattr(m,'urlopen',forbidden)
    rows,_ = m.prepare_plan(args)
    assert len(rows) == 1 and not rows[0]['prior_recorded_pypi_sha_verified']
    assert not args.output.exists()


@pytest.mark.parametrize('change', ['version','filename','sha','size','origin'])
def test_unmatched_release_identity_or_origin_is_blocked(tmp_path,monkeypatch,change):
    m,_,row,body,_,_ = fixture(tmp_path,monkeypatch)
    if change=='version':body['info']['version']='1.2.2'
    if change=='filename':body['urls'][0]['filename']='some-other-build.whl'
    if change=='sha':body['urls'][0]['digests']['sha256']='f'*64
    if change=='size':body['urls'][0]['size']+=1
    if change=='origin':body['urls'][0]['url']='https://www.kaggle.com/datasets/opaque/'+row['filename']
    with pytest.raises(ValueError):m.match_pypi_release(row,json.dumps(body).encode())


def test_corrupt_cached_wheel_is_detected_before_first_api_call(tmp_path,monkeypatch):
    m,args,row,_,_,_ = fixture(tmp_path,monkeypatch)
    (tmp_path/row['filename']).write_bytes(b'unknown replacement wheel')
    calls = []
    with pytest.raises(ValueError,match='size differs|SHA differs'):
        m.execute(args,fetcher=lambda url:calls.append(url))
    assert calls == [] and not args.output.exists()


def test_license_mismatch_never_creates_success_receipt(tmp_path,monkeypatch):
    m,args,_,body,_,_ = fixture(tmp_path,monkeypatch)
    manifest=json.loads(args.manifest.read_text())
    manifest['wheels'][0]['license_files'][0]['sha256']='e'*64
    args.manifest.write_text(json.dumps(manifest))
    monkeypatch.setattr(m,'MANIFEST_SHA',m.sha(args.manifest))
    with pytest.raises(ValueError,match='license bytes differ'):
        m.execute(args,fetcher=lambda url:json.dumps(body).encode())
    assert not (args.output/'prior_wheel_primary_origin_verified.json').exists()


def test_unknown_version_or_torch_replacement_is_not_downgraded(tmp_path,monkeypatch):
    m,args,_,_,_,_ = fixture(tmp_path,monkeypatch)
    manifest=json.loads(args.manifest.read_text())
    manifest['wheels'][0]['version']='9.9.9'
    args.manifest.write_text(json.dumps(manifest))
    monkeypatch.setattr(m,'MANIFEST_SHA',m.sha(args.manifest))
    with pytest.raises(ValueError,match='exact reviewed'):
        m.prepare_plan(args)


def test_original_api_fetch_is_restricted_to_release_json(tmp_path,monkeypatch):
    m,_,_,_,_,_ = fixture(tmp_path,monkeypatch)
    for bad in ['http://pypi.org/pypi/unitpkg/1/json','https://evil.example/pypi/unitpkg/1/json','https://pypi.org/simple/unitpkg/']:
        with pytest.raises(ValueError,match='Only bounded'):
            m.fetch_release_json(bad)
