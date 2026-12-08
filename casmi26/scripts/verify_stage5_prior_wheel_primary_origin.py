#!/usr/bin/env python3
"""Plan or verify ten cached Stage4 wheel origins against release-specific PyPI.

Default mode is entirely local and makes no network requests. Only Root should
run --execute. No wheel is downloaded, imported, installed or executed. The old
SciPy/LightGBM boolean verification records are retained as history; because
they did not save raw API bodies/URLs, they cannot substitute for those bytes.
"""
import argparse
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen
import zipfile

MANIFEST_SHA = '9d22bace695dceeb43dd768a5132d0c74b8ad7f2e8e2bb4cace6737efdaef6fc'
FRAGMENT_SHA = 'd04451b6792df74c45bfa9549df133d5d1b732fb647f68141503bb2c2169f84e'
PRIOR_SHA = 'a9ca299388393383b7f80b0ede3d3021509a59ea85aa0e26bed5b3efe3105f48'
ACQUISITION = 'readonly_reuse_prior_verified_stage4_wheel'
EXPECTED = {'lightgbm':'4.6.0', 'llvmlite':'0.50.0', 'numba':'0.68.1', 'numpy':'2.5.5',
            'pillow':'13.0.0', 'polars':'2.2.0', 'polars-runtime-32':'2.2.0',
            'pyarrow':'26.0.1', 'rdkit':'2026.3.3', 'scipy':'1.18.1'}
MAX_API_BYTES = 16*1024*1024
MAX_LICENSE_BYTES = 4*1024*1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def actual(path, expected=None, size=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Actual regular wheel/evidence file is absent')
    before = path.stat()
    require(size is None or before.st_size == size, 'Actual wheel/evidence size differs')
    observed = sha(path)
    require(expected is None or observed == expected, 'Actual wheel/evidence SHA differs')
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Actual wheel/evidence changed while hashing')
    return {'path': str(path.resolve()), 'sha256': observed, 'size_bytes': before.st_size}


def canonical_name(value):
    return re.sub(r'[-_.]+', '-', value).lower()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open('xb') as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())


def prepare_plan(args):
    evidence = {'manifest': actual(args.manifest, MANIFEST_SHA),
                'fragment': actual(args.fragment, FRAGMENT_SHA),
                'prior_receipt': actual(args.prior_receipt, PRIOR_SHA)}
    manifest = json.loads(Path(args.manifest).read_text())
    fragment = json.loads(Path(args.fragment).read_text())
    prior = json.loads(Path(args.prior_receipt).read_text())
    require(fragment.get('installation_policy', {}).get('torch_provider') == 'system_cuda'
            and fragment.get('installation_policy', {}).get('torch_wheels_allowed') is False,
            'The actual dependency fragment does not preserve system CUDA Torch')
    selected = [row for row in manifest['wheels'] if row.get('acquisition') == ACQUISITION]
    require(len(selected) == len(EXPECTED) and {canonical_name(row['name']):row['version'] for row in selected} == EXPECTED,
            'Prior wheel name/version roster differs from the exact reviewed ten releases')
    rows = []
    for row in sorted(selected, key=lambda r:r['filename']):
        name = canonical_name(row['name'])
        require(not re.match(r'(?:torch|torchvision|torchaudio|nvidia|triton)(?:[-_]|$)', name, re.I),
                'Torch/CUDA replacement distribution is forbidden')
        require(Path(row['filename']).name == row['filename'] and row['filename'].endswith('.whl'), 'Unsafe or non-wheel filename')
        assets = [asset for asset in fragment['assets'] if asset.get('path') == 'wheels/'+row['filename']]
        require(len(assets) == 1 and assets[0].get('role') == 'wheel' and assets[0]['sha256'] == row['sha256'],
                'Actual dependency fragment does not uniquely bind the prior wheel')
        prior_rows = [item for item in prior['wheels'] if item.get('filename') == row['filename']]
        require(len(prior_rows) == 1 and all(prior_rows[0][key] == row[key] for key in ('name','version','sha256','size_bytes')),
                'Prior recorded wheel identity differs from the current exact wheel')
        historical = [item for item in prior.get('new_pypi_verification', []) if item.get('filename') == row['filename']]
        require(len(historical) <= 1 and (not historical or historical[0].get('pypi_sha_verified') is True
                and historical[0]['sha256'] == row['sha256'] and historical[0]['size_bytes'] == row['size_bytes']),
                'Prior PyPI verification reference is inconsistent')
        api_url = 'https://pypi.org/pypi/'+quote(name, safe='')+'/'+quote(row['version'], safe='')+'/json'
        rows.append({**row, 'name':name, 'wheel_path':assets[0]['source'], 'api_url':api_url,
                     'prior_recorded_pypi_sha_verified':bool(historical),
                     'prior_raw_api_body_or_provider_url_available':False})
    return rows, evidence


def fetch_release_json(api_url):
    parsed = urlsplit(api_url)
    require(parsed.scheme == 'https' and parsed.hostname == 'pypi.org' and parsed.path.startswith('/pypi/')
            and parsed.path.endswith('/json') and not parsed.query and not parsed.fragment,
            'Only bounded release-specific original PyPI JSON URLs are permitted')
    request = Request(api_url, headers={'Accept':'application/json', 'User-Agent':'CASMI26-primary-origin-audit/1'})
    with urlopen(request, timeout=30) as response:
        require(response.status == 200 and response.geturl() == api_url, 'Unexpected PyPI API status or redirect')
        payload = response.read(MAX_API_BYTES+1)
    require(0 < len(payload) <= MAX_API_BYTES, 'Oversized or empty PyPI release JSON')
    return payload


def match_pypi_release(row, body):
    response = json.loads(body)
    require(canonical_name(response.get('info', {}).get('name', '')) == canonical_name(row['name'])
            and response['info'].get('version') == row['version'], 'PyPI name/version differs; never downgrade or guess')
    matches = [item for item in response.get('urls', []) if item.get('filename') == row['filename']]
    require(len(matches) == 1, 'Exact wheel filename is absent or ambiguous in its PyPI release')
    provider = matches[0]
    require(provider.get('packagetype') == 'bdist_wheel' and provider.get('digests', {}).get('sha256') == row['sha256']
            and provider.get('size') == row['size_bytes'], 'Provider wheel SHA/size differs from the actual cached identity')
    url = urlsplit(provider.get('url', ''))
    require(url.scheme == 'https' and url.hostname == 'files.pythonhosted.org' and not url.username
            and not url.password and not url.query and not url.fragment
            and unquote(url.path.rsplit('/',1)[-1]) == row['filename'], 'Unknown or mismatched PyPI wheel origin URL')
    return provider


def extract_license_evidence(row, destination):
    path = Path(row['wheel_path'])
    evidence = []
    with zipfile.ZipFile(path) as wheel:
        names = [member.filename for member in wheel.infolist() if not member.is_dir()]
        metadata_names = [name for name in names if name.endswith('.dist-info/METADATA')]
        require(len(metadata_names) == 1 and names.count(metadata_names[0]) == 1, 'Wheel has no unique original METADATA')
        metadata_name = metadata_names[0]
        require(wheel.getinfo(metadata_name).file_size <= MAX_LICENSE_BYTES, 'Oversized wheel METADATA')
        raw = wheel.read(metadata_name)
        metadata = BytesParser().parsebytes(raw)
        require(canonical_name(metadata.get('Name','')) == row['name'] and metadata.get('Version') == row['version'],
                'Wheel original METADATA name/version differs')
        metadata_path = Path(destination)/'METADATA'
        write_bytes(metadata_path, raw)
        evidence.append({**actual(metadata_path), 'path_in_wheel':metadata_name,
                         'kind':'original_wheel_metadata_bytes_license_fields_retained'})
        for i, declared in enumerate(row.get('license_files', [])):
            member = declared['path_in_wheel']
            require(names.count(member) == 1, 'Declared original wheel license member is absent or ambiguous')
            info = wheel.getinfo(member)
            require(info.file_size == declared['size_bytes'] and info.file_size <= MAX_LICENSE_BYTES,
                    'Declared original wheel license size differs')
            raw = wheel.read(member)
            require(hashlib.sha256(raw).hexdigest() == declared['sha256'], 'Original wheel license bytes differ from the actual manifest')
            target = Path(destination)/(str(i).zfill(3)+'-'+Path(member).name)
            write_bytes(target, raw)
            evidence.append({**actual(target), 'path_in_wheel':member, 'kind':'original_wheel_license_file_bytes'})
    return evidence


def execute(args, *, fetcher=fetch_release_json):
    rows, input_evidence = prepare_plan(args)
    output = Path(args.output)
    require(not output.exists(), 'A new immutable output directory is required')
    # Actual wheels must all be intact before the first API call.
    wheels = {row['filename']:actual(row['wheel_path'], row['sha256'], row['size_bytes']) for row in rows}
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    results = []
    for row in rows:
        body = fetcher(row['api_url'])
        require(isinstance(body, bytes), 'API fetcher must retain exact original response bytes')
        provider = match_pypi_release(row, body)
        api_path = output/'api-original-bodies'/(row['name']+'-'+row['version']+'.json')
        write_bytes(api_path, body)
        api_evidence = actual(api_path)
        license_files = extract_license_evidence(row, output/'license-evidence'/row['filename'])
        # Recheck the file entity/hash after metadata inspection before success.
        actual(row['wheel_path'], row['sha256'], row['size_bytes'])
        results.append({'filename':row['filename'], 'name':row['name'], 'version':row['version'],
            'sha256':row['sha256'], 'size_bytes':row['size_bytes'], 'wheel':wheels[row['filename']],
            'source_url':provider['url'], 'api_url':row['api_url'],
            'api_response_sha256':api_evidence['sha256'], 'api_response':api_evidence,
            'license_evidence_files':license_files,
            'prior_recorded_pypi_sha_verified':row['prior_recorded_pypi_sha_verified'],
            'prior_record_was_not_a_saved_api_body':True,
            'current_exact_release_filename_sha_and_bytes_verified':True,
            'wheel_downloaded_installed_imported_or_executed':False})
    receipt = {'status':'ACTUAL_PRIOR_WHEELS_PYPI_PRIMARY_ORIGINS_BYTE_VERIFIED',
        'format':'stage5-prior-wheel-primary-origin-verification-v1', 'wheels':results,
        'input_evidence':input_evidence, 'actual_prior_wheels_verified':len(results),
        'actual_release_json_gets':len(results), 'prior_verified_flags_retained_as_history_only':True,
        'new_wheel_downloads':0, 'wheel_installation_or_execution_performed':False,
        'torch_or_cuda_wheels_touched':False, 'remote_or_kaggle_operations_performed':False,
        'formal_compliance_receipt_created':False,
        'helper_sha256':sha(__file__), 'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    target = output/'prior_wheel_primary_origin_verified.json'
    write_json(target, receipt)
    return {'status':receipt['status'], 'actual_prior_wheels_verified':len(results), 'receipt':actual(target),
            'formal_compliance_receipt_created':False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('/workspace/private-autodl/stage5-kaggle-wheelhouse/wheelhouse_manifest.json'))
    p.add_argument('--fragment', type=Path, default=Path('/workspace/private-autodl/stage5-kaggle-wheelhouse/bundle_dependencies_fragment.json'))
    p.add_argument('--prior-receipt', type=Path, default=Path('/workspace/private-autodl/stage4_wheelhouse_verified_private.json'))
    p.add_argument('--output', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    try:
        if not a.execute:
            rows, _ = prepare_plan(a)
            result = {'status':'OFFLINE_PRIOR_WHEEL_PRIMARY_ORIGIN_PLAN_ONLY', 'network_requests_performed':0,
                'exact_releases':[{'name':r['name'],'version':r['version'],'filename':r['filename'],
                    'api_url':r['api_url'],'prior_recorded_pypi_sha_verified':r['prior_recorded_pypi_sha_verified']} for r in rows],
                'planned_release_json_gets_missing_actual_response_body':len(rows),
                'note':'Two old verification booleans do not preserve raw PyPI response bytes or provider URL; they are not relabelled as complete body evidence.',
                'formal_compliance_receipt_created':False}
        else:
            require(a.output is not None, 'An explicit new output directory is required for execution')
            result = execute(a)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        print(json.dumps({'status':'BLOCKED_PRIOR_WHEEL_PRIMARY_ORIGIN_VERIFICATION','reason':str(exc),
                          'formal_compliance_receipt_created':False},sort_keys=True))
        return 78
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
