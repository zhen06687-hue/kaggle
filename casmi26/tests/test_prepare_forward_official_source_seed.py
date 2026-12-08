"""Unit cache fixtures, not original-model or production approval evidence."""
import copy
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
import zipfile

import pytest

MODULE = (Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_forward_official_source_seed.py')


def module():
    spec = importlib.util.spec_from_file_location('private_author_seed_unit', MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def fixture(tmp_path, monkeypatch):
    m = module()
    root = tmp_path/'research'
    source = root/'source'/('ms-pred-'+m.COMMIT)
    releases = copy.deepcopy(m.RELEASES)
    urls = []
    for name, spec in releases.items():
        urls.append(spec['source_url'].replace('&dl=1', '&st=unit_hint&dl=0'))
        for component, row in spec['checkpoints'].items():
            path = write(root/row['path'], b'UNIT_CHECKPOINT_BYTES_'+component.encode())
            row['sha256'], row['bytes'] = m.sha(path), path.stat().st_size
        archive = root/spec['archive']
        with zipfile.ZipFile(archive, 'w') as z:
            for row in spec['checkpoints'].values():
                z.write(root/row['path'], row['member'])
        spec['sha256'], spec['bytes'] = m.sha(archive), archive.stat().st_size
    monkeypatch.setattr(m, 'RELEASES', releases)
    readme = ('Unit author README '+' '.join(urls)).encode()
    files = {'LICENSE': b'UNIT_MIT_LICENSE', 'README.md': readme,
             'src/ms_pred/model.py': b'# unit source', 'src/ms_pred/kernel.pyx': b'# unit cython'}
    for name, data in files.items():
        write(source/name, data)
    archive = root/'ms-pred-e2fc3a9.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, data in files.items():
            info = tarfile.TarInfo('ms-pred-'+m.COMMIT+'/'+name)
            info.size = len(data)
            tar.addfile(info, BytesIO(data))
    monkeypatch.setattr(m, 'ARCHIVE_SHA', m.sha(archive))
    monkeypatch.setattr(m, 'ARCHIVE_BYTES', archive.stat().st_size)
    monkeypatch.setattr(m, 'LICENSE_SHA', m.sha(source/'LICENSE'))
    monkeypatch.setattr(m, 'README_SHA', m.sha(source/'README.md'))
    tree = hashlib.sha256()
    for name in sorted(n for n in files if n.startswith('src/ms_pred/')):
        tree.update(name.encode()+b'\0')
        tree.update(bytes.fromhex(m.sha(source/name)))
    monkeypatch.setattr(m, 'TREE_SHA', tree.hexdigest())
    monkeypatch.setattr(m, 'TREE_COUNT', 2)
    return m, SimpleNamespace(research_root=root, output=tmp_path/'output'), source


def test_cached_author_seed_verifies_members_weights_and_readme_without_execution(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    result = m.prepare(args)
    inventory = json.loads(Path(result['author_inventory']['path']).read_text())
    receipt = json.loads(Path(result['official_forward_acquisition']['path']).read_text())
    assert inventory['author_archive_sha256'] == m.ARCHIVE_SHA
    assert inventory['author_commit'] == m.COMMIT
    assert len(inventory['members']) == 4
    assert len(receipt['checkpoints']) == 3 and len(receipt['archives']) == 2
    assert receipt['cached_bytes_verified_now_not_redownloaded']
    assert not receipt['network_or_remote_api_used']
    assert not receipt['model_loaded_or_executed']
    assert not receipt['remote_mapping_executed']
    assert not receipt['independent_weight_specific_license_document_claimed']
    assert not receipt['formal_compliance_receipt_created']
    for component, row in receipt['checkpoints'].items():
        assert row['sha256'] == row['zip_member_sha256']
        assert '&dl=1' in row['source_url'] and 'st=unit_hint' in row['author_readme_source_urls'][0]
    assert 'UNIT_CHECKPOINT_BYTES' not in Path(result['official_forward_acquisition']['path']).read_text()


def test_unknown_release_and_wrong_readme_origin_are_blocked(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='Unknown/unreviewed'):
        m.verify_cached_release('participant_kaggle_black_box', args.research_root, '')
    with pytest.raises(ValueError, match='not linked'):
        m.verify_cached_release('glacier_msg', args.research_root, 'README without the original-author link')


def test_changed_checkpoint_file_is_not_accepted_from_filename(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    (args.research_root/'glacier_msg/best.ckpt').write_bytes(b'unknown replacement weight')
    with pytest.raises(ValueError, match='size differs|SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_changed_archive_blocks_even_when_extracted_checkpoint_unchanged(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    (args.research_root/'glacier_msg.zip').write_bytes(b'not the author archive')
    with pytest.raises(ValueError, match='size differs|SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_unknown_additional_checkpoint_inside_source_zip_fails_closed(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    spec = m.RELEASES['glacier_msg']
    archive = args.research_root/spec['archive']
    with zipfile.ZipFile(archive, 'a') as z:
        z.writestr('unknown-nist.ckpt', b'UNIT_UNKNOWN_WEIGHT')
    spec['sha256'], spec['bytes'] = m.sha(archive), archive.stat().st_size
    with pytest.raises(ValueError, match='Unknown checkpoint'):
        m.prepare(args)
    assert not args.output.exists()


def test_changed_source_or_license_cannot_reuse_pinned_archive_identity(tmp_path, monkeypatch):
    m, args, source = fixture(tmp_path, monkeypatch)
    (source/'src/ms_pred/model.py').write_bytes(b'changed code')
    with pytest.raises(ValueError, match='source tree differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_source_bytes_must_also_match_the_actual_pinned_archive(tmp_path, monkeypatch):
    m, args, source = fixture(tmp_path, monkeypatch)
    changed = b'# unit but modified source'
    (source/'src/ms_pred/model.py').write_bytes(changed)
    tree = hashlib.sha256()
    for name in ('src/ms_pred/kernel.pyx', 'src/ms_pred/model.py'):
        tree.update(name.encode()+b'\0')
        tree.update(bytes.fromhex(m.sha(source/name)))
    monkeypatch.setattr(m, 'TREE_SHA', tree.hexdigest())
    with pytest.raises(ValueError, match='size differs|SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_download_link_normalization_preserves_folder_and_rlkey():
    m = module()
    actual = m.canonical_download_url('https://www.dropbox.com/scl/fo/one/two?rlkey=original&st=ui&dl=0')
    assert actual == 'https://www.dropbox.com/scl/fo/one/two?rlkey=original&dl=1'
    with pytest.raises(ValueError, match='not an original-author'):
        m.canonical_download_url('https://www.kaggle.com/datasets/opaque/weights')


def test_existing_seed_cannot_be_overwritten(tmp_path, monkeypatch):
    m, args, _ = fixture(tmp_path, monkeypatch)
    result = m.prepare(args)
    before = Path(result['official_forward_acquisition']['path']).read_bytes()
    with pytest.raises(FileExistsError):
        m.prepare(args)
    assert Path(result['official_forward_acquisition']['path']).read_bytes() == before
