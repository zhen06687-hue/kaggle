"""Binary fixture tests; no competition training rows are parsed."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

MODULE = (Path(__file__).resolve().parents[1] / 'scripts' / 'verify_official_zip_training_member_bridge.py')


def fixture(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('official_byte_bridge_fixture', MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    payload = b'UNIT_BINARY_PAYLOAD_NEVER_A_PARQUET_FILE'
    archive = tmp_path/'official.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('train.parquet', payload)
    import hashlib
    monkeypatch.setattr(m, 'ZIP_SHA', m.sha(archive))
    monkeypatch.setattr(m, 'ZIP_BYTES', archive.stat().st_size)
    monkeypatch.setattr(m, 'TRAIN_SHA', hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(m, 'TRAIN_BYTES', len(payload))
    receipt = tmp_path/'acquisition.json'
    receipt.write_text(json.dumps({'sources': [{'source': 'official', 'status': 'complete',
        'sha256': m.ZIP_SHA, 'size_bytes': m.ZIP_BYTES}], 'official_raw_files': [
            {'path': '/original/train.parquet', 'sha256': m.TRAIN_SHA, 'size_bytes': m.TRAIN_BYTES}]}))
    monkeypatch.setattr(m, 'ACQUISITION_SHA', m.sha(receipt))
    return m, SimpleNamespace(acquisition=receipt, archive=archive, output=tmp_path/'output')


def test_binary_bridge_does_not_require_or_parse_parquet_rows(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    result = m.prepare(args)
    d = json.loads(Path(result['bridge']['path']).read_text())
    assert d['actual_member']['sha256'] == m.TRAIN_SHA
    assert not d['parquet_or_query_gt_rows_parsed']
    assert not d['archive_extracted']
    assert not d['legacy_pipeline_reexecuted']
    assert not result['formal_compliance_receipt_created']
    assert 'UNIT_BINARY_PAYLOAD' not in Path(result['bridge']['path']).read_text()


def test_changed_member_content_cannot_use_original_identity(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(m, 'TRAIN_SHA', '0'*64)
    d = json.loads(args.acquisition.read_text())
    d['official_raw_files'][0]['sha256'] = m.TRAIN_SHA
    args.acquisition.write_text(json.dumps(d))
    monkeypatch.setattr(m, 'ACQUISITION_SHA', m.sha(args.acquisition))
    with pytest.raises(ValueError, match='member byte SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_duplicate_train_member_is_not_silently_selected(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    with pytest.warns(UserWarning):
        with zipfile.ZipFile(args.archive, 'a') as z:
            z.writestr('train.parquet', b'UNIT_BINARY_PAYLOAD_NEVER_A_PARQUET_FILE')
    monkeypatch.setattr(m, 'ZIP_SHA', m.sha(args.archive))
    monkeypatch.setattr(m, 'ZIP_BYTES', args.archive.stat().st_size)
    d = json.loads(args.acquisition.read_text())
    d['sources'][0].update(sha256=m.ZIP_SHA, size_bytes=m.ZIP_BYTES)
    args.acquisition.write_text(json.dumps(d))
    monkeypatch.setattr(m, 'ACQUISITION_SHA', m.sha(args.acquisition))
    with pytest.raises(ValueError, match='uniquely contain'):
        m.prepare(args)
    assert not args.output.exists()
