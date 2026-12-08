"""Small local file-safety fixtures; no actual remote install is performed."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/install_stage5_r8_license_supplement_v1.py'
s=importlib.util.spec_from_file_location('license_supplement',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def put(path,body):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body);return path

@pytest.fixture
def inputs(tmp_path,monkeypatch):
 base=tmp_path/'stage5';source=base/'source/repo-r8/casmi26';source.mkdir(parents=True)
 inv=base/'source/inventory.json';arc=put(base/'source/archive.tar.gz',b'original sealed archive fixture')
 rows={}
 for i in range(347):
  name='src/file_%03d.py'%i;p=put(source/name,('unchanged source fixture '+str(i)).encode())
  rows['casmi26/'+name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 put(inv,m.bytes_json(rows));(base/'provenance').mkdir()
 monkeypatch.setattr(m,'ROOT',base);monkeypatch.setattr(m,'SOURCE',source);monkeypatch.setattr(m,'INVENTORY',inv)
 monkeypatch.setattr(m,'ARCHIVE',arc);monkeypatch.setattr(m,'RECEIPT_ROOT',base/'provenance/supplement-phase')
 monkeypatch.setattr(m,'INVENTORY_SHA',hashlib.sha256(inv.read_bytes()).hexdigest())
 monkeypatch.setattr(m,'ARCHIVE_SHA',hashlib.sha256(arc.read_bytes()).hexdigest())
 monkeypatch.setattr(m,'APPROVED_UID',os.getuid())
 # License is an actual tracked public notice; the small provenance JSON is
 # a synthetic contract fixture, never a claimed actual Git execution receipt.
 lic=put(base/'staged/LICENSE',(Path(__file__).resolve().parents[1]/'LICENSE').read_bytes())
 doc={'format':'stage5-git-tracked-license-source-v1','git_commit_sha1':m.GIT_COMMIT_SHA1,
  'git_blob_sha1':m.LICENSE_BLOB_SHA1,'tracked_path':'casmi26/LICENSE',
  'file_sha256':m.LICENSE_SHA,'size_bytes':m.LICENSE_SIZE,
  'tracked_regular_file':True,'commit_blob_binding_verified':True}
 git=put(base/'staged/git_source_actual.json',m.bytes_json(doc))
 monkeypatch.setattr(m,'GIT_PROVENANCE_SHA',hashlib.sha256(git.read_bytes()).hexdigest())
 return SimpleNamespace(staged_license=lic,git_provenance_receipt=git,git_provenance_sha256=m.GIT_PROVENANCE_SHA)

def test_preflight_is_read_only_and_actual_git_blob_is_bound(inputs):
 before=m.snapshot();result=m.preflight(inputs)
 assert result['status']=='READ_ONLY_LICENSE_SUPPLEMENT_PREFLIGHT_VERIFIED'
 assert result['git_commit_sha1']==m.GIT_COMMIT_SHA1
 assert result['git_blob_sha1']==m.LICENSE_BLOB_SHA1
 assert m.snapshot()==before and not m.RECEIPT_ROOT.exists() and not (m.SOURCE/'LICENSE').exists()

def test_installs_only_exact_leaf_and_preserves347_inventory_archive_bytes(inputs):
 before=m.snapshot();out=m.install(inputs)
 assert out['status']=='ACTUAL_GIT_PINNED_LICENSE_SUPPLEMENT_INSTALLED'
 assert out['original_R8_sealed_member_count']==347
 assert out['separate_nonnumeric_legal_supplement_count']==1
 assert out['sealed_original_claimed_as_348_members'] is False
 assert out['full_CV_native400_Kaggle_or_compliance_success_claimed'] is False
 assert m.snapshot()==before
 assert (m.SOURCE/'LICENSE').read_bytes()==inputs.staged_license.read_bytes()
 assert (m.SOURCE/'LICENSE').stat().st_mode&0o777==0o644
 assert m.read(m.RECEIPT_ROOT/'installation_actual.json')==out
 with pytest.raises(ValueError,match='absent_no_overwrite'):m.install(inputs)

@pytest.mark.parametrize('kind',['target_exists','stage_wrong','inventory_wrong','archive_wrong','source_wrong','source_symlink','staged_symlink','receipt_scope_exists','git_wrong_sha'])
def test_invalid_inputs_never_create_target_or_phase(inputs,kind):
 target=m.SOURCE/'LICENSE'
 if kind=='target_exists':target.write_bytes(b'never overwrite')
 elif kind=='stage_wrong':inputs.staged_license.write_bytes(b'wrong')
 elif kind=='inventory_wrong':m.INVENTORY.write_bytes(b'{}')
 elif kind=='archive_wrong':m.ARCHIVE.write_bytes(b'wrong')
 elif kind=='source_wrong':(m.SOURCE/'src/file_004.py').write_bytes(b'wrong')
 elif kind=='source_symlink':
  p=m.SOURCE/'src/file_004.py';b=p.read_bytes();p.unlink();outside=put(m.ROOT/'outside.py',b);p.symlink_to(outside)
 elif kind=='staged_symlink':
  p=inputs.staged_license;b=p.read_bytes();p.unlink();outside=put(m.ROOT/'outside-license',b);p.symlink_to(outside)
 elif kind=='receipt_scope_exists':m.RECEIPT_ROOT.mkdir()
 elif kind=='git_wrong_sha':inputs.git_provenance_sha256='0'*64
 with pytest.raises((ValueError,FileNotFoundError)):m.install(inputs)
 assert not (m.RECEIPT_ROOT/'installation_actual.json').exists()
 if kind!='target_exists':assert not target.exists()


def test_fsync_failure_does_not_claim_success_or_retry(inputs,monkeypatch):
 original=m.fsync_directory
 def fail_on_source(path):
  if Path(path)==m.SOURCE:raise OSError('explicit fixture fsync failure')
  return original(path)
 monkeypatch.setattr(m,'fsync_directory',fail_on_source)
 with pytest.raises(OSError):m.install(inputs)
 assert (m.SOURCE/'LICENSE').read_bytes()==inputs.staged_license.read_bytes()
 failure=m.read(m.RECEIPT_ROOT/'failure_actual.json')
 assert failure['status']=='FAILED_ROOT_RECONCILIATION_REQUIRED' and failure['success_claimed'] is False
 assert not (m.RECEIPT_ROOT/'installation_actual.json').exists()
 with pytest.raises(ValueError):m.install(inputs)


def test_source_change_after_install_is_preserved_and_failed_not_false_success(inputs,monkeypatch):
 original=m.durable_new
 def change_source(path,body,mode=0o600):
  original(path,body,mode)
  if Path(path)==m.SOURCE/'LICENSE':(m.SOURCE/'src/file_004.py').write_bytes(b'external fixture change')
 monkeypatch.setattr(m,'durable_new',change_source)
 with pytest.raises(ValueError):m.install(inputs)
 assert (m.SOURCE/'LICENSE').exists()
 assert m.read(m.RECEIPT_ROOT/'failure_actual.json')['success_claimed'] is False
 assert not (m.RECEIPT_ROOT/'installation_actual.json').exists()


def test_final_receipt_dir_fsync_error_requires_failed_exit_and_failure_precedence(inputs,monkeypatch):
 original=m.fsync_directory;phase_calls=0
 def fail_final_receipt(path):
  nonlocal phase_calls
  if Path(path)==m.RECEIPT_ROOT:
   phase_calls+=1
   if phase_calls==2:raise OSError('explicit fixture final receipt directory fsync failure')
  return original(path)
 monkeypatch.setattr(m,'fsync_directory',fail_final_receipt)
 with pytest.raises(OSError):m.install(inputs)
 # A complete-looking file can survive failure of its directory fsync. The
 # actual nonzero process result plus higher-precedence failure must block it.
 candidate=m.read(m.RECEIPT_ROOT/'installation_actual.json')
 assert candidate['success_acceptance_requires_actual_exit_zero_and_no_failure_receipt'] is True
 assert candidate['failure_actual_receipt_has_precedence_over_this_file'] is True
 assert m.read(m.RECEIPT_ROOT/'failure_actual.json')['status']=='FAILED_ROOT_RECONCILIATION_REQUIRED'
