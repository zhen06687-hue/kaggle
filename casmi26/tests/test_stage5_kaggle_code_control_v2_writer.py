"""Control-only generator binding fixtures; no actual Kaggle result is created."""
import ast
import importlib.util
import json
from pathlib import Path
import pytest

HERE=Path(__file__).parent
s=importlib.util.spec_from_file_location('v2_inherited_fixtures',HERE/'test_stage5_kaggle_code_control_v2_inherited.py')
t=importlib.util.module_from_spec(s);s.loader.exec_module(t);M=t.M
INVENTORY=HERE.parent/'docs/source_snapshots/stage5_source_inventory_r8_original.json'
PROJECT=HERE.parent

def make_missing_writer_fixture(tmp_path,monkeypatch):
 options=t.fixture(tmp_path,monkeypatch)
 writer=options['project_root']/M.WRITER_PATH
 writer.write_bytes((PROJECT/M.WRITER_PATH).read_bytes())
 manifest=M.read(options['formal_manifest_path'])
 manifest['files']=[r for r in manifest['files'] if r['path']!=M.WRITER_PATH]
 t.dump(options['formal_manifest_path'],manifest)
 formal_sha=M.sha(options['formal_manifest_path']);options['formal_manifest_sha256']=formal_sha
 inv=M.read(options['inventory_path']);inv['bundle_manifest_sha256']=formal_sha
 inv['assets']=[{k:r[k] for k in ('path','sha256','size_bytes')} for r in manifest['files']]+[
  {'path':'stage5_bundle_manifest.json','sha256':formal_sha,'size_bytes':options['formal_manifest_path'].stat().st_size}]
 t.dump(options['inventory_path'],inv);options['inventory_sha256']=M.sha(options['inventory_path'])
 ready=M.read(options['ready_path']);ready.update(files=len(inv['assets']),total_bytes=sum(r['size_bytes'] for r in inv['assets']),
  bundle_manifest_sha256=formal_sha,inventory_raw_sha256=M.sha(options['inventory_path']),inventory_binding_sha256=M.digest(inv))
 t.dump(options['ready_path'],ready);options['ready_sha256']=M.sha(options['ready_path'])
 options.update(writer_inventory_path=INVENTORY,writer_inventory_sha256=M.WRITER_INVENTORY_SHA)
 return options


def test_actual_writer_missing_from_actual_dev_is_bound_to_real_inventory_read_only():
 actual_root=__import__('os').getenv('CASMI26_STAGE5_SMALL_RETURN_ROOT')
 if not actual_root:pytest.skip('opt-in actual small development manifest not provided')
 actual=Path(actual_root)/'r8_v3_dev_manifest_actual_return_r1/stage5/release/stage5-r8-release-runtime-v3/dev-bundle/stage5_bundle_manifest.json'
 if not actual.exists():pytest.skip('actual small development manifest not provided')
 manifest=M.read(actual);before=actual.read_bytes()
 assert len(manifest['files'])==385 and not [r for r in manifest['files'] if r['path']==M.WRITER_PATH]
 binding=M.notebook_writer_binding(manifest,PROJECT,writer_inventory_path=INVENTORY,writer_inventory_sha256=M.WRITER_INVENTORY_SHA)
 assert binding['scope']=='control_only_notebook_generator' and binding['packaged_in_formal_bundle'] is False
 assert binding['sha256']==M.WRITER_SHA and binding['size_bytes']==16332
 assert binding['original_frozen_source_inventory']['sha256']==M.WRITER_INVENTORY_SHA
 assert actual.read_bytes()==before


def test_missing_packaged_writer_uses_separate_explicit_binding_not_asset_map(tmp_path,monkeypatch):
 options=make_missing_writer_fixture(tmp_path,monkeypatch);before=options['formal_manifest_path'].read_bytes()
 result=M.prepare(**options)
 binding=result['inputs']['notebook_writer_binding']
 assert binding['packaged_in_formal_bundle'] is False and binding['formal_asset_map_modified_or_writer_asset_fabricated'] is False
 assert M.WRITER_PATH not in result['inputs']['source_files']
 assert options['formal_manifest_path'].read_bytes()==before
 control=M.Controller(options['work']);out=control.operate('status')
 assert out['notebook_writer']['packaged_in_formal_bundle'] is False
 assert out['notebook_writer']['sha256']==M.WRITER_SHA
 assert out['controller_source_sha256']==M.sha(M.__file__)
 assert M.prepare(**options)==result
 metadata=M.read(options['work']/'kernel-metadata.json')
 assert metadata['enable_gpu'] is True and metadata['enable_internet'] is False


@pytest.mark.parametrize('case',['missing_inventory','wrong_expected_sha','changed_inventory_bytes','changed_writer','writer_symlink','inventory_symlink','wrong_bundle_role'])
def test_control_writer_binding_fails_closed(tmp_path,monkeypatch,case):
 options=make_missing_writer_fixture(tmp_path,monkeypatch);manifest=M.read(options['formal_manifest_path'])
 kw={'writer_inventory_path':options['writer_inventory_path'],'writer_inventory_sha256':options['writer_inventory_sha256']}
 if case=='missing_inventory':kw={}
 elif case=='wrong_expected_sha':kw['writer_inventory_sha256']='0'*64
 elif case=='changed_inventory_bytes':
  p=tmp_path/'changed-inventory.json';p.write_bytes(INVENTORY.read_bytes()+b' ');kw['writer_inventory_path']=p
 elif case=='changed_writer':(options['project_root']/M.WRITER_PATH).write_text('# changed')
 elif case=='writer_symlink':
  p=options['project_root']/M.WRITER_PATH;body=p.read_bytes();p.unlink();q=tmp_path/'outside-writer.py';q.write_bytes(body);p.symlink_to(q)
 elif case=='inventory_symlink':
  p=tmp_path/'inventory-alias.json';p.symlink_to(INVENTORY);kw['writer_inventory_path']=p
 elif case=='wrong_bundle_role':manifest['files'].append({'path':M.WRITER_PATH,'role':'proof','sha256':M.WRITER_SHA,'size_bytes':M.WRITER_BYTES})
 with pytest.raises(M.ControlError):M.notebook_writer_binding(manifest,options['project_root'],**kw)
 assert not options['work'].exists()


@pytest.mark.parametrize('case',['wrong_count','wrong_writer_entry','unsafe_relative_member'])
def test_semantic_inventory_contract_fails_even_with_fixture_rehash(tmp_path,monkeypatch,case):
 options=make_missing_writer_fixture(tmp_path,monkeypatch);doc=M.read(INVENTORY)
 if case=='wrong_count':doc.pop(next(k for k in doc if k!=M.WRITER_INVENTORY_KEY))
 elif case=='wrong_writer_entry':doc[M.WRITER_INVENTORY_KEY]['bytes']+=1
 elif case=='unsafe_relative_member':doc['casmi26/../escape']=doc.pop(next(k for k in doc if k!=M.WRITER_INVENTORY_KEY))
 p=t.dump(tmp_path/'semantic-inventory.json',doc);sha=M.sha(p);monkeypatch.setattr(M,'WRITER_INVENTORY_SHA',sha)
 with pytest.raises(M.ControlError):M.notebook_writer_binding(M.read(options['formal_manifest_path']),options['project_root'],writer_inventory_path=p,writer_inventory_sha256=sha)


def test_prepared_writer_drift_blocks_before_any_fake_api_write(tmp_path,monkeypatch):
 options=make_missing_writer_fixture(tmp_path,monkeypatch);M.prepare(**options)
 backend=t.FakeBackend(options);control=M.Controller(options['work'],backend=backend)
 (options['project_root']/M.WRITER_PATH).write_text('# tampered control-only writer')
 with pytest.raises(M.ControlError,match='control_only_writer'):control.operate('save-once')
 assert backend.saves==backend.submits==0


def test_all_formal_source_validation_remains_required(tmp_path,monkeypatch):
 options=make_missing_writer_fixture(tmp_path,monkeypatch)
 (options['project_root']/'src/inference/stage5_runtime.py').write_text('# tampered packaged runtime')
 with pytest.raises(M.ControlError,match='sealed_scientific_source'):M.prepare(**options)
 assert not options['work'].exists()


def test_packaged_writer_branch_remains_backward_compatible(tmp_path,monkeypatch):
 options=t.fixture(tmp_path,monkeypatch);result=M.prepare(**options)
 assert result['inputs']['notebook_writer_binding']['scope']=='measured_formal_bundle_source_asset'
 assert result['inputs']['notebook_writer_binding']['packaged_in_formal_bundle'] is True
 assert result['inputs']['writer_inventory_path'] is None
 assert M.WRITER_PATH in result['inputs']['source_files']


def test_frozen_api_once_only_and_generation_implementation_unchanged():
 old=ast.parse((HERE.parent/'scripts/stage5_kaggle_code_control.py').read_text());new=ast.parse(Path(M.__file__).read_text())
 def nodes(tree):return {n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 a,b=nodes(old),nodes(new)
 for name in ('_generate','NativeBackend','explicit_api_controller'):
  assert ast.dump(a[name],include_attributes=False)==ast.dump(b[name],include_attributes=False)
 ca,cb=nodes(a['Controller']),nodes(b['Controller'])
 for name,node in ca.items():
  if name not in {'_unchanged','public'}:assert ast.dump(node,include_attributes=False)==ast.dump(cb[name],include_attributes=False)
 assert M.sha(HERE.parent/'scripts/stage5_kaggle_code_control.py')=='9bfa97371086c8802cb6decc15b393f7424ce4792bea9909c9e02d1663cfb033'
