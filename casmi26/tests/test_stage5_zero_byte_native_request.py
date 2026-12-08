"""Native omitted protobuf zero is accepted only with exact empty object proof."""
import base64,copy,hashlib,importlib.util,json,os
from pathlib import Path
from types import SimpleNamespace
import pytest
HERE=Path(__file__).parent
s=importlib.util.spec_from_file_location('zero_request_inherited_fixture',HERE/'test_stage5_dataset_publish_v3_inherited.py');T=importlib.util.module_from_spec(s);s.loader.exec_module(T)
H=T.H
EMPTY_SHA=hashlib.sha256(b'').hexdigest();EMPTY_MD5=base64.b64encode(hashlib.md5(b'').digest()).decode()
def zero():
 return {'type':'DATASET','name':'__init__.py'}, {'path':'__init__.py','size_bytes':0,'sha256':EMPTY_SHA}, {'expected_content_length':0,'local_sha256':EMPTY_SHA,'local_md5_base64':EMPTY_MD5,'server_size_metadata_verified':True,'server_reported_size_bytes':0,'server_md5_verified':True}, EMPTY_MD5

def test_native_omitted_zero_with_exact_SHA_MD5_and_GCS_proof():
 r,a,b,m=zero();before=copy.deepcopy(r)
 assert H.original_request_content_length(r,a,b,m)==0 and r==before

@pytest.mark.parametrize('field',['contentLength','content_length'])
@pytest.mark.parametrize('value',[None,False,-1,0.0,'', 'false'])
def test_explicit_invalid_values_are_not_native_omission(field,value):
 r,a,b,m=zero();r[field]=value
 with pytest.raises(ValueError):H.original_request_content_length(r,a,b,m)

@pytest.mark.parametrize('mutate',[
 lambda a,b:(a.update(size_bytes=1)),lambda a,b:a.update(size_bytes=False),
 lambda a,b:a.update(sha256='a'*64),lambda a,b:b.update(local_sha256='a'*64),
 lambda a,b:b.update(local_md5_base64='wrong'),lambda a,b:b.update(expected_content_length=None),
 lambda a,b:b.update(expected_content_length=False),lambda a,b:b.update(server_size_metadata_verified=False),
 lambda a,b:b.update(server_reported_size_bytes=1),lambda a,b:b.update(server_reported_size_bytes=False),
 lambda a,b:b.update(server_md5_verified=False)])
def test_unproven_omission_rejected(mutate):
 r,a,b,m=zero();mutate(a,b)
 with pytest.raises(ValueError):H.original_request_content_length(r,a,b,m)

@pytest.mark.parametrize('size',[0,19])
@pytest.mark.parametrize('field',['contentLength','content_length'])
@pytest.mark.parametrize('as_string',[False,True])
def test_normal_explicit_size_still_supported(size,field,as_string):
 r,a,b,m=zero();r[field]=str(size) if as_string else size
 assert H.original_request_content_length(r,a,b,m)==size


def test_real_two_zero_byte_native_records_without_tokens_or_urls_output():
 p=HERE/'stage5_dataset2_zero_byte_native_request_actual_safe.json'
 if not p.exists():pytest.skip('Private real request projection is not distributed')
 # Parent safe projection schema is deliberately not assumed here; actual full
 # journal is kept private and is never returned/printed by the test.
 j=HERE/'r8_opaque_context_old_upload_refs_actual_return_r1/stage5/runtime/stage5-dataset-publish-r1/publisher/publisher.json'
 raw=json.loads(j.read_bytes());count=0
 for name,e in raw['assets'].items():
  b=e['blob'];r=b['request']
  if b['expected_content_length']!=0:continue
  assert name.endswith('/__init__.py') and H.original_request_content_length(r,{'path':name,'size_bytes':0,'sha256':e['local_sha256']},b,e['md5_base64'])==0
  count+=1
 assert count==2


def test_import_empty_proto_omission_retains_original_record_and_fresh_probe(tmp_path):
 oldbundle=tmp_path/'oldbundle';oldbundle.mkdir()
 (oldbundle/'__init__.py').write_bytes(b'');(oldbundle/'keep.npy').write_bytes(b'fixed numeric')
 oldmanifest=T.formal(oldbundle,['__init__.py','keep.npy']);oldwork=tmp_path/'stage5-native-old'
 opts=dict(publisher_source=T.PUBLISHER,policy_source=T.POLICY,release_validator=lambda *a:{'validated':True})
 T.OLD.prepare_inputs(bundle_root=oldbundle,bundle_manifest_sha256=H.sha(oldmanifest),work=oldwork,**opts)
 P,inv,_=T.OLD.load_prepared(oldwork,T.PUBLISHER,T.POLICY,expected_inventory_sha256=H.sha(oldwork/'inventory.json'))
 class Proto(T.Fake):
  def upload_leaf(self,path,a,*,resume,pending,on_started,on_confirmed):
   def omitted(callback):
    def call(value):
     if a['size_bytes']==0:
      value=copy.deepcopy(value);value['request'].pop('contentLength',None);value['request'].pop('content_length',None)
     return callback(value)
    return call
   return super().upload_leaf(path,a,resume=resume,pending=pending,on_started=omitted(on_started),on_confirmed=omitted(on_confirmed))
 fake=Proto(P);pub=P.Publisher(oldwork/'publisher',inv,backend=T.OLD.StrictCompletionBackend(P,fake,H.DEFAULT_REF),reserve_bytes=0)
 while not pub.status().get('ready_to_publish'):pub.upload_next(T.OLD.remote_source_copy(P,oldbundle))
 with pub._lock():
  state=pub._load();state['publication']={'status':'PUBLICATION_AMBIGUOUS','mode':'create','expected_version':1,'delete_old_versions':False};pub._save(state)
 oldbytes=pub.journal.read_bytes()
 bundle=tmp_path/'bundle';bundle.mkdir()
 for name in ('__init__.py','keep.npy'):os.link(oldbundle/name,bundle/name)
 manifest=T.formal(bundle,['__init__.py','keep.npy']);doc=H.read(manifest);doc['catalogue_description']='changed test layout';T.dump(manifest,doc)
 work=tmp_path/'stage5-native-new'
 H.prepare_inputs(bundle_root=bundle,bundle_manifest_sha256=H.sha(manifest),work=work,old_work=oldwork,
  old_inventory_sha256=H.sha(oldwork/'inventory.json'),old_journal_sha256=H.sha(pub.journal),old_prepared_sha256=H.sha(oldwork/'prepared_inputs_private.json'),**opts)
 P,inv,_=H.load_prepared(work,T.PUBLISHER,T.POLICY,expected_inventory_sha256=H.sha(work/'inventory.json'))
 back=T.Fake(P,{'ref':H.DEFAULT_REF,'version':1,'is_private':True,'status':'READY','files':[{'name':a['path'],'bytes':a['size_bytes']} for a in pub.manifest['assets']]})
 wrap=H.StrictCompletionBackend(P,back,H.DEFAULT_REF);new=P.Publisher(work/'publisher',inv,backend=wrap,reserve_bytes=0);wrap.publisher_instance=new
 H.observe_base1_mismatch(new,prepared_work=work);proof=H.import_uploaded_references(new,prepared_work=work)
 assert proof['imported_original_blob_reference_assets']==2 and back.probes==2 and back.uploads==[]
 e=new._load()['assets']['__init__.py'];assert 'contentLength' not in e['blob']['request'] and 'content_length' not in e['blob']['request']
 assert e['fresh_original_blob_size_MD5_probe']['server_reported_size_bytes']==0 and pub.journal.read_bytes()==oldbytes
