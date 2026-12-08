"""Native DTO clones with a fake RPC service only; no authentication or network."""
import ast,copy,importlib.util,json,sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import pytest
O=Path(__file__).resolve().parents[1]/'scripts';P=O/'stage5_correct_dataset2_metadata_v1.py'
s=importlib.util.spec_from_file_location('metadata_only_fixture',P);h=importlib.util.module_from_spec(s);s.loader.exec_module(h)
sys.path.insert(0,'/workspace/kaggle-api-venv/lib/python3.12/site-packages')
pytest.importorskip('kagglesdk.datasets.types.dataset_api_service',reason='Optional native Kaggle DTOs required for metadata fixtures')
from kagglesdk.datasets.types.dataset_api_service import ApiDataset,ApiGetDatasetMetadataResponse,ApiUpdateDatasetMetadataResponse
from kagglesdk.datasets.types.dataset_types import DatasetInfo
T=h.sdk_types()

class Service:
 def __init__(self):
  self.basic=ApiDataset.from_dict({'ref':h.REF,'currentVersionNumber':2,'isPrivate':True})
  self.info=DatasetInfo.from_dict({'datasetId':123,'datasetSlug':h.SLUG,'ownerUser':h.OWNER,
   'title':'Preserved title','subtitle':'Preserved subtitle','description':'Existing description with trailing spaces  ',
   'isPrivate':True,'keywords':['chemistry','gpu'],'licenses':[{'name':'other'}],
   'collaborators':[{'username':'synthetic-reader','role':'READER'}],
   'data':[{'name':'synthetic.npy','description':'Preserved file metadata','totalBytes':13,
            'columns':[{'name':'feature','description':'Kept column description','type':'number'}]}],
   'expectedUpdateFrequency':'never','userSpecifiedSources':'Source-specific terms remain in force.',
   'totalViews':44,'totalDownloads':55})
  self.calls=[];self.updates=0;self.lost=False;self.reject=False;self.after_mutate=None;self.read_error=False
 def get_dataset(self,request):
  assert (request.owner_slug,request.dataset_slug)==(h.OWNER,h.SLUG);self.calls.append('GetDataset');return self.basic
 def get_dataset_metadata(self,request):
  assert (request.owner_slug,request.dataset_slug)==(h.OWNER,h.SLUG);self.calls.append('GetDatasetMetadata')
  if self.read_error:raise RuntimeError('synthetic read-only HTTP429')
  response=ApiGetDatasetMetadataResponse();response.info=self.info;return response
 def update_dataset_metadata(self,request):
  self.calls.append('UpdateDatasetMetadata');self.updates+=1
  assert (request.owner_slug,request.dataset_slug)==(h.OWNER,h.SLUG) and request.settings.is_private is True
  response=ApiUpdateDatasetMetadataResponse()
  if self.reject:response.errors=['synthetic explicit rejection'];return response
  original=self.info.to_dict(ignore_defaults=False);new=request.settings.to_dict(ignore_defaults=False)
  assert h.without_description(T[3].from_dict(original).to_dict(ignore_defaults=False))==h.without_description(new)
  assert 'image' not in request.settings.to_dict(), 'Optional None image must not be submitted'
  original.update(new);original['totalViews']+=1;self.info=DatasetInfo.from_dict(original)
  if self.after_mutate:self.after_mutate(self)
  if self.lost:raise RuntimeError('synthetic accepted response lost')
  return response

class API:
 def __init__(self):self.service=Service()
 @contextmanager
 def build_kaggle_client(self):yield SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=self.service))

@pytest.fixture
def fixture(tmp_path):
 work=tmp_path/'work';work.mkdir(mode=0o700)
 return API(),work

def test_full_native_settings_clone_only_appends_description_and_one_write(fixture):
 api,work=fixture;old=h.settings(api,T).to_dict(ignore_defaults=False);api.service.calls=[]
 result=h.run_with_api(api,work,T)
 assert result['status']=='DATASET2_METADATA_DESCRIPTION_CORRECTION_VERIFIED' and api.service.updates==1
 assert api.service.calls==['GetDataset','GetDatasetMetadata','UpdateDatasetMetadata','GetDataset','GetDatasetMetadata']
 new=h.settings(api,T).to_dict(ignore_defaults=False)
 assert new['description'].startswith(old['description']+'\n\n') and new['description'].count(h.MARKER)==1
 assert h.without_description(old)==h.without_description(new)
 assert new['isPrivate'] is True and new['data']==old['data'] and new['collaborators']==old['collaborators']
 assert h.read(work/'intent.json')['requested_settings']==new
 assert (work/'write_started.json').exists() and (work/'actual_update_response_private.json').exists()
 assert result['version_notes_text_itself_modified'] is False and result['full390_inventory_verified_by_this_metadata_helper'] is False
 for p in work.iterdir():assert p.stat().st_mode&0o777==0o600


def test_successful_repeat_is_readonly_and_never_second_update(fixture):
 api,work=fixture;h.run_with_api(api,work,T);before=(work/'intent.json').read_bytes();api.service.calls=[]
 result=h.run_with_api(api,work,T)
 assert result['this_run_reconciled_existing_intent_readonly'] is True and result['write_invocations_this_run']==0
 assert api.service.calls==['GetDataset','GetDatasetMetadata'] and api.service.updates==1 and (work/'intent.json').read_bytes()==before


def test_lost_write_response_preserved_and_next_run_only_reconciles(fixture):
 api,work=fixture;api.service.lost=True
 with pytest.raises(RuntimeError,match='response lost'):h.run_with_api(api,work,T)
 assert api.service.updates==1 and (work/'intent.json').exists() and (work/'write_exception_private.json').exists()
 assert not (work/'actual_update_response_private.json').exists()
 api.service.calls=[];result=h.run_with_api(api,work,T)
 assert result['status']=='DATASET2_METADATA_DESCRIPTION_CORRECTION_VERIFIED' and result['write_invocations_this_run']==0
 assert api.service.updates==1 and api.service.calls==['GetDataset','GetDatasetMetadata']


def test_explicit_rejection_is_not_retried_even_on_next_run(fixture):
 api,work=fixture;api.service.reject=True
 with pytest.raises(h.CorrectionBlocked,match='explicit_rejection'):h.run_with_api(api,work,T)
 assert api.service.updates==1 and h.read(work/'actual_update_response_private.json')['errors']
 api.service.reject=False;api.service.calls=[]
 with pytest.raises(h.CorrectionBlocked,match='not_observed'):h.run_with_api(api,work,T)
 assert api.service.updates==1 and api.service.calls==['GetDataset','GetDatasetMetadata']

@pytest.mark.parametrize('case',['wrong_ref','wrong_version','public_basic','public_metadata','marker_conflict'])
def test_bad_identity_or_privacy_cannot_make_any_update_or_intent(fixture,case):
 api,work=fixture
 if case=='wrong_ref':api.service.basic.ref='someone/else'
 elif case=='wrong_version':api.service.basic.current_version_number=3
 elif case=='public_basic':api.service.basic.is_private=False
 elif case=='public_metadata':api.service.info.is_private=False
 else:api.service.info.description='wrong '+h.MARKER
 with pytest.raises(h.CorrectionBlocked):h.run_with_api(api,work,T)
 assert api.service.updates==0 and not (work/'intent.json').exists()

@pytest.mark.parametrize('case',['title','subtitle','private','keywords','licenses','data','sources','version'])
def test_readback_mutations_are_not_accepted_or_fixed_by_another_write(fixture,case):
 api,work=fixture
 def mutate(s):
  if case=='title':s.info.title='changed'
  elif case=='subtitle':s.info.subtitle='changed'
  elif case=='private':s.basic.is_private=False
  elif case=='keywords':s.info.keywords=[]
  elif case=='licenses':s.info.licenses=[]
  elif case=='data':s.info.data=[]
  elif case=='sources':s.info.user_specified_sources='changed'
  else:s.basic.current_version_number=3
 api.service.after_mutate=mutate
 with pytest.raises(h.CorrectionBlocked):h.run_with_api(api,work,T)
 assert api.service.updates==1 and (work/'intent.json').exists()
 with pytest.raises(h.CorrectionBlocked):h.run_with_api(api,work,T)
 assert api.service.updates==1


def test_prewrite_read_error_has_no_intent_or_update(fixture):
 api,work=fixture;api.service.read_error=True
 with pytest.raises(RuntimeError,match='read-only HTTP429'):h.run_with_api(api,work,T)
 assert api.service.updates==0 and not (work/'intent.json').exists()
 api.service.read_error=False;h.run_with_api(api,work,T);assert api.service.updates==1


def test_already_present_exact_marker_never_writes(fixture):
 api,work=fixture;api.service.info.description+='\n\n'+h.CORRECTION
 result=h.run_with_api(api,work,T)
 assert result['write_invocations_this_run']==0 and api.service.updates==0 and (work/'no_write_existing_marker.json').exists()


def test_corrupted_existing_intent_cannot_fake_description_scope(fixture):
 api,work=fixture;h.run_with_api(api,work,T);p=work/'intent.json';d=h.read(p);d['requested_settings']['licenses']=[];p.write_text(json.dumps(d))
 with pytest.raises(h.CorrectionBlocked,match='stored_intent'):h.run_with_api(api,work,T)
 assert api.service.updates==1


def test_import_does_not_authenticate_and_only_allowed_metadata_RPC_methods_exist():
 tree=ast.parse(P.read_text());methods={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
 assert {'get_dataset','get_dataset_metadata','update_dataset_metadata'}<=methods
 assert not {'create_dataset_version','create_dataset_version_by_id','list_tree_dataset_files','upload_leaf','save_kernel','competition_submit_code'}&methods
 assert h.MARKER.count('CASMI26_STAGE5_V2')==1
 if h.DRIVER.exists():assert h.sha(h.DRIVER)==h.DRIVER_SHA
