"""Current source-context boundaries only; no model/remote/CUDA/API execution."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

P=(Path(__file__).resolve().parents[1] / 'scripts' / 'complete_stage5_actual_dev_source_context.py');s=importlib.util.spec_from_file_location('stage5_dev_source_context_tests',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d));return p

def project_fixture(tmp_path):
 root=tmp_path/'compute';source=root/'stage5/source/repo-r7/casmi26';source.mkdir(parents=True)
 runtime=root/'stage5/release/runtime';runtime.mkdir(parents=True);dev=runtime/'dev-bundle';dev.mkdir()
 spec=runtime/'dev-release-spec.json';evaluation=root/'stage5/evaluation/eval/evaluation-spec.json'
 put(evaluation,{'tiered_audit':{'root':str(root)},'folds':[]})
 a=SimpleNamespace(source_project=source,dev_spec=spec,dev_bundle=dev,evaluation_spec=evaluation,cv_root=evaluation.parent/'cv')
 return a

def test_only_exact_current_project_source_is_owned_and_known_digest_wins(tmp_path):
 a=project_fixture(tmp_path);f=put(a.source_project/'src/current.py',{'arbitrary':'source fixture'});target=a.dev_bundle/'src/current.py';target.parent.mkdir(parents=True);target.write_bytes(f.read_bytes())
 row={'path':'src/current.py','role':'source','sha256':m.sha(f),'size_bytes':f.stat().st_size}
 members=m.project_inventory(a,{row['path']:row},set(),{})
 assert any(x['path']==row['path'] for x in members)
 assert not any(x['path']==row['path'] for x in m.project_inventory(a,{row['path']:row},{row['sha256']},{}))
 f.write_text('different source')
 with pytest.raises(m.Blocked,match='exact_current_project'):m.project_inventory(a,{row['path']:row},set(),{})

def test_vendor_or_unknown_data_model_json_never_becomes_owned_metadata(tmp_path):
 a=project_fixture(tmp_path);rows={}
 for name,role in [('external/ms-pred/foreign.py','source'),('mystery.npy','embedding'),('runtime_config.json','model'),('unknown.json','config')]:
  rows[name]={'path':name,'role':role,'sha256':'1'*64,'size_bytes':1}
 own=m.project_inventory(a,rows,set(),{})
 assert [x['path'] for x in own]==['private-audits/complete_stage5_actual_dev_source_context.py']

def test_typed_own_document_requires_actual_exact_spec_source_not_arbitrary_json(tmp_path):
 a=project_fixture(tmp_path);source=put(a.dev_spec.parent/(a.dev_spec.stem+'-metadata')/'feature_contract.json',{'feature':'fixture'})
 dest=a.dev_bundle/'feature_contract.json';dest.write_bytes(source.read_bytes());row={'path':'feature_contract.json','role':'config','sha256':m.sha(source),'size_bytes':source.stat().st_size}
 declared={row['path']:{**row,'source':str(source)}}
 assert any(x['path']==row['path'] for x in m.project_inventory(a,{row['path']:row},set(),declared))
 other=tmp_path/'foreign.json';other.write_bytes(source.read_bytes());declared[row['path']]['source']=str(other)
 with pytest.raises(m.Blocked,match='exact_measured_spec'):m.project_inventory(a,{row['path']:row},set(),declared)

def test_supplemental_roster_is_exact_three_proofs_and_not_extra24(tmp_path):
 a=SimpleNamespace(native400_root=tmp_path/'native',native400_proof=tmp_path/'native/native400_actual_proof.json')
 for name in ['probe_receipt.json','stage5_offline_inference_report.json','native400_actual_proof.json']:put(a.native400_root/name,{'fixture':name})
 out=tmp_path/'output';out.mkdir();context={};rows=m.supplemental(a,context,out,set())
 assert set(x['path'] for x in rows)==set(m.SUPPLEMENTAL)
 assert all(x['role']=='proof' and Path(x['source_path']).is_file() for x in rows)
 assert all('smoke24' not in x['path'] for x in rows)

def forward_fixture(tmp_path,monkeypatch):
 # This tests the historical finalizer's original source contract, not the
 # current R8 wrapper. Materialize actual pinned bytes; never bypass its guard.
 project=Path(__file__).resolve().parents[1];source=tmp_path/'historical-source-project'
 originals={'forward_sim_wrapper.py':(project/'docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py','c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'),
  'stage5_iceberg_tensor.py':(project/'src/models/stage5_iceberg_tensor.py','7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353'),
  'stage5_glacier_tensor.py':(project/'src/models/stage5_glacier_tensor.py','f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716')}
 for name,(original,expected_sha) in originals.items():
  assert m.sha(original)==expected_sha
  target=source/'src/models'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(original.read_bytes())
 a=SimpleNamespace(dev_bundle=tmp_path/'bundle',source_project=source)
 weights={'iceberg':('iceberg_msg_all',{'gen':'2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109','inten':'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b'}),
  'glacier':('glacier_msg',{'joint':'59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'})}
 config={'source_commit':'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6','source_tree_sha256':'9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7','models':{}}
 rows={}
 for channel,(release,parts) in weights.items():
  mapping={}
  for role,h in parts.items():name=channel+'/'+role+'.ckpt';mapping[role]=name;rows[name]={'role':'model','sha256':h}
  config['models'][channel]={'release':release,'implementation':'tensor','checkpoints':mapping}
 put(a.dev_bundle/'forward_config.json',config)
 expected={'iceberg':'2dfaf6dbaea129f3ff3193a2c8f2d3a7c27bb2a3eedec9ace0918ae3993b7f46','glacier':'3c8f6543bcb59fc9a2b5d979e4543b4604376199b1932791b3274facb45dc81a'}
 return a,rows,expected

def test_forward_semantic_fingerprints_recompute_to_three_real_weight_components(tmp_path,monkeypatch):
 a,rows,expected=forward_fixture(tmp_path,monkeypatch);weights,proof=m.verified_forward_components(a,rows,expected)
 assert len(weights)==3 and set(weights.values())=={x['sha256'] for x in rows.values()}
 assert not set(weights.values())&set(expected.values())
 assert all(x['fingerprint_is_checkpoint_file_sha256'] is False for x in proof.values())

@pytest.mark.parametrize('change',['fingerprint','raw_weight','role','current_wrapper'])
def test_fingerprint_or_unapproved_checkpoint_component_cannot_be_relabelled(tmp_path,monkeypatch,change):
 a,rows,expected=forward_fixture(tmp_path,monkeypatch)
 if change=='fingerprint':expected['iceberg']='1'*64
 elif change=='raw_weight':rows['iceberg/gen.ckpt']['sha256']='2'*64
 elif change=='role':rows['iceberg/gen.ckpt']['role']='config'
 else:(a.source_project/'src/models/forward_sim_wrapper.py').write_bytes((Path(__file__).resolve().parents[1]/'src/models/forward_sim_wrapper.py').read_bytes())
 with pytest.raises(m.Blocked):m.verified_forward_components(a,rows,expected)

def test_missing_actual_dev_or400_is_block78_without_success_context(tmp_path,capsys):
 flags=[]
 for key in ['source-context','dev-bundle','dev-spec','source-project','cv-root','evaluation-spec','native400-root','native400-proof','gate-script','review-builder','output']:flags+=['--'+key,str(tmp_path/key)]
 for key in ['source-context-sha256','dev-manifest-sha256','gate-script-sha256','review-builder-sha256']:flags+=['--'+key,'1'*64]
 assert m.main(flags)==78
 assert not (tmp_path/'output/actual_source_context.json').exists() and not (tmp_path/'output/completion_receipt.json').exists()
 assert 'compliance_approved": false' in capsys.readouterr().out

def test_two_tree_models_share_one_recorded_training_matrix_producer(tmp_path,monkeypatch):
 # Byte/metadata fixture only. This test does not train/approve a model.
 a,rows,forward_ids=forward_fixture(tmp_path,monkeypatch);a.cv_root=tmp_path/'cv';out=tmp_path/'out';out.mkdir()
 expected={'retriever_checkpoints_sha256':{str(f):str(f+1)*64 for f in range(5)},
  'formula_checkpoints_sha256':{str(f):str(f+1)*64 for f in range(5)},
  'embedding_manifests_sha256':{str(f):'e'*64 for f in range(5)},'forward_checkpoints_sha256':forward_ids}
 put(a.dev_bundle/'runtime_config.json',{'model_score_binding':expected})
 put(a.dev_bundle/'model_provenance.json',{'folds':[{'fold':f,
  **{kind:{'training_provenance':{'raw_train_sha256':m.RAW_TRAIN}} for kind in ('retriever','formula')}} for f in range(5)]})
 phase={'result':{'actual_production_tree_manifests':{}}}
 for kind,name in [('lgbm','model.txt'),('catboost','model.cbm')]:
  root=a.cv_root/'production_rankers'/kind;root.mkdir(parents=True);model=root/name;model.write_bytes(('test fixture '+kind).encode())
  metadata={'kind':kind,'reporting_fold':None,'evaluation_mode':'production_own_fold_oof_fit_no_validation_metric',
   'strict_nested':False,'unbiased_estimate_claimed':False,'model_sha256':m.sha(model),'expected_production_asset_sha256':expected,
   'training':{'truth_candidate_injection':False,'training_data_sha256':'d'*64}}
  meta=put(root/'metadata.json',metadata);mf=put(root/'manifest.json',{'model':name,'model_sha256':m.sha(model),'metadata_sha256':m.sha(meta)})
  phase['result']['actual_production_tree_manifests'][kind]={'sha256':m.sha(mf)}
 monkeypatch.setattr(m,'checked_eval_execution',lambda a:(phase,{'src/reranker/stage5_ranker.py':'c'*64},{'unit_metadata_fixture_not_real_execution':True}))
 context={};m.production_trees(a,context,rows,set(),out)
 data=[x for x in context['producers'] if x['output_sha_patterns']==['/training_data_sha256']]
 models=[x for x in context['producers'] if x['output_sha_patterns']==['/model_sha256']]
 assert len(data)==1 and len(models)==2
 assert all(x['source_evidence_scope'] for x in data+models)

def massbank_fixture(tmp_path,monkeypatch):
 a=SimpleNamespace(dev_bundle=tmp_path/'bundle',source_project=Path(__file__).resolve().parents[1]);folder=a.dev_bundle/'provenance/massbank-attributions';folder.mkdir(parents=True)
 ledger=folder/'massbank_attribution_accepted_pool.jsonl.gz';ledger.write_bytes(b'unit attribution fixture, not real ledger')
 notice=folder/'MASSBANK_ATTRIBUTION_NOTICE.md';notice.write_text('unit notice fixture')
 d={'status':'MASSBANK_ACCEPTED_POOL_ATTRIBUTION_EXPORTED','release':'2026.11','source_ref':m.MASSBANK_COMMIT,'counts':{'accepted_pool_credits':7013},
  'source_archive_sha256':m.MASSBANK_ARCHIVE_SHA,'accepted_records_sha256':'a'*64,'export_script_sha256':m.MASSBANK_EXPORTER_SHA,
  'ledger':{'file':ledger.name,'bytes':ledger.stat().st_size,'sha256':m.sha(ledger)},'notice':{'file':notice.name,'sha256':m.sha(notice)}}
 receipt=put(folder/'massbank_attribution_receipt.json',d)
 h={'status':'ACTUAL_MASSBANK_ACCEPTED_POOL_ATTRIBUTION_COMPLETE','actual_exporter_exit_code':0,'recordwise_actual_authors_licenses_rechecked':True,
  'indexed_spectra_separate_count':6706,'smiles_peaks_or_private_queries_exported':False,'wrapper_sha256':m.MASSBANK_WRAPPER_SHA,
  'input_binding':{'source_archive_sha256':m.MASSBANK_ARCHIVE_SHA,'accepted_records_sha256':'a'*64,'accepted_pool_count':7013,
   'indexed_spectra_separate_count':6706,'exporter_sha256':m.MASSBANK_EXPORTER_SHA},
  'verified_artifacts':{'attribution_receipt_sha256':m.sha(receipt),'ledger':d['ledger'],'notice':d['notice']}}
 handoff=put(folder/'massbank_attribution_actual_handoff.json',h);monkeypatch.setattr(m,'MASSBANK_HANDOFF_SHA',m.sha(handoff))
 rows={}
 for file in (ledger,notice,receipt,handoff):
  path='provenance/massbank-attributions/'+file.name;rows[path]={'path':path,'role':'proof' if file==handoff else 'license','sha256':m.sha(file),'size_bytes':file.stat().st_size}
 return a,rows

def test_massbank_actual_receipt_fields_produce_only_four_typed_license_artifacts(tmp_path,monkeypatch):
 a,rows=massbank_fixture(tmp_path,monkeypatch);context={};m.massbank_credit_descriptors(a,context,rows,set())
 assert len(context['producers'])==3
 assert context['producers'][0]['output_sha_patterns']==['/ledger/sha256','/notice/sha256']
 assert context['producers'][1]['output_is_receipt_bytes'] is True and context['producers'][2]['output_is_receipt_bytes'] is True
 assert context['producers'][2]['inputs'][-1]=={'sha_pattern':'/wrapper_sha256','category':'code'}

@pytest.mark.parametrize('change',['wrong_closing_sha','numeric_role','changed_receipt'])
def test_massbank_credit_metadata_cannot_launder_unverified_or_numeric_assets(tmp_path,monkeypatch,change):
 a,rows=massbank_fixture(tmp_path,monkeypatch)
 if change=='wrong_closing_sha':monkeypatch.setattr(m,'MASSBANK_HANDOFF_SHA','1'*64)
 elif change=='numeric_role':rows['provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz']['role']='model'
 else:
  p=a.dev_bundle/'provenance/massbank-attributions/massbank_attribution_receipt.json';d=json.loads(p.read_text());d['counts']['accepted_pool_credits']=6706;p.write_text(json.dumps(d))
 with pytest.raises(m.Blocked):m.massbank_credit_descriptors(a,{},rows,set())
