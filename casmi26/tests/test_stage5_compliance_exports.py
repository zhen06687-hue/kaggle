import gzip
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import polars as pl
import pytest


def script(name):
    path=Path(__file__).parents[1]/'scripts'/name
    spec=importlib.util.spec_from_file_location(name.removesuffix('.py'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlap_fixture(tmp_path):
    module=script('audit_stage5_msg_overlap.py')
    keys=[c*14 for c in 'ABCD']
    rows=[{'query_ordinal':i,'fold':i//2,'is_natural_product':i<2,'novelty_class':[1,2,2,3][i],
        'literal_key':k,'literal_keys':[k],'raw_query_spectrum_rows':1,
        'all_raw_literal_keys_equal_actual_runner_gt':True} for i,k in enumerate(keys)]
    export=tmp_path/'literal.parquet';pl.DataFrame(rows).write_parquet(export)
    producer={'status':'QUERY_LITERAL_TRUTH_BOUNDARY_EQUIVALENT',
        'boundaries_equal_for_every_selected_raw_spectrum':True,'rdkit_version':'2026.03.3',
        'private_literal_key_export':{'sha256':digest(export),'model_feature_input':False,'raw_ids_or_smiles_exported':False},
        'counts':{'query_molecules':4,'np_molecules':2,'query_spectrum_rows':4}}
    receipt=tmp_path/'literal-receipt.json';receipt.write_text(json.dumps({'stdout':json.dumps({'event':'schema'})+'\n'+json.dumps(producer)}))
    manifest={'status':'PUBLIC_MSG_REFERENCE_MEMBERSHIP_DERIVED',
        'exact_historical_checkpoint_training_identity_manifest_available':False,
        'heldout_competition_data_read':False,'identity':{'rdkit':'2026.03.3'},'sets':{}}
    payload={}
    for name,member_keys in [('whole',[keys[0],keys[2]]),('train',[keys[0]])]:
        data=('\n'.join(member_keys)+'\n').encode();filename=name+'.ik14.txt'
        manifest['sets'][name]={'file':filename,'sha256':hashlib.sha256(data).hexdigest(),'unique_official_ik14':len(member_keys)}
        payload['pretraining-membership/'+filename]=data
    payload['pretraining-membership/public_msg_reference_membership_audit.json']=json.dumps(manifest).encode()
    archive=tmp_path/'reference.tar.gz'
    with tarfile.open(archive,'w:gz') as out:
        for name,data in payload.items():
            member=tarfile.TarInfo(name);member.size=len(data);out.addfile(member,BytesIO(data))
    args=SimpleNamespace(literal_export=export,literal_receipt=receipt,reference_archive=archive,
        reference_archive_sha256=digest(archive),output=tmp_path/'overlap.json',expected_queries=4,expected_np=2,expected_folds=2)
    return module,args,keys,producer


def test_overlap_counts_actual_literal_export_without_identity_output(tmp_path):
    module,args,keys,_=overlap_fixture(tmp_path)
    result=module.run_audit(args)
    assert result['cohorts']['whole']['overall']['reference_overlap_queries']==2
    assert result['cohorts']['whole']['natural_product_examples']['reference_overlap_queries']==1
    assert result['cohorts']['whole']['by_fold']['1']['reference_overlap_queries']==1
    assert result['cohorts']['whole']['by_original_novelty_class']['2']['reference_overlap_queries']==1
    assert result['cohorts']['train']['overall']['reference_overlap_queries']==1
    assert not result['exact_historical_checkpoint_training_overlap_claim']
    assert not result['for_ranking_or_training']
    assert all(key not in Path(args.output).read_text() for key in keys)


def test_overlap_rejects_changed_export_or_unresolved_literal_boundary(tmp_path):
    module,args,_,producer=overlap_fixture(tmp_path)
    data=pl.read_parquet(args.literal_export).to_dicts();data[0]['literal_key']=None
    pl.DataFrame(data).write_parquet(args.literal_export)
    with pytest.raises(ValueError,match='export SHA'):
        module.run_audit(args)
    producer['private_literal_key_export']['sha256']=digest(args.literal_export)
    Path(args.literal_receipt).write_text(json.dumps(producer))
    with pytest.raises(ValueError,match='unresolved'):
        module.run_audit(args)


def test_overlap_rejects_unbound_reference_archive(tmp_path):
    module,args,_,_=overlap_fixture(tmp_path)
    args.reference_archive_sha256='0'*64
    with pytest.raises(ValueError,match='archive SHA'):
        module.run_audit(args)


def attribution_fixture(tmp_path):
    module=script('export_stage5_massbank_attribution.py')
    rows=[]
    for i,license_ in enumerate(['CC BY 4.0','CC0 1.0']):
        rows.append({'source_member':f'MassBank-MassBank-data-deadbee/Provider/MB{i:04}.txt',
            'record':{'ACCESSION':[f'MB{i:04}'],'AUTHORS':['Example Author'], 'LICENSE':[license_],
                'CH$SMILES':['SECRET_CHEMISTRY_DO_NOT_EXPORT'],'peaks':[[100.,12345.678]]}})
    accepted=tmp_path/'accepted.jsonl';accepted.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    receipt=tmp_path/'filter.json';receipt.write_text(json.dumps({'status':'complete','release':'2026.11',
        'source_archive_sha256':'1'*64,'accepted_records_sha256':digest(accepted),
        'counts':{'ccby_cc0_primary_massbank_experimental_record':2}}))
    args=SimpleNamespace(accepted=accepted,filter_receipt=receipt,filter_receipt_sha256=digest(receipt),
        release='2026.11',source_ref='2026.11',member_prefix=None,output=tmp_path/'credits')
    return module,args


def test_attribution_preserves_recordwise_credits_without_chemistry_and_is_deterministic(tmp_path):
    module,args=attribution_fixture(tmp_path)
    report=module.export(args)
    ledger=Path(args.output)/report['ledger']['file'];raw=gzip.decompress(ledger.read_bytes()).decode()
    rows=[json.loads(line) for line in raw.splitlines()]
    assert report['counts']['accepted_pool_credits']==2
    assert report['count_scope']=='accepted_pool_credits_superset_not_all_usable_indexed_rows'
    assert not report['indexed_rows_claimed']
    assert all(row['authors']==['Example Author'] and row['record_may_not_be_indexed'] for row in rows)
    assert rows[0]['source_url']=='https://github.com/MassBank/MassBank-data/blob/2026.11/Provider/MB0000.txt'
    assert all(x not in raw for x in ['CH$SMILES','SECRET_CHEMISTRY','"peaks":','12345.678'])
    args.output=tmp_path/'credits-second'
    second=module.export(args)
    assert second['ledger']['sha256']==report['ledger']['sha256']


def test_attribution_rejects_tampering_and_restrictive_license(tmp_path):
    module,args=attribution_fixture(tmp_path)
    rows=[json.loads(line) for line in Path(args.accepted).read_text().splitlines()]
    rows[0]['record']['LICENSE']=['CC BY-NC 4.0']
    Path(args.accepted).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError,match='eligible attribution'):
        module.export(args)
    assert not (Path(args.output)/'massbank_attribution_accepted_pool.jsonl.gz').exists()


def test_attribution_rejects_source_traversal_and_unpinned_main(tmp_path):
    module,args=attribution_fixture(tmp_path)
    with pytest.raises(ValueError,match='Unsafe'):
        module.source_url('../outside.txt','2026.11')
    args.source_ref='main'
    with pytest.raises(ValueError,match='Pin the actual release'):
        module.export(args)


def test_attribution_rejects_changed_but_eligible_accepted_bytes(tmp_path):
    module,args=attribution_fixture(tmp_path)
    Path(args.accepted).write_text(Path(args.accepted).read_text().replace('Example Author','Changed Author'))
    with pytest.raises(ValueError,match='Accepted record bytes differ'):
        module.export(args)
    assert not (Path(args.output)/'massbank_attribution_accepted_pool.jsonl.gz').exists()
