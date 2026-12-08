#!/usr/bin/env python3
"""Close current public-source/package descriptors using actual cached receipts.

No network, model load, raw query/GT parsing, or formal release approval. Public
CID IDs are compared only to verify the actual saved primary query/list bytes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def require(ok,message):
    if not ok:raise ValueError(message)


def artifact(path):
    p=Path(path);require(p.is_file() and not p.is_symlink(),'Actual evidence file is missing')
    return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}


def write(path,value):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(),0o600);json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def close(args):
    p=Path(args.operator).resolve();audit=p.parent/'stage5-source-primary-audit';out=Path(args.output).resolve()
    source=read(args.science_fragment);out.mkdir(parents=True,exist_ok=False)
    source['source_registry']=dict(source['source_registry']);source['packages']=list(source['packages'])
    source['inventories']=list(source['inventories']);source['producers']=list(source['producers'])
    observations={}
    host=artifact(p.parent/'stage5-forward-research/topic-748882.json')
    google=artifact(audit/'pubchem_google_source.bin');pmid_readme=artifact(audit/'pubchem_pmid_readme.bin')
    metadata_receipt=out/'current_cached_source_observations.json'
    selection_receipt=artifact(audit/'pubchem-google-literature-selection-receipt.json')
    external=p/'actual_scientific_json_return_r2/stage5/external/integration-r2/input_binding.json'
    external_art=artifact(external);external_doc=read(external)
    progress=p/'actual_scientific_json_return_r8/stage5/external/pubchem-properties/properties_progress.json'
    progress_art=artifact(progress);progress_doc=read(progress)
    require(progress_art['sha256']==external_doc['properties_progress']['sha256']
        and progress_doc['status']=='complete' and progress_doc['acquired_cids']==progress_doc['expected_cids']==94921,
        'Actual acquired qualified PubChem batch manifest differs')
    for label,path,url,family in [('google_description',google['path'],'https://ftp.ncbi.nlm.nih.gov/pubchem/Other/GooglePatents/description.txt','pubchem_google_patents'),
        ('pubchem_counts_readme',pmid_readme['path'],'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/README-Extras','pubchem_pmid_counts')]:
        item=artifact(path);observations[label]={'sha256':item['sha256'],'primary_url':url,
            'scope':'current cached primary-document bytes verified; no new download claimed'}
        source['source_registry'][label]={'family':family,'primary_url':url,'sha256':item['sha256'],
            'receipt':{'path':str(metadata_receipt),'sha256':'PENDING_CURRENT_OBSERVATION_FILE'},
            'receipt_payload_sha_pointer':'/'+label+'/sha256','permission_basis':'permissive_source_license',
            'license_evidence':[google,host]}
    selected=read(selection_receipt['path'])
    source['source_registry']['qualified_pubchem_selection_response']={'family':'pubchem_google_patents',
        'primary_url':'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi','sha256':selected['selection_json_sha256'],
        'receipt':selection_receipt,'receipt_payload_sha_pointer':'/selection_json_sha256',
        'permission_basis':'permissive_source_license','license_evidence':[google,host],
        'exact_qualified_query':selected['query']}
    for index,batch in enumerate(progress_doc['batches']):
        source['source_registry'][f'qualified_pubchem_primary_batch_{index:03d}']={
            'family':'pubchem_google_patents','primary_url':batch['source_url'],'sha256':batch['sha256'],
            'receipt':progress_art,'receipt_payload_sha_pointer':f'/batches/{index}/sha256',
            'permission_basis':'permissive_source_license','license_evidence':[google,host,selection_receipt],
            'payload_size_bytes_recorded':batch['bytes'],'qualified_cid_list_sha256':selected['cid_list_sha256'],
            'payloads_were_full_sha_checked_by_original_integration_preflight':True,
            'raw_provider_batch_bytes_rehashed_by_this_helper':False}
    # The manifest is our acquisition bookkeeping, not a provider HTTP body.
    source['producers'].append({'kind':'producer_metadata','receipt':progress_art,'output_is_receipt_bytes':True,
        'inputs':[{'sha_pattern':'/batches/*/sha256','category':'data'},
            {'sha_pattern':'/source_files/src~1retrieval~1stage5_external_data.py','category':'code',
             'input_receipt_sha256':external_art['sha256']}],
        'receipt_links':[{'artifact':external_art,'direction':'secondary_binds_primary',
            'link_pointer':'/properties_progress/sha256','digest_kind':'raw_sha256'}],
        'source_evidence_scope':'own acquisition manifest of exact qualified primary API batches; original integration verified every cached batch; not a provider response body or a new download'})
    # Reproduce the tiny deterministic public ID projection in memory. This is
    # an actual current byte-identity check, not a claim to rerun old download.
    selection_json=audit/'pubchem-google-literature-selection.json';selection=read(selection_json)
    require(sha(selection_json)==selected['selection_json_sha256'],'Actual saved primary query response differs')
    ids=sorted(set(int(x) for x in selection['esearchresult']['idlist']))
    projected=('\n'.join(map(str,ids))+'\n').encode();cid_path=audit/'pubchem-google-literature-cids.txt'
    require(projected==cid_path.read_bytes() and len(ids)==94921 and sha(cid_path)==selected['cid_list_sha256'],
        'Saved qualified public CID list is not the exact sorted primary ID projection')
    code_inventory=out/'current_source_verifier_inventory.json'
    write(code_inventory,{'status':'CURRENT_READONLY_SOURCE_IDENTITY_VERIFIER_INVENTORIED',
        'historical_execution_claimed':False,'members':[{'path':Path(__file__).name,'sha256':sha(__file__)}]})
    source['inventories'].append({'artifact':artifact(code_inventory),'author':'project_authored',
        'member_sha_pattern':'/members/*/sha256','path_field':'path'})
    cid_bridge=out/'qualified_pubchem_cid_projection_identity.json'
    write(cid_bridge,{'status':'CURRENT_QUALIFIED_PUBLIC_CID_PROJECTION_BYTES_VERIFIED',
        'source_response_sha256':selected['selection_json_sha256'],'current_verifier_sha256':sha(__file__),
        'output_sha256':sha(cid_path),'rows':len(ids),'old_download_reexecuted':False})
    source['producers'].append({'kind':'self_produced','receipt':artifact(cid_bridge),
        'output_sha_patterns':['/output_sha256'],'inputs':[{'sha_pattern':'/source_response_sha256','category':'data'},
            {'sha_pattern':'/current_verifier_sha256','category':'code'}],
        'source_evidence_scope':'current read-only byte-exact public JSON ID projection verification'})
    for name,family,permission in [('pmid','pubchem_pmid_counts','official_competition_rules'),
                                  ('massbank','massbank_filtered_records','per_record_filter_required')]:
        receipt_path=audit/'control-mirror'/('CID-PMID.gz.receipt.json' if name=='pmid' else 'MassBank-2026.11-72980b3.tar.gz.receipt.json')
        receipt=read(receipt_path);expected=external_doc['downloads'][name]['file']['sha256']
        require(receipt['status']=='DOWNLOADED_INTEGRITY_VERIFIED' and receipt['sha256']==expected,
            'Actual primary source download receipt differs from original integration input')
        entry={'family':family,'primary_url':receipt['source_url'],'sha256':expected,
            'receipt':artifact(receipt_path),'receipt_payload_sha_pointer':'/sha256','permission_basis':permission,
            'license_evidence':[host,pmid_readme] if name=='pmid' else [artifact(audit/'massbank_record_format.bin')],
            'new_provider_download_claimed':False}
        if name=='massbank':entry.update(whole_archive_permissive_license_claimed=False,
            only_recordwise_ccby_cc0_whitelist_derivatives_may_enter_runtime=True)
        source['source_registry']['actual_'+name+'_primary_snapshot']=entry
    # Both new and reused wheels now have real primary release provenance. Old
    # ten current API records are not called original download responses.
    wheelhouse=p.parent/'stage5-kaggle-wheelhouse';manifest=wheelhouse/'wheelhouse_manifest.json';wheels=read(manifest)['wheels']
    wheel_assets=read(wheelhouse/'bundle_dependencies_fragment.json')['assets']
    prior=p/'prior-wheel-primary-origin-actual-r1/prior_wheel_primary_origin_verified.json';prior_doc=read(prior)
    prior_by_name={row['filename']:(i,row) for i,row in enumerate(prior_doc['wheels'])}
    licenses=out/'wheel-license-evidence';licenses.mkdir()
    for index,row in enumerate(wheels):
        candidates=[Path(item['source']) for item in wheel_assets if item['role']=='wheel'
            and item['sha256']==row['sha256'] and Path(item['source']).name==row['filename']]
        require(len(candidates)==1,'Runtime wheel has no unique exact actual dependency-fragment source')
        actual=candidates[0];require(sha(actual)==row['sha256'] and actual.stat().st_size==row['size_bytes'],
            'Runtime wheel differs from its actual source manifest')
        evidence=[]
        with zipfile.ZipFile(actual) as archive:
            selected_files=[(member['path_in_wheel'],member['sha256']) for member in row['license_files']]
            metadata=[n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
            require(len(metadata)==1,'Runtime wheel has no unique original METADATA')
            selected_files.append((metadata[0],hashlib.sha256(archive.read(metadata[0])).hexdigest()))
            for number,(member,digest) in enumerate(selected_files):
                payload=archive.read(member);require(hashlib.sha256(payload).hexdigest()==digest,'Original wheel license/metadata bytes differ')
                target=licenses/(row['sha256']+'-'+str(number)+'.txt')
                with target.open('xb') as stream:stream.write(payload)
                evidence.append(artifact(target))
        if row['acquisition']=='explicit_no_deps_public_pypi_wheel':
            require(row['actual_bytes_match_pypi_sha256'] is True and row['pypi_sha256']==row['sha256'],'New wheel lacks actual primary SHA verification')
            package={'receipt':artifact(manifest),'output_sha_pointer':f'/wheels/{index}/sha256',
                'primary_url':row['download_url'],'license_evidence':evidence}
        else:
            prior_index,item=prior_by_name[row['filename']]
            require(item['sha256']==row['sha256'],'Old wheel current primary-source verification differs')
            package={'receipt':artifact(prior),'output_sha_pointer':f'/wheels/{prior_index}/sha256',
                'primary_url':item['source_url'],'license_evidence':evidence}
        source['packages'].append(package)
    write(metadata_receipt,observations)
    for entry in source['source_registry'].values():
        if entry['receipt']['sha256']=='PENDING_CURRENT_OBSERVATION_FILE':entry['receipt']=artifact(metadata_receipt)
    source.update(format='stage5-current-source-science-context-fragment-v1',
        status='ACTUAL_CURRENT_SOURCE_AND_PACKAGE_CONTEXT_DESCRIPTORS_CLOSED_PENDING_DEV_AND_RUN_OUTPUTS',
        meta={**source.get('meta',{}),'formal_compliance_created':False,'actual_dev_bundle_reviewed':False,
            'remote_mapping_executed':False,'qualified_primary_batches':len(progress_doc['batches']),
            'runtime_wheels_source_and_license_bytes_verified':len(wheels),'current_source_closer_sha256':sha(__file__)})
    target=out/'stage5_current_source_science_context_fragment.json';write(target,source)
    return {'status':source['status'],'fragment':artifact(target),'source_roots':len(source['source_registry']),
        'producer_descriptors':len(source['producers']),'packages':len(source['packages']),'formal_compliance_created':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--operator',type=Path,default=Path(__file__).parent)
    parser.add_argument('--science-fragment',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    try:print(json.dumps(close(a),sort_keys=True));return 0
    except (ValueError,KeyError,OSError) as exc:print(json.dumps({'status':'BLOCKED_CURRENT_SOURCE_CONTEXT','reason':str(exc),'formal_compliance_created':False}));return 78


if __name__=='__main__':raise SystemExit(main())
