#!/usr/bin/env python3
"""Describe ten actual own NN training reports with original code bindings.

Only JSON reports and preserved Python source bytes are read. Checkpoint files,
raw training/query rows, other models and remote services are never accessed.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re

RAW_SHA='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
OLD_REPORTS=(
    'c0c832ed4511f3b458821a5dd62d20bdcf875b44d9a74fb5d049877418bd252e',
    'e366368391d3786a988e78e1a236aa3c9b6b63b837510a1ae64191d125efa187',
    'fd1d73d88cfb423e0687e2cf27c12fb7ce118caa4597665b8606b64d2f9d67fa',
    '610d0bb541d1283fedce877c412a0bfdc84431264beed0b6ceabf83a380f7b7b',
    '4cbbcdba255eaa983668bcf6b062cb756367b58048cb49d99c08e1180577e902')
NEW_REPORTS=(
    'f69652c1dd893c7b3e6797d25ef4c3b4a34451b965428a62486057d0e8a92504',
    'a241ee975d37cbfb4b8e123ab3d1d0bcbb74a56308fcd0eee808b678416b9844',
    'cc84696ef9f67aa8e85c82b23bac204b7feb3ac33e1bde1dc939d2755024852c',
    'a6272a8ab7290b9d04cd1a4aa3f525eb35bdcfaac1d919aa02cfd894473bdd1b',
    '38cf9f8b5a2505f3af605b53b73abda8726fa4f03fdb31bed279475f07c45d0a')
HISTORICAL_REVIEW_SHA='16dd3cdbf1df0da0f77dc16e8668eded2c7b6137d3d434c2e3dec8c9815ef14f'
SHA=re.compile('[a-f0-9]{64}')


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def actual(path,expected=None):
    path=Path(path)
    require(path.is_file() and not path.is_symlink(),'Actual regular NN report/source is absent')
    before=path.stat();digest=sha(path)
    require(expected is None or digest==expected,'Actual NN report/source SHA differs')
    after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'NN report/source changed during verification')
    return {'path':str(path.resolve()),'sha256':digest,'size_bytes':before.st_size}


def read(spec):return json.loads(Path(spec['path']).read_text())


def canonical_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def code_witnesses(report,source_roots):
    binding=report.get('implementation_binding')
    require(isinstance(binding,dict) and binding,'Original NN report has no code binding; do not fill it from current source')
    witnesses=[]
    for name,digest in sorted(binding.items()):
        relative=PurePosixPath(name)
        require(not relative.is_absolute() and name==relative.as_posix() and '\\' not in name
                and '..' not in relative.parts and relative.suffix=='.py' and SHA.fullmatch(digest or ''),
                'Unknown/unsafe original code binding member')
        matches=[]
        for root in source_roots:
            path=Path(root)/name
            if path.is_file() and not path.is_symlink() and sha(path)==digest:
                matches.append(actual(path,digest))
        require(matches,'Original recorded code SHA has no matching preserved source; do not invent one')
        witnesses.append({'member_path':name,'original_reported_sha256':digest,
            'matching_preserved_source':matches[0],
            'original_report_field_preexisted':True,'current_source_inserted_into_report':False})
    return witnesses


def validate_common(report,fold,stage):
    provenance=report.get('training_provenance',{})
    require(report.get('formal_training_completed') is True and provenance.get('raw_train_sha256')==RAW_SHA
            and provenance.get('excluded_training_folds')==[fold] and provenance.get('stage')==stage,
            'Actual formal NN/raw-data/excluded-fold evidence differs')
    require(SHA.fullmatch(report.get('checkpoint_sha256','')) is not None
            and type(report.get('optimizer_steps')) is int and report['optimizer_steps']>0,
            'Actual checkpoint SHA and positive optimizer steps are required')
    initialization=report.get('initialization',{})
    require(initialization.get('external_pretrained_base_used') is False
            and initialization.get('same_fold_and_data_verified') is True,
            'Unknown/external initialization or wrong fold cannot be admitted')


def validate_old(report,fold,historical):
    validate_common(report,fold,4)
    parent=historical['checkpoints'][f'fold_{fold}_retriever']
    init=report['initialization'];prov=report['training_provenance']
    require(init.get('checkpoint_sha256')==parent['checkpoint_sha256']
            and init.get('source_excluded_training_folds')==[fold]
            and init.get('source_training_provenance',{}).get('raw_train_sha256')==RAW_SHA
            and init['source_training_provenance'].get('excluded_training_folds')==[fold]
            and init['source_training_provenance'].get('training_audit_sha256')==prov.get('training_audit_sha256'),
            'Stage4 NN parent is not the exact known same-fold own Stage3 retriever')
    require(report.get('complete_molecule_epochs')=={'domain_finetune':3,'pretrain':6}
            and report['config'].get('pretrain_epochs')==6 and report['config'].get('finetune_epochs')==3,
            'Stage4 completed epoch counts differ')
    coverage=report.get('epoch_coverage',[])
    expected={('pretrain',i) for i in range(1,7)}|{('domain_finetune',i) for i in range(1,4)}
    require(len(coverage)==9 and {(row.get('phase'),row.get('epoch')) for row in coverage}==expected
            and all(row.get('all_molecules_covered') is True and row.get('all_spectra_covered') is True for row in coverage),
            'Stage4 full recorded epoch coverage is incomplete')


def validate_new(report,fold,old):
    validate_common(report,fold,5)
    init=report['initialization']
    require(init.get('parent_checkpoint_sha256')==old['checkpoint_sha256']
            and init.get('parent_optimizer_steps')==old['optimizer_steps']
            and init.get('frozen_parent_source_verified') is True and init.get('existing_stage4_files_modified') is False,
            'Stage5 NN parent does not match the actual same-fold Stage4 report')
    parent_proof=init.get('stage4_formal_evidence',{})
    require(parent_proof.get('formal_training_completed') is True
            and parent_proof.get('pretrain_epochs')==6 and parent_proof.get('domain_finetune_epochs')==3
            and parent_proof.get('epoch_coverage_sha256')==canonical_sha(old['epoch_coverage'])
            and parent_proof.get('training_implementation_binding')==old['implementation_binding'],
            'Stage5 stored parent formal/source proof differs from its actual Stage4 original report')
    coverage=report.get('epoch_coverage',[]);targets=report.get('epoch_targets',[])
    progress=report.get('training_progress',{})
    require(report['config'].get('epochs')==3 and len(coverage)==len(targets)==3
            and {row.get('epoch') for row in coverage}=={1,2,3}
            and all(row.get('all_scheduled_batches_completed') is True
                and row.get('batches_completed')==targets[i].get('batches') for i,row in enumerate(coverage))
            and progress.get('epoch_index')==3 and progress.get('next_batch')==0
            and progress.get('optimizer_steps')==report['optimizer_steps']==sum(row['batches'] for row in targets)
            and report.get('actual_cuda') is True,
            'Stage5 actual three-of-three epoch/schedule/CUDA report is incomplete')


def descriptor(artifact,stage):
    parent='/initialization/checkpoint_sha256' if stage==4 else '/initialization/parent_checkpoint_sha256'
    return {'kind':'self_produced','receipt':artifact,'output_sha_patterns':['/checkpoint_sha256'],
        'inputs':[{'sha_pattern':'/training_provenance/raw_train_sha256','category':'data'},
                  {'sha_pattern':parent,'category':'model'},
                  {'sha_pattern':'/implementation_binding/*','category':'code'}]}


def prepare(args):
    op=Path(args.operator_root)
    history=actual(op/'known-stage3-training-source-review-control-r1/known_stage3_training_source_review.json',HISTORICAL_REVIEW_SHA)
    historical=read(history)
    require(historical.get('actual_checkpoint_records')==10,'Exact original historical parent allowlist is required')
    old_reports=[];new_reports=[];inventories=[];producers=[];witnesses=[];table=[]
    for fold in range(5):
        old_artifact=actual(Path(args.stage4_root)/f'models/fold_{fold}/retriever/training_report.json',OLD_REPORTS[fold])
        new_root=op/('actual_scientific_json_return_r1' if fold<4 else 'actual_scientific_json_return_r3')/'stage5'
        new_artifact=actual(new_root/f'models/fold_{fold}/retriever/training_report.json',NEW_REPORTS[fold])
        old,new=read(old_artifact),read(new_artifact)
        validate_old(old,fold,historical);validate_new(new,fold,old)
        old_reports.append(old_artifact);new_reports.append(new_artifact)
        for stage,artifact,report in [(4,old_artifact,old),(5,new_artifact,new)]:
            witness=code_witnesses(report,args.preserved_source_root)
            inventories.append({'artifact':artifact,'author':'project_authored',
                'member_sha_pattern':'/implementation_binding/*','mapping_values_are_digests':True,'path_from_mapping_key':True})
            producers.append(descriptor(artifact,stage))
            witnesses.append({'stage':stage,'fold':fold,'original_report':artifact,'code_witnesses':witness})
            table.append({'stage':stage,'fold':fold,'checkpoint_sha256':report['checkpoint_sha256'],
                'original_report_sha256':artifact['sha256'],'parent_checkpoint_sha256':
                    report['initialization']['checkpoint_sha256' if stage==4 else 'parent_checkpoint_sha256'],
                'raw_train_sha256':RAW_SHA,'excluded_training_folds':[fold],
                'formal_training_completed':True,'actual_optimizer_steps_recorded':report['optimizer_steps'],
                'original_implementation_binding_entries':len(witness),
                'original_code_fields_preexisting_not_currently_inserted':True,
                'checkpoint_binary_rehashed_by_this_helper':False})
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    fragment={'format':'stage5-actual-nn-producer-descriptors-fragment-v1',
        'status':'ACTUAL_OLD_AND_NEW_NN_REPORT_PRODUCER_DESCRIPTORS_PREPARED',
        'inventories':inventories,'producers':producers,'actual_nn_reports':table,
        'preserved_code_byte_matches':witnesses,'known_stage3_parent_review':history,
        'meta':{'old_stage4_nn':5,'new_stage5_nn':5,'original_report_inventory_descriptors':len(inventories),
            'nn_producer_descriptors':len(producers),'original_code_binding_entries':sum(x['original_implementation_binding_entries'] for x in table),
            'original_code_fields_preexisting_not_currently_inserted':True,
            'checkpoint_binary_rehashed_by_this_helper':False,'raw_or_ground_truth_rows_parsed':False,
            'models_loaded_or_executed':False,'remote_mapping_executed':False,
            'actual_dev_bundle_considered':False,'formal_review_or_compliance_receipt_created':False,
            'created_at_utc':datetime.now(timezone.utc).isoformat(),'helper_sha256':sha(__file__)}}
    path=output/'stage5_nn_producer_descriptors.json'
    with path.open('x') as stream:
        os.fchmod(stream.fileno(),0o600);json.dump(fragment,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return {'status':fragment['status'],'fragment':actual(path),'counts':fragment['meta'],
            'formal_review_or_compliance_receipt_created':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator-root',type=Path,default=Path('/workspace/private-autodl/stage5-operator'))
    p.add_argument('--stage4-root',type=Path,default=Path('/workspace/private-autodl/returned-stage4-v10/private_copies/stage4'))
    p.add_argument('--preserved-source-root',type=Path,action='append')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.preserved_source_root is None:args.preserved_source_root=[Path('/workspace/private-autodl/frozen-stage4-source12/casmi26'),Path('/workspace/kaggle/casmi26')]
    try:result=prepare(args)
    except (ValueError,KeyError,OSError) as exc:
        print(json.dumps({'status':'BLOCKED_NN_PRODUCER_DESCRIPTORS','reason':str(exc),
                          'formal_review_or_compliance_receipt_created':False},sort_keys=True));return 78
    print(json.dumps(result,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
