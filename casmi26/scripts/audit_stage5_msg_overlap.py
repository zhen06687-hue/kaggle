#!/usr/bin/env python3
"""Local-only anonymous MSG-reference overlap audit; never a model feature writer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def literal_receipt(path):
    doc = json.loads(Path(path).read_text())
    if 'stdout' in doc:
        candidates = []
        for line in doc['stdout'].splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if value.get('status') == 'QUERY_LITERAL_TRUTH_BOUNDARY_EQUIVALENT':
                candidates.append(value)
        if len(candidates) != 1:
            raise ValueError('Literal producer result is absent or ambiguous')
        doc = candidates[0]
    if (doc.get('status') != 'QUERY_LITERAL_TRUTH_BOUNDARY_EQUIVALENT'
            or doc.get('boundaries_equal_for_every_selected_raw_spectrum') is not True
            or doc.get('rdkit_version') != '2026.03.3'):
        raise ValueError('Literal truth producer did not establish the required boundary')
    return doc


def read_reference_sets(archive, expected_sha):
    if sha(archive) != expected_sha:
        raise ValueError('MSG reference archive SHA mismatch')
    with tarfile.open(archive, 'r:gz') as handle:
        members = {m.name: m for m in handle if m.isfile()}
        name = 'pretraining-membership/public_msg_reference_membership_audit.json'
        if name not in members or members[name].size > 2 * 1024 * 1024:
            raise ValueError('Missing or oversized MSG reference audit manifest')
        data = handle.extractfile(members[name]).read()
        report = json.loads(data)
        if (report.get('status') != 'PUBLIC_MSG_REFERENCE_MEMBERSHIP_DERIVED'
                or report.get('exact_historical_checkpoint_training_identity_manifest_available') is not False
                or report.get('heldout_competition_data_read') is not False
                or report.get('identity', {}).get('rdkit') != '2026.03.3'):
            raise ValueError('MSG reference identity or scope contract differs')
        sets = {}
        for cohort, entry in report['sets'].items():
            filename = PurePosixPath(entry['file'])
            if filename.name != str(filename) or filename.suffixes != ['.ik14', '.txt']:
                raise ValueError('Unsafe MSG membership filename')
            member = members.get('pretraining-membership/' + str(filename))
            if member is None or member.size > 16 * 1024 * 1024:
                raise ValueError('Missing or oversized MSG membership set')
            raw = handle.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('MSG reference membership file SHA mismatch')
            keys = raw.decode('ascii').splitlines()
            if (keys != sorted(set(keys)) or len(keys) != entry['unique_official_ik14']
                    or any(re.fullmatch('[A-Z]{14}', key) is None for key in keys)):
                raise ValueError('MSG membership count/identity contract differs')
            sets[cohort] = set(keys)
    return report, sets, hashlib.sha256(data).hexdigest()


def aggregate(rows, reference):
    keys = [row['literal_key'] for row in rows]
    matched = [key for key in keys if key in reference]
    return {'queries': len(rows), 'unique_query_identities': len(set(keys)),
            'reference_overlap_queries': len(matched), 'reference_disjoint_queries': len(rows)-len(matched),
            'reference_overlap_unique_identities': len(set(matched)),
            'reference_overlap_fraction': len(matched)/len(rows) if rows else None}


def run_audit(args):
    import polars as pl
    producer = literal_receipt(args.literal_receipt)
    export_sha = sha(args.literal_export)
    bound = producer.get('private_literal_key_export', {})
    if (bound.get('sha256') != export_sha or bound.get('model_feature_input') is not False
            or bound.get('raw_ids_or_smiles_exported') is not False):
        raise ValueError('Literal export SHA/scope differs from its actual producer receipt')
    required = ['query_ordinal','fold','is_natural_product','novelty_class','literal_key','literal_keys',
                'raw_query_spectrum_rows','all_raw_literal_keys_equal_actual_runner_gt']
    frame = pl.read_parquet(args.literal_export, columns=required)
    rows = frame.to_dicts()
    np_rows = [r for r in rows if r['is_natural_product'] is True]
    if (len(rows) != args.expected_queries or len(np_rows) != args.expected_np
            or len({r['query_ordinal'] for r in rows}) != len(rows)
            or {r['fold'] for r in rows} != set(range(args.expected_folds))):
        raise ValueError('Literal export query/NP/fold alignment differs from the audited cohort')
    for row in rows:
        if (row['all_raw_literal_keys_equal_actual_runner_gt'] is not True
                or not isinstance(row['is_natural_product'], bool)
                or row['novelty_class'] not in (1,2,3)
                or not isinstance(row['literal_key'], str)
                or re.fullmatch('[A-Z]{14}', row['literal_key']) is None
                or row['literal_keys'] != [row['literal_key']]
                or row['raw_query_spectrum_rows'] < 1):
            raise ValueError('Literal export contains an unresolved boundary/identity row')
    counts = producer.get('counts', {})
    if (counts.get('query_molecules') != len(rows) or counts.get('np_molecules') != len(np_rows)
            or counts.get('query_spectrum_rows') != sum(r['raw_query_spectrum_rows'] for r in rows)):
        raise ValueError('Literal export aggregate counts differ from producer receipt')
    reference_report, references, manifest_sha = read_reference_sets(args.reference_archive, args.reference_archive_sha256)
    cohorts = {}
    for name, reference in references.items():
        group = {'overall':aggregate(rows,reference), 'natural_product_examples':aggregate(np_rows,reference)}
        for label, subset in (('by_fold',rows),('np_by_fold',np_rows)):
            group[label] = {str(f):aggregate([r for r in subset if r['fold']==f],reference)
                            for f in range(args.expected_folds)}
        for label, subset in (('by_original_novelty_class',rows),('np_by_original_novelty_class',np_rows)):
            group[label] = {str(c):aggregate([r for r in subset if r['novelty_class']==c],reference)
                            for c in (1,2,3)}
        cohorts[name] = group
    report = {'status':'ANONYMOUS_PUBLIC_MSG_REFERENCE_OVERLAP_AUDITED',
        'exact_historical_checkpoint_training_overlap_claim':False,
        'for_ranking_or_training':False, 'private_keys_ids_smiles_exported':False,
        'query_count':len(rows), 'np_query_count':len(np_rows),
        'raw_query_spectrum_rows':sum(r['raw_query_spectrum_rows'] for r in rows),
        'input_bindings':{'literal_export_sha256':export_sha,'literal_audit_receipt_sha256':sha(args.literal_receipt),
                         'reference_archive_sha256':args.reference_archive_sha256,
                         'reference_audit_manifest_sha256':manifest_sha,'audit_script_sha256':sha(__file__)},
        'identity':reference_report['identity'], 'cohorts':cohorts,
        'interpretation':'Public reference identity overlap only. Positive overlap does not establish exact historical gradient training or identical spectra; zero overlap does not prove absence from every historical checkpoint cohort. Host permission does not establish whole-pipeline CV identity exclusion.'}
    path = Path(args.output)
    if path.exists():
        raise FileExistsError('Choose a new immutable overlap report path')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    path.chmod(0o600)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--literal-export',required=True);p.add_argument('--literal-receipt',required=True)
    p.add_argument('--reference-archive',required=True);p.add_argument('--reference-archive-sha256',required=True)
    p.add_argument('--output',required=True);p.add_argument('--expected-queries',type=int,default=1250)
    p.add_argument('--expected-np',type=int,default=250);p.add_argument('--expected-folds',type=int,default=5)
    r=run_audit(p.parse_args())
    print(json.dumps({'status':r['status'],'queries':r['query_count'],'np':r['np_query_count'],
        'overlaps':{k:{'overall':v['overall']['reference_overlap_queries'],'np':v['natural_product_examples']['reference_overlap_queries']} for k,v in r['cohorts'].items()}}))


if __name__=='__main__': main()
