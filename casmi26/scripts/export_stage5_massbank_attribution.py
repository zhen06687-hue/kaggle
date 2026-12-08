#!/usr/bin/env python3
"""Export source-record credits conservatively, without source chemistry/peaks."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote

LICENSES={
    'CC BY 4.0':('CC-BY-4.0','https://creativecommons.org/licenses/by/4.0/'),
    'CC BY 3.0':('CC-BY-3.0','https://creativecommons.org/licenses/by/3.0/'),
    'CC0':('CC0-1.0','https://creativecommons.org/publicdomain/zero/1.0/'),
    'CC0 1.0':('CC0-1.0','https://creativecommons.org/publicdomain/zero/1.0/'),
    'https://creativecommons.org/licenses/by/4.0/':('CC-BY-4.0','https://creativecommons.org/licenses/by/4.0/'),
    'http://creativecommons.org/licenses/by/4.0/':('CC-BY-4.0','https://creativecommons.org/licenses/by/4.0/'),
    'https://creativecommons.org/publicdomain/zero/1.0/':('CC0-1.0','https://creativecommons.org/publicdomain/zero/1.0/')}
MODIFICATIONS=('Conservatively credited accepted source pool. Subsequent derived chemistry/precursor/energy '
               'filtering and spectral preparation may exclude records, canonicalize structures, and clean/normalize '
               'peaks. Original author/license strings below are retained. This credit does not assert that this '
               'record was usable, indexed, or matched by any query.')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def source_url(member, ref, member_prefix=None):
    p=PurePosixPath(member)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError('Unsafe MassBank source-member path')
    prefix=member_prefix or p.parts[0]
    if (len(PurePosixPath(prefix).parts)!=1 or p.parts[0]!=prefix or len(p.parts)<2
            or (member_prefix is None and re.fullmatch(r'MassBank-MassBank-data-[a-f0-9]{7,40}',prefix) is None)):
        raise ValueError('MassBank archive prefix needs explicit verification')
    if re.fullmatch(r'[A-Za-z0-9_.-]+',ref) is None:
        raise ValueError('Unsafe source revision')
    relative='/'.join(p.parts[1:])
    return 'https://github.com/MassBank/MassBank-data/blob/'+ref+'/'+quote(relative,safe='/')


def export(args):
    if args.source_ref != args.release and re.fullmatch('[a-f0-9]{40}', args.source_ref) is None:
        raise ValueError('Pin the actual release tag or an immutable full Git commit')
    receipt_path=Path(args.filter_receipt)
    if sha(receipt_path)!=args.filter_receipt_sha256:
        raise ValueError('MassBank filter receipt SHA mismatch')
    receipt=json.loads(receipt_path.read_text())
    if (receipt.get('status')!='complete' or receipt.get('release')!=args.release
            or re.fullmatch('[a-f0-9]{64}',receipt.get('source_archive_sha256','')) is None):
        raise ValueError('MassBank producer receipt/release is incomplete')
    expected=receipt.get('counts',{}).get('ccby_cc0_primary_massbank_experimental_record')
    if type(expected) is not int or expected<1:
        raise ValueError('No positive accepted-pool count in filter receipt')
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    temporary=root/'massbank_attribution_accepted_pool.jsonl.gz.partial'
    target=root/'massbank_attribution_accepted_pool.jsonl.gz'
    accepted_hash=hashlib.sha256();jsonl_hash=hashlib.sha256()
    counts=Counter();accessions=set();members=set()
    try:
        with Path(args.accepted).open('rb') as source, temporary.open('wb') as raw:
            with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as compressed:
                for line in source:
                    accepted_hash.update(line)
                    if len(line)>64*1024*1024:raise ValueError('Oversized accepted record line')
                    item=json.loads(line);record=item['record']
                    accession=record.get('ACCESSION',[]);authors=record.get('AUTHORS',[]);license_=record.get('LICENSE',[])
                    if (len(accession)!=1 or not accession[0].strip() or not authors or any(not isinstance(a,str) or not a.strip() for a in authors)
                            or len(license_)!=1 or license_[0].strip() not in LICENSES):
                        raise ValueError('Accepted record lacks eligible attribution metadata')
                    identifier,url=LICENSES[license_[0].strip()]
                    member=item['source_member']
                    ledger={'accession':accession[0],'authors':authors,'license_original':license_[0],
                        'license_id':identifier,'license_url':url,'source_member':member,
                        'source_url':source_url(member,args.source_ref,args.member_prefix),
                        'source_ref':args.source_ref,'source_archive_sha256':receipt['source_archive_sha256'],
                        'source_record_canonical_json_sha256':hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
                        'modifications':MODIFICATIONS,'record_may_not_be_indexed':True}
                    encoded=(json.dumps(ledger,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
                    compressed.write(encoded);jsonl_hash.update(encoded)
                    counts['accepted_pool_credits']+=1;counts[identifier]+=1
                    accessions.add(accession[0]);members.add(member)
        if accepted_hash.hexdigest()!=receipt.get('accepted_records_sha256'):
            raise ValueError('Accepted record bytes differ from actual filter receipt')
        if counts['accepted_pool_credits']!=expected:
            raise ValueError('Attribution count differs from the actual accepted-pool count')
        temporary.replace(target);target.chmod(0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    notice=root/'MASSBANK_ATTRIBUTION_NOTICE.md'
    notice.write_text('# MassBank record attribution\n\n'
        f'Source: MassBank/MassBank-data release {args.release}; revision reference `{args.source_ref}`.\n\n'
        f'The accompanying gzip ledger preserves {expected:,} accepted-pool source-record credits, '
        f'covering {len(accessions):,} distinct accessions. This is a conservative attribution superset; '
        'it is not a count or claim of usable/indexed/matched spectra. Subsequent chemistry and '
        'measurement checks may exclude accepted records.\n\n'
        'See each ledger row for original authors, accession, original license, license URL, '
        'versioned GitHub source path and modification description. No source SMILES, peaks or '
        'private query information is included. Preserve this notice and the ledger with derived assets.\n\n'
        f'Source archive SHA-256: `{receipt["source_archive_sha256"]}`.\n'
        f'Filter-receipt SHA-256: `{args.filter_receipt_sha256}`.\n'
        f'Accepted-records SHA-256: `{accepted_hash.hexdigest()}`.\n'
        f'Attribution-ledger gzip SHA-256: `{sha(target)}`.\n')
    result={'status':'MASSBANK_ACCEPTED_POOL_ATTRIBUTION_EXPORTED','release':args.release,
        'count_scope':'accepted_pool_credits_superset_not_all_usable_indexed_rows',
        'role':'license_and_provenance_only_not_model_features','counts':dict(counts),
        'unique_accessions':len(accessions),'unique_source_members':len(members),
        'indexed_rows_claimed':False,'smiles_peaks_or_private_queries_exported':False,
        'source_reference_kind':'immutable_git_commit' if re.fullmatch('[a-f0-9]{40}',args.source_ref) else 'versioned_release_tag_bound_to_actual_archive_sha256',
        'source_ref':args.source_ref,'source_archive_sha256':receipt['source_archive_sha256'],
        'filter_receipt_sha256':args.filter_receipt_sha256,'accepted_records_sha256':accepted_hash.hexdigest(),
        'ledger':{'file':target.name,'bytes':target.stat().st_size,'sha256':sha(target),'uncompressed_jsonl_sha256':jsonl_hash.hexdigest()},
        'notice':{'file':notice.name,'sha256':sha(notice)},'export_script_sha256':sha(__file__)}
    (root/'massbank_attribution_receipt.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--accepted',required=True);p.add_argument('--filter-receipt',required=True)
    p.add_argument('--filter-receipt-sha256',required=True);p.add_argument('--release',required=True)
    p.add_argument('--source-ref',required=True);p.add_argument('--member-prefix');p.add_argument('--output',required=True)
    r=export(p.parse_args());print(json.dumps(r,sort_keys=True))


if __name__=='__main__':main()
