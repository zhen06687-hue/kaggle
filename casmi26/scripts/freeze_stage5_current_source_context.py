#!/usr/bin/env python3
"""Freeze current source evidence for an actual-dev completion/gate, not approval."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def artifact(p):
    p=Path(p)
    if not p.is_file() or p.is_symlink():raise ValueError('Actual cached metadata source is absent')
    return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}


def write(p,v):
    with Path(p).open('x') as f:os.fchmod(f.fileno(),0o600);json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def run(a):
    p=Path(a.operator).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    context=read(a.core)
    for extra in [p/'stage5-membership-ppm-descriptors-control-r1/stage5_membership_ppm_descriptors.json',
                  p/'official-clean-metadata-source-control-r1/official_clean_metadata_descriptors.json']:
        e=read(extra)
        for name in ['inventories','producers']:context[name].extend(e[name])
    cache=p/'actual_scientific_json_return_r10/identity_cache/manifest.json';c=read(cache)
    if sha(cache)!='27915df28469243ee80ecc71eada148d0a5eded448538ffcd13a1ae2cad19aa7' or c.get('learned_features') is not False or c.get('fold_roles_used') is not False:
        raise ValueError('Actual original mechanical identity cache manifest differs')
    inputs=[{'sha_pattern':'/metadata_sha256','category':'data'},
        {'sha_pattern':'/official_identity_source_sha256','category':'code'},
        {'sha_pattern':'/cache_implementation_sha256','category':'code'}]
    context['producers'].extend([
        {'kind':'producer_metadata','receipt':artifact(cache),'output_is_receipt_bytes':True,'priority':25,'inputs':inputs},
        {'kind':'self_produced','receipt':artifact(cache),'output_sha_patterns':['/identities_sha256'],'inputs':inputs}])
    # The completed MassBank closing receipt explicitly records this original
    # wrapper SHA. Preserve actual source bytes instead of claiming another
    # exporter wrote the wrapper's verification receipt.
    wrapper=p/'export_actual_massbank_attribution_r6.py'
    if sha(wrapper)!='e2a6b8512fe8adf4202de26b4969af879da76397d64c1aaf8f2bf68a0cc92866':
        raise ValueError('Original MassBank closing wrapper source differs')
    inv=out/'massbank_original_closing_wrapper_inventory.json'
    write(inv,{'status':'ACTUAL_ORIGINAL_MASSBANK_CLOSING_WRAPPER_SOURCE_VERIFIED',
        'members':[{'path':wrapper.name,'sha256':sha(wrapper)}]})
    context['inventories'].append({'artifact':artifact(inv),'author':'project_authored',
        'member_sha_pattern':'/members/*/sha256','path_field':'path'})
    context.update(format='stage5-actual-asset-review-context-v1',
        status='CURRENT_SOURCE_CONTEXT_READY_FOR_ACTUAL_DEV_COMPLETION_NOT_COMPLIANCE_APPROVAL',
        reviewer='Codex Stage5 recorded-source audit; not independent legal certification or user approval',
        reviewed_at_utc=datetime.now(timezone.utc).isoformat(),author_source_root='external/ms-pred',
        audit_document='provenance/COMPLIANCE_AUDIT.md',massbank={
            'ledger':'provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz',
            'notice':'provenance/massbank-attributions/MASSBANK_ATTRIBUTION_NOTICE.md',
            'receipt':'provenance/massbank-attributions/massbank_attribution_receipt.json',
            'handoff':'provenance/massbank-attributions/massbank_attribution_actual_handoff.json'},
        scientific_disclosures={'historical_ce_label_nist_influence_not_excluded':True,
            'external_forward_pretraining_cv_identity_exclusion_not_proven':True,
            'reference_membership_overlap_is_not_exact_historical_training_overlap':True},
        supplemental_assets=[],pending_actual_dev_completion=[
            'actual development spec/manifest and newly generated source/doc rows',
            'actual completed production tree execution and original score-asset bindings',
            'actual four MassBank credits and already-completed exporter source bindings',
            'the three actual native400 proof assets admitted by the formal builder'],
        actual_dev_bundle_verified=False,formal_compliance_created=False,remote_mapping_executed=False,
        freeze_helper_sha256=sha(__file__))
    target=out/'current_source_context.json';write(target,context)
    result={'status':context['status'],'context':artifact(target),'source_roots':len(context['source_registry']),
        'producer_descriptors':len(context['producers']),'wheel_packages':len(context['packages']),
        'formal_compliance_created':False,'remote_mapping_executed':False}
    write(out/'source_context_freeze_receipt.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--operator',default=str(Path(__file__).parent));p.add_argument('--core',required=True);p.add_argument('--output',required=True)
    try:print(json.dumps(run(p.parse_args()),sort_keys=True));return 0
    except (ValueError,KeyError,OSError) as e:print(json.dumps({'status':'BLOCKED_CURRENT_SOURCE_CONTEXT_FREEZE','reason':str(e),'formal_compliance_created':False}));return 78


if __name__=='__main__':raise SystemExit(main())
