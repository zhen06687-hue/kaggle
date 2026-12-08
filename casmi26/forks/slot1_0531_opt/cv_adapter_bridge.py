"""Score cached validation candidates with exactly their matching held-out pair.

The caller injects Stage5TopKAdapter and observed-only request rows. No reference
index, validation truth, or external service is read by this bridge.
"""
from __future__ import annotations

import gc
import math
import time

OBSERVED_COLUMNS = frozenset(('molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities',
    'base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz',
    'collision_energy_ev','collision_energy_orig','collision_energy_orig_units'))


def score_cache_by_heldout_fold(cache, observed_requests, *, adapter_class,
        bundle_root, expected_manifest_sha256, device='cuda:1',
        expected_query_count=250, spec_weight=.5, formula_weight=.5, formula_fn=None):
    if not all(math.isfinite(float(weight)) and weight >= 0 for weight in (spec_weight, formula_weight)):
        raise ValueError('Finite nonnegative combination weights are required')
    if spec_weight+formula_weight <= 0:
        raise ValueError('At least one orthogonal channel must have a positive weight')
    query_order = cache['query_order']
    if len(query_order) != expected_query_count or len(set(query_order)) != len(query_order):
        raise ValueError('The actual validation query set differs from its measured cohort')
    observed_requests = list(observed_requests)
    requests_by_id = {}
    for row in observed_requests:
        if not isinstance(row, dict) or set(row) != {'molecule_id','fold','spectra'}:
            raise ValueError('Only molecule ID, held-out fold, and observed spectra may enter the scorer')
        if row['molecule_id'] in requests_by_id:
            raise ValueError('Repeated observed query request')
        if type(row['fold']) is not int or row['fold'] not in range(5):
            raise ValueError('A real matching held-out fold is required')
        for spectrum in row['spectra']:
            if not isinstance(spectrum, dict) or not set(spectrum) <= OBSERVED_COLUMNS:
                raise ValueError('Truth or candidate labels appeared in observed query input')
        requests_by_id[row['molecule_id']] = row
    if set(requests_by_id) != set(query_order):
        raise ValueError('Observed requests do not cover exactly the cached queries')
    pools = {}
    for mid in query_order:
        union = []
        for field in ('scored_candidates','fc_candidates','pre_e160_lists'):
            pool = cache[field].get(mid, [])
            if len(pool) > 40:
                raise ValueError('Actual candidate pool exceeds the reviewed Top-40 budget')
            for smiles in pool:
                if not isinstance(smiles, str) or not smiles:
                    raise ValueError('A cached candidate has no serialized SMILES')
                if smiles not in union:
                    union.append(smiles)
        if len(union) > 40:
            raise ValueError('Actual candidate union exceeds the reviewed Top-40 budget; do not silently truncate')
        pools[mid] = union
    output, reports, fold_counts = {}, [], {}
    started = time.monotonic()
    for fold in range(5):
        requests = []
        for mid in query_order:
            row = requests_by_id[mid]
            if row['fold'] != fold or not pools[mid]:
                continue
            requests.append({'molecule_id':mid, 'spectra':row['spectra'],
                'candidates':[{'candidate_id':str(i),'smiles':smiles} for i,smiles in enumerate(pools[mid])]})
        fold_counts[str(fold)] = len(requests)
        if not requests:
            continue
        adapter = adapter_class.from_bundle(bundle_root, expected_manifest_sha256=expected_manifest_sha256,
            reporting_fold=fold, device=device, query_batch_size=4)
        try:
            scored = adapter.score_requests(requests)
            if adapter.last_report.get('folds') != [fold]:
                raise ValueError('The actual adapter report does not verify its matching held-out pair')
            if {row['molecule_id'] for row in scored} != {row['molecule_id'] for row in requests}:
                raise ValueError('A held-out model did not return exactly its requested query set')
            for row in scored:
                mid = row['molecule_id']
                if mid in output or row['smiles'] != pools[mid]:
                    raise ValueError('Scorer changed the original candidate identity/order')
                if row['candidate_ids'] != [str(i) for i in range(len(pools[mid]))]:
                    raise ValueError('Scorer changed candidate row bindings')
                output[mid] = row
            reports.append({'reporting_fold':fold, 'molecules':len(requests), 'actual_adapter_report':adapter.last_report})
        finally:
            del adapter
            gc.collect()
    lookup, formula_constant_queries, informative_queries = {}, 0, 0
    within_formula_groups, informative_formula_groups = 0, 0
    for mid in query_order:
        row = output.get(mid)
        values, formula_values = {}, []
        if row is not None:
            size = len(pools[mid])
            if any(len(row[name]) != size for name in ('spec_available','formula_available',
                    'z_ours_spec','z_ours_formula','formula_logit_mean')):
                raise ValueError('Returned score arrays lost candidate row alignment')
            by_formula = {}
            for i,smiles in enumerate(pools[mid]):
                weighted, denominator = 0., 0.
                for weight, field, available in ((spec_weight,'z_ours_spec','spec_available'),
                                                 (formula_weight,'z_ours_formula','formula_available')):
                    if weight and row[available][i]:
                        score = float(row[field][i])
                        if not math.isfinite(score):
                            raise ValueError('An available orthogonal score is nonfinite')
                        weighted += weight*score
                        denominator += weight
                if denominator:
                    values[smiles] = weighted/denominator
                if row['formula_available'][i]:
                    value = float(row['z_ours_formula'][i])
                    formula_values.append(value)
                    if formula_fn is not None:
                        formula = formula_fn(smiles)
                        if formula:
                            by_formula.setdefault(formula, []).append(float(row['formula_logit_mean'][i]))
            if formula_values and max(formula_values)-min(formula_values) <= 1e-9:
                formula_constant_queries += 1
            for group in by_formula.values():
                if len(group) >= 2:
                    within_formula_groups += 1
                    informative_formula_groups += int(max(group)-min(group) > 1e-7)
        if values and max(values.values())-min(values.values()) > 1e-9:
            informative_queries += 1
        lookup[mid] = values
    return {'ours_scores':lookup, 'raw_outputs':output, 'audit':{
        'format':'casmi26-stage6b-heldout-adapter-bridge-v1',
        'queries':len(query_order), 'fold_query_counts':fold_counts,
        'scored_queries':len(output), 'candidate_union_limit':40,
        'candidate_union_total':sum(map(len,pools.values())),
        'matching_heldout_pairs_only':True, 'five_fold_ensemble_on_validation':False,
        'query_truth_passed_to_model':False, 'combination':'availability-normalized scalar within-query z scores',
        'spec_weight':spec_weight,'formula_weight':formula_weight,
        'querywise_informative_combo_queries':informative_queries,
        'formula_querywise_constant_queries':formula_constant_queries,
        'formula_within_formula_audit_performed':formula_fn is not None,
        'same_formula_groups_audited':within_formula_groups,
        'formula_within_formula_informative_groups':informative_formula_groups,
        'same_formula_CF_constancy_is_expected_not_an_error':True,
        'fold_reports':reports, 'elapsed_seconds':time.monotonic()-started,
        'validation_gain_claimed':False}}
