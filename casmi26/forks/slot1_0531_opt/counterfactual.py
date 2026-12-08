"""Replay cached 6P/STRAT/C2 without recomputing any upstream model features.

This isolated implementation follows the user-selected Version 2 source and
requires an exact baseline replay check before interpreting an experiment. The
original gl_fuse.rerank_multi callable is injected from the actual mounted input,
so its ranking implementation is not guessed or reimplemented here. C2 is the
baseline arm-a unanimity rule with optional candidate-level heterogeneous veto.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

CHANNELS = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
C2_BAD = frozenset(("", "C", "CC", "CCC"))


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _baseline_z(candidates, scores):
    values = np.array([_num(scores.get(s)) for s in candidates], dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return {s: math.nan for s in candidates}
    std = float(np.std(values[valid]))
    if std < 1e-9:
        return {s: (0.0 if ok else math.nan) for s, ok in zip(candidates, valid)}
    mean = float(np.mean(values[valid]))
    return {s: ((float(v)-mean)/std if ok else math.nan)
            for s, v, ok in zip(candidates, values, valid)}


def capture_e160(local_scope, *, output_path=None):
    """Build a truth-free small cache from E160's already computed locals.

    The returned original reranker callable is process-local; its source binding
    is also recorded. The cache has observed query polarity and candidate/model
    scores, never validation truth labels or an alternate inference shortcut.
    """
    required = ("_audit", "_sub_orig", "_all_cands_by_mid", "_fc_cands_by_mid",
                "_fms_by_mid", "_ice_cands_by_mid", "_seps_by_mid", "_lm",
                "_test_df", "_gl_fuse", "_top25_by_mid", *CHANNELS, "_ice_out", "_gl_out")
    if any(name not in local_scope for name in required):
        raise ValueError("The baseline did not finish enough work to create a replay cache")
    if local_scope['_audit'].get('status') != 'applied':
        raise ValueError("Cannot cache a failed or skipped E160 as a completed baseline")
    frame = local_scope['_test_df']
    polarities = frame.assign(_positive=frame.ionization_mode.astype(str).str.lower().str.startswith('pos'))
    all_positive = {str(k): bool(v) for k, v in polarities.groupby('molecule_id')._positive.all().items()}
    module_path = Path(local_scope['_gl_fuse'].__file__)
    evidence = local_scope.get('_evdf')
    if evidence is None:
        raise ValueError("The original raw library evidence is required to reproduce STRAT")
    weak_library_max = {str(k): float(v) for k,v in evidence.groupby('molecule_id')['library_max'].max().items()}
    cache = {
        'format': 'casmi26-stage6b-e160-replay-cache-v1',
        'baseline_e160_completed': True,
        'baseline_full_current_input_branch': bool(local_scope.get('_is_rerun')),
        'query_order': local_scope['_sub_orig']['molecule_id'].astype(str).tolist(),
        'pre_e160_lists': local_scope['_all_cands_by_mid'],
        'scored_candidates': local_scope['_top25_by_mid'],
        'fc_candidates': local_scope['_fc_cands_by_mid'],
        'formula_by_mid': local_scope['_fms_by_mid'],
        'ice_candidates': local_scope['_ice_cands_by_mid'],
        'separators': local_scope['_seps_by_mid'],
        'library_max': local_scope['_lm'],
        'weak_library_max': weak_library_max,
        'query_all_positive': all_positive,
        'scores': {name: local_scope[name] for name in (*CHANNELS, '_ice_out', '_gl_out')},
        'baseline_e160_audit': local_scope['_audit'],
        'baseline_neural_query_counts': {name:len(local_scope[name]) for name in CHANNELS},
        'baseline_neural_finite_candidate_counts': {name:sum(
            math.isfinite(_num(value)) for row in local_scope[name].values() for value in row.values())
            for name in CHANNELS},
        'baseline_top25_eligible_queries': len(local_scope['_top25_by_mid']),
        'baseline_short_candidate_queries':sum(len(row)<2 for row in local_scope['_all_cands_by_mid'].values()),
        'baseline_library_confident_queries':len(local_scope.get('_lib_protected_mids',set())),
        'baseline_library_confidence_is_not_a_6p_tail_exclusion':True,
        'reranker_source_path': str(module_path),
        'reranker_source_sha256': hashlib.sha256(module_path.read_bytes()).hexdigest(),
        'truth_labels_read': False,
    }
    # Normalize NumPy scalar types by an explicit JSON round-trip and reject NaN.
    cache = json.loads(json.dumps(cache, default=lambda x: x.item(), allow_nan=False))
    if output_path is not None:
        path = Path(output_path)
        path.write_text(json.dumps(cache, sort_keys=True, allow_nan=False)+'\n')
    return cache, local_scope['_gl_fuse'].rerank_multi


def replay_6p(cache, *, rerank_multi, ours_scores=None, policy=None, mix_channels=None,
              orthogonal_reranker=None):
    if cache.get('format') != 'casmi26-stage6b-e160-replay-cache-v1' or not cache.get('baseline_e160_completed'):
        raise ValueError("An actual completed E160 cache is required")
    if policy is not None and policy.enabled and orthogonal_reranker is None:
        raise ValueError('Enabled fusion requires an informative-group-aware native reranker')
    predictions, audit = {}, {'ours_channel_queries': 0, 'forward_covered': 0, 'forward_blind': 0,
        'ICEBERG_covered':0,'ICEBERG_blind':0,'GLACIER_only':0,
        'native_4_channel_queries':0,'native_5_channel_queries':0,'native_6_channel_queries':0,
        'orthogonal_weight_coverage_rule':'ICEBERG_coverage; GL-only retains its original five-model proportions'}
    scores = cache['scores']
    for mid in cache['query_order']:
        candidates = list(cache['fc_candidates'].get(mid, []))
        if mid not in cache['ice_candidates'] or len(candidates) < 2:
            predictions[mid] = candidates
            continue
        top = candidates[:25]
        formulas = cache['formula_by_mid'].get(mid, ['']*len(top))
        ice, glacier = scores['_ice_out'].get(mid, {}), scores['_gl_out'].get(mid, {})
        has_i = any(value is not None for value in ice.values())
        has_g = any(value is not None for value in glacier.values())
        neural = [scores[name].get(mid, {}) for name in CHANNELS]
        if has_i and has_g:
            channels, weights = [ice, glacier]+neural, [.25, .25, .22, .10, .10, .08]
        elif has_i or has_g:
            channels, weights = [ice if has_i else glacier]+neural, [.34, .26, .14, .14, .12]
        else:
            channels, weights = neural, [.48, .22, .16, .14]
        audit['forward_covered' if has_i or has_g else 'forward_blind'] += 1
        audit['ICEBERG_covered' if has_i else 'ICEBERG_blind'] += 1
        audit['GLACIER_only'] += int(has_g and not has_i)
        audit[f'native_{len(channels)}_channel_queries'] += 1
        if policy is not None and mix_channels is not None and orthogonal_reranker is None:
            channels, weights, applied = mix_channels(top, channels, weights,
                (ours_scores or {}).get(mid, {}), has_forward_model=has_i, policy=policy)
            audit['ours_channel_queries'] += int(applied)
        if len(top) > 2:
            rest = top[1:]
            if orthogonal_reranker is not None and policy is not None:
                groups_audit = {}
                order = list(orthogonal_reranker(rest, None, [1/(i+2) for i in range(len(rest))],
                    formulas[1:], channels, weights, ours=(ours_scores or {}).get(mid, {}),
                    has_forward_model=has_i, policy=policy, original_rerank=rerank_multi,
                    top_n=len(rest), min_covered=2, audit=groups_audit))
                for key,value in groups_audit.items():
                    audit[key] = audit.get(key, 0)+value
                audit['ours_channel_queries'] += int(groups_audit.get('informative_groups_fused',0)>0)
            else:
                order = list(rerank_multi(rest, None, [1/(i+2) for i in range(len(rest))],
                                         formulas[1:], channels, weights, top_n=len(rest), min_covered=2))
            if sorted(order) != list(range(len(rest))):
                raise ValueError("The actual reranker did not return a complete candidate permutation")
            result = [top[0]]+[rest[i] for i in order]
        else:
            result = top
        if result[0] != top[0] or Counter(result) != Counter(top):
            raise ValueError("6P counterfactual violated the baseline Rank-1/candidate invariants")
        predictions[mid] = result+candidates[25:]
    return predictions, audit


def weak_group(predictions, cache, snapshots, *, library_threshold=.825):
    before_vt = snapshots.get('submission_before_vt.csv', {})
    pre_apex = snapshots.get('submission_pre_apex_extlib.csv', {})
    pre_uniq = snapshots.get('submission_pre_uniq.csv', {})
    weak = set()
    for mid, current in predictions.items():
        reference = before_vt.get(mid, current)
        before = pre_apex.get(mid, reference)
        after = pre_uniq.get(mid, reference)
        if (not cache['weak_library_max'].get(mid, 0) >= library_threshold and
                before and after and before[0] == after[0] and cache['query_all_positive'].get(mid, False)):
            weak.add(mid)
    return weak


def apply_strat(predictions, cache, snapshots, *, group='weak', snapshot='submission_pre_overlay.csv'):
    if group not in {'weak', 'nonweak'} or snapshot not in snapshots:
        raise ValueError("The actual baseline STRAT snapshot and group are required")
    weak = weak_group(predictions, cache, snapshots)
    restored, changed = {}, 0
    for mid, current in predictions.items():
        value = list(current)
        if (mid in weak) == (group == 'weak'):
            original = snapshots[snapshot].get(mid, [])[:25]
            if original:
                value = list(original)
        restored[mid] = value
        changed += value != current
    return restored, {'weak_queries': len(weak), 'restored_or_changed_queries': changed}


def c2_arm_a(predictions, cache, *, formula_fn, key_fn, ours_scores=None,
             policy=None, heterogeneous_guard=None, cap=15, library_guard=.825):
    """Exact baseline blind-group unanimity selection, then optional ours veto.

    Baseline eligible margins are rounded to six places before the global sort,
    as in the selected Notebook. Candidate and molecule ties remain stable.
    """
    if type(cap) is not int or cap < 0:
        raise ValueError("A nonnegative integer C2 cap is required")
    neural, eligible, stats = [cache['scores'][name] for name in CHANNELS], [], Counter()
    for mid, original in predictions.items():
        candidates = list(dict.fromkeys(original[:25]))
        if len(candidates) < 2 or candidates[0] in C2_BAD:
            continue
        ice = cache['scores']['_ice_out'].get(mid, {})
        glacier = cache['scores']['_gl_out'].get(mid, {})
        if any(v is not None for v in ice.values()) or any(v is not None for v in glacier.values()):
            continue
        stats['lists'] += 1
        if library_guard is not None and cache['library_max'].get(mid, 0) >= library_guard:
            stats['library_guarded'] += 1
            continue
        channels = [channel.get(mid, {}) for channel in neural]
        if not all(channels):
            stats['neural_missing'] += 1
            continue
        lead = candidates[0]
        formula = formula_fn(lead)
        same = [candidate for candidate in candidates[1:]
                if candidate not in C2_BAD and formula and formula_fn(candidate) == formula]
        if not same:
            continue
        standardized = [_baseline_z(candidates, channel) for channel in channels]
        leader_values = [_num(channel.get(lead)) for channel in channels]
        if not all(math.isfinite(value) for value in leader_values):
            continue
        challengers = []
        for candidate in same:
            raw = [_num(channel.get(candidate)) for channel in channels]
            if not all(math.isfinite(value) for value in raw) or not all(x>y for x,y in zip(raw, leader_values)):
                continue
            heterogeneous = {'veto': False, 'priority_bonus': 0.0}
            if policy is not None and heterogeneous_guard is not None:
                heterogeneous = heterogeneous_guard(candidates, lead, candidate,
                    (ours_scores or {}).get(mid, {}), policy=policy)
            if heterogeneous['veto']:
                stats['ours_vetoed_candidates'] += 1
                continue
            agreed = min(channel[candidate]-channel[lead] for channel in standardized)
            fused = sum(weight*((channel[candidate] if math.isfinite(channel[candidate]) else 0.)-
                                (channel[lead] if math.isfinite(channel[lead]) else 0.))
                        for weight,channel in zip((.48,.22,.16,.14), standardized))
            if not math.isfinite(agreed) or not math.isfinite(fused):
                continue
            challengers.append(((agreed+float(heterogeneous['priority_bonus']), fused), candidate))
        lead_key = key_fn(lead)
        if not challengers or lead_key is None:
            continue
        challengers.sort(key=lambda item: (-item[0][0], -item[0][1], candidates.index(item[1])))
        chosen = next(((margins,candidate) for margins,candidate in challengers
                       if key_fn(candidate) is not None and key_fn(candidate) != lead_key), None)
        if chosen is None:
            continue
        (first, second), challenger = chosen
        eligible.append({'mid': mid, 'lead': lead, 'challenger': challenger,
                         'metric': round(first,6), 'second': round(second,6)})
    eligible.sort(key=lambda item: (-item['metric'], -item['second'], item['mid']))
    selected = eligible[:cap]
    selected_by_mid = {item['mid']: item for item in selected}
    result = {}
    for mid, candidates in predictions.items():
        value = list(candidates)
        if mid in selected_by_mid:
            entry = selected_by_mid[mid]
            if not value or value[0] != entry['lead'] or entry['challenger'] not in value[1:]:
                raise ValueError("C2 selection escaped its actual candidate list")
            value = [entry['challenger'], entry['lead']]+[s for s in value[1:] if s!=entry['challenger']]
            if Counter(value) != Counter(candidates):
                raise ValueError("C2 changed the candidate multiset")
        result[mid] = value
    return result, {'eligible_queries': len(eligible), 'changed_queries': len(selected),
                    'counts': dict(stats), 'selected': selected}


def replay_experiment(cache, ours_scores, snapshots, *, rerank_multi, formula_fn, key_fn,
                      policy, mix_channels, heterogeneous_guard, actual_baseline,
                      group='weak', snapshot='submission_pre_overlay.csv', cap=15,
                      orthogonal_reranker=None):
    """Compute paired predictions only after reproducing the actual baseline."""
    started = time.monotonic()
    baseline6, base6_audit = replay_6p(cache, rerank_multi=rerank_multi)
    baseline_strat, base_strat_audit = apply_strat(baseline6, cache, snapshots, group=group, snapshot=snapshot)
    baseline, base_c2_audit = c2_arm_a(baseline_strat, cache, formula_fn=formula_fn, key_fn=key_fn, cap=cap)
    if baseline != actual_baseline:
        mismatch = sum(baseline.get(mid) != actual_baseline.get(mid) for mid in set(baseline)|set(actual_baseline))
        raise ValueError(f"Pure replay does not reproduce the actual baseline ({mismatch} queries)")
    fusion6, fusion6_audit = replay_6p(cache, rerank_multi=rerank_multi, ours_scores=ours_scores,
                                    policy=policy, mix_channels=mix_channels,
                                    orthogonal_reranker=orthogonal_reranker)
    fusion_strat, fusion_strat_audit = apply_strat(fusion6, cache, snapshots, group=group, snapshot=snapshot)
    fusion, fusion_c2_audit = c2_arm_a(fusion_strat, cache, formula_fn=formula_fn, key_fn=key_fn, cap=cap)
    guarded, guard_c2_audit = c2_arm_a(fusion_strat, cache, formula_fn=formula_fn, key_fn=key_fn,
                                    ours_scores=ours_scores, policy=policy,
                                    heterogeneous_guard=heterogeneous_guard, cap=cap)
    return {'baseline': baseline, 'fusion_only': fusion, 'fusion_with_veto': guarded,
            'audit': {'actual_baseline_reproduced': True, 'upstream_model_features_recomputed': False,
                      'baseline6p': base6_audit, 'baseline_strat': base_strat_audit, 'baseline_c2': base_c2_audit,
                      'fusion6p': fusion6_audit, 'fusion_strat': fusion_strat_audit,
                      'fusion_c2': fusion_c2_audit, 'guarded_c2': guard_c2_audit,
                      'elapsed_seconds': time.monotonic()-started}}
