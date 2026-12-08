"""Small, opt-in ranking hooks for the isolated 0.531 experiment.

No models, datasets, API clients, or notebooks are loaded on import. Real model
scores and a separately verified evaluation receipt must be supplied by the
caller. Defaults preserve the baseline. These helpers are not CV evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FusionPolicy:
    enabled: bool = False
    validation_mode: str = "strict"
    negative_weight: float = 0.0
    positive_weight: float = 0.0
    c2_veto_margin: float = math.inf
    c2_priority_weight: float = 0.0

    def __post_init__(self):
        if self.validation_mode not in {"strict", "exploratory", "fixed_prior_online_experiment"}:
            raise ValueError("Unknown validation interpretation")
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in
                   (self.negative_weight, self.positive_weight)):
            raise ValueError("Fusion weights must be finite convex weights")
        if self.c2_veto_margin < 0 or math.isnan(self.c2_veto_margin):
            raise ValueError("A nonnegative veto margin is required")
        if not math.isfinite(self.c2_priority_weight) or self.c2_priority_weight < 0:
            raise ValueError("A finite nonnegative C2 priority weight is required")


def require_actual_validation(receipt: Mapping, *, policy: FusionPolicy) -> None:
    """Fail closed before applying an experimental policy to real predictions.

    The receipt is evidence supplied and verified by the controller, not a token
    produced by unit tests or public placeholder timing. Unknown base-checkpoint
    exposure does not satisfy the requested leak-free validation contract.
    """
    if not policy.enabled:
        return
    if policy.validation_mode == 'fixed_prior_online_experiment':
        raise ValueError('A fixed-prior online experiment requires its actual GPU diagnostic gate, not a CV receipt')
    required = ("actual_model_scores", "actual_truth_labels", "identity_disjoint",
                "ours_fold_exclusion_verified",
                "reference_and_candidate_masks_verified", "paired_baseline_comparison",
                "policy_selected_without_test_or_public_lb")
    if not all(receipt.get(key) is True for key in required):
        raise ValueError("Experimental fusion lacks its actual held-out validation evidence")
    if receipt.get("public_placeholder") is not False or receipt.get("synthetic") is not False:
        raise ValueError("Placeholder and synthetic checks cannot authorize scientific fusion")
    if int(receipt.get("unique_validation_molecules", 0)) <= 0:
        raise ValueError("A positive measured validation cohort is required")
    if policy.validation_mode == "strict":
        if receipt.get("base_checkpoint_exclusion_verified") is not True or receipt.get("stable_positive_validation_gain") is not True:
            raise ValueError("Strict held-out validation needs verified base exclusions and stable positive gain")
    elif (receipt.get("interpretation") != "exploratory" or
          not _disclosed_exposure(receipt.get("upstream_checkpoint_training_exposure")) or
          receipt.get("no_destructive_regression") is not True or
          receipt.get("nonzero_reasonable_changes") is not True):
        raise ValueError("Exploratory approval must disclose exposure and actual non-destructive changes")


def _disclosed_exposure(value):
    """Allow accurate mixed known-in-sample and unpublished-checkpoint disclosures."""
    if isinstance(value, str):
        return value in {'unknown', 'known_overlap', 'known_and_unknown'}
    if not isinstance(value, Mapping) or set(value) != {'known_in_sample_models', 'unverified_models'}:
        return False
    groups = [value['known_in_sample_models'], value['unverified_models']]
    return (all(isinstance(group, list) and all(isinstance(name, str) and bool(name.strip()) for name in group)
                for group in groups) and any(groups))


def require_fixed_prior_diagnostic(report: Mapping, *, expected_adapter_sha256: str,
                                   expected_manifest_sha256: str) -> dict:
    """Authorize technical activation using an actual eight-query GPU result.

    The user explicitly waived the new 250-NP experiment. This gate is technical
    evidence only; it does not manufacture validation labels, unbiased CV,
    improvement, or a full-400 performance result.
    """
    if (report.get('format') != 'stage6b-stage5-topk-gpu-diagnostic-v1' or
            report.get('status') != 'ACTUAL_GPU_DIAGNOSTIC_COMPLETED' or
            report.get('molecules') != 8 or report.get('candidates_per_molecule') != 25 or
            report.get('actual_neural_candidate_scores') != 200 or
            report.get('adapter_source_sha256') != expected_adapter_sha256 or
            report.get('bundle_manifest_sha256') != expected_manifest_sha256 or
            report.get('truth_columns_read_into_query_features') is not False):
        raise ValueError('The exact actual eight-query GPU diagnostic is required')
    gpu = report.get('gpus', [])
    if (len(gpu) != 2 or {row.get('device') for row in gpu} != {'cuda:0','cuda:1'} or
            any('T4' not in str(row.get('name','')) or row.get('actual_matmul_completed') is not True for row in gpu)):
        raise ValueError('Two actual T4 CUDA probes are required')
    model_rows = report.get('actual_gpu_forward_audit', [])
    expected = {(fold,component) for fold in range(5) for component in ('spectrum','molecular','formula')}
    if (len(model_rows) != 15 or {(row.get('fold'),row.get('component')) for row in model_rows} != expected or
            any(row.get('forward_calls',0) < 1 or row.get('forward_calls_in_inference_mode') != row.get('forward_calls')
                or row.get('forward_calls_without_cuda_autocast') != row.get('forward_calls')
                or row.get('tensor_devices') != ['cuda:1'] or row.get('floating_parameter_dtypes') != ['torch.float32']
                for row in model_rows)):
        raise ValueError('All five retriever pairs and five formula models must actually execute on CUDA')
    adapter = report.get('adapter_report', {})
    if (adapter.get('folds') != list(range(5)) or adapter.get('molecules') != 8 or
            adapter.get('cuda_used') is not True or adapter.get('catalogue_or_embedding_index_opened') is not False):
        raise ValueError('Candidate-only five-fold GPU execution was not established')
    for key in ('baseline_rankings_modified','submission_csv_created','CV_or_leaderboard_gain_claimed','full400_runtime_measured'):
        if report.get(key) is not False:
            raise ValueError('Technical diagnostics must not claim a scientific or full-400 result')
    return {'mode':'fixed_prior_online_experiment','actual_eight_query_gpu_diagnostic_passed':True,
            'new_250_np_validation_run':False,'new_250_np_validation_waived_by_user':True,
            'validation_or_leaderboard_gain_claimed':False,
            'base_training_exposure_removed_or_disjoint_claimed':False,
            'fixed_weights':{'ICEBERG_blind':.15,'ICEBERG_covered':.08,'C2_veto_margin':1.0},
            'full400_runtime_still_requires_actual_measurement':True}


def require_fixed_prior_autodl_diagnostic(report: Mapping, qualification: Mapping, *,
        expected_adapter_sha256: str, expected_manifest_sha256: str) -> dict:
    """Activate from separately verified single-RTX evidence, never T4 evidence.

    The independent verifier reads the actual score/report files and formal
    manifest. Its qualification is bound here to the exact report and source
    commitments. Production still has to execute and verify its own T4x2 run.
    """
    digest = lambda value: isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None
    n = report.get('molecules')
    if (report.get('format') != 'stage6b-stage5-topk-autodl-diagnostic-v1' or
            report.get('platform') != 'autodl' or
            report.get('status') != 'ACTUAL_AUTODL_GPU_DIAGNOSTIC_COMPLETED' or
            type(n) is not int or not 8 <= n <= 30 or report.get('candidates_per_molecule') != 25 or
            report.get('actual_neural_candidate_scores') != n * 25 or
            report.get('adapter_source_sha256') != expected_adapter_sha256 or
            report.get('bundle_manifest_sha256') != expected_manifest_sha256):
        raise ValueError('An actual platform-scoped AutoDL Top25 diagnostic is required')
    canonical = hashlib.sha256(json.dumps(report, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    required = ('actual_rtx_pro_6000_verified', 'single_gpu_cuda0_verified',
        'all_five_nn_and_five_formula_models_executed', 'finite_aligned_scores_verified',
        'actual_memory_and_timing_checks_passed', 'source_code_and_manifest_bound')
    if (qualification.get('format') != 'stage6b-autodl-diagnostic-qualification-v1' or
            qualification.get('status') != 'ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED' or
            qualification.get('platform') != 'autodl' or
            not all(qualification.get(key) is True for key in required) or
            qualification.get('report_canonical_sha256') != canonical or
            not digest(qualification.get('report_file_sha256')) or
            qualification.get('scores_file_sha256') != report.get('scores_sha256') or
            not digest(qualification.get('scores_file_sha256')) or
            qualification.get('molecules') != n or
            qualification.get('actual_candidate_scores') != n * 25 or
            qualification.get('actual_neural_candidate_scores') != n * 25 or
            qualification.get('actual_formula_candidate_scores') != report.get('actual_formula_candidate_scores') or
            type(report.get('actual_formula_candidate_scores')) is not int or
            not 0 < report['actual_formula_candidate_scores'] <= n * 25):
        raise ValueError('A matching independently verified AutoDL qualification is required')
    checks = qualification.get('checks')
    if (not isinstance(checks, Mapping) or not checks or
            not all(value is True for value in checks.values()) or qualification.get('blocked_reasons') != [] or
            not isinstance(qualification.get('actual_timing_and_memory'), Mapping) or
            not qualification['actual_timing_and_memory']):
        raise ValueError('Actual AutoDL finite-score, timing, memory and source checks must all pass')
    fields = {'adapter_source_sha256', 'bundle_manifest_sha256', 'public_test_sha256',
        'baseline_submission_sha256', 'runtime_source_sha256', 'request_payload_sha256'}
    commitments = report.get('source_commitments')
    if (not isinstance(commitments, Mapping) or set(commitments) != fields or
            any(not digest(commitments[key]) or commitments[key] != report.get(key) for key in fields) or
            qualification.get('source_commitments') != commitments or
            any(qualification.get(key) != report.get(key) for key in
                ('adapter_source_sha256', 'bundle_manifest_sha256', 'runtime_source_sha256'))):
        raise ValueError('AutoDL qualification must bind the executed sources and formal manifest')
    gpu = report.get('gpus', [])
    if (len(gpu) != 1 or gpu[0].get('device') != 'cuda:0' or
            'RTXPRO6000' not in re.sub(r'[^A-Z0-9]', '', str(gpu[0].get('name', '')).upper()) or
            gpu[0].get('actual_matmul_completed') is not True or
            report.get('predictor_device') != 'cuda:0' or report.get('actual_cuda_device_count') != 1 or
            report.get('actual_cuda_available') is not True):
        raise ValueError('Single actual RTX PRO 6000 CUDA execution is required')
    bindings = report.get('expected_checkpoint_sha256_by_fold')
    if (not isinstance(bindings, Mapping) or set(bindings) != set(map(str, range(5))) or
            any(not isinstance(row, Mapping) or set(row) != {'retriever', 'formula'} or
                any(not digest(value) for value in row.values()) for row in bindings.values())):
        raise ValueError('Five actual retriever/formula checkpoint bindings are required')
    rows = report.get('actual_gpu_forward_audit', [])
    expected = {(fold, role) for fold in range(5) for role in ('spectrum', 'molecular', 'formula')}
    if (len(rows) != 15 or {(row.get('fold'), row.get('component')) for row in rows} != expected or
            any(type(row.get('forward_calls')) is not int or row['forward_calls'] < 1 or
                row.get('forward_calls_in_inference_mode') != row['forward_calls'] or
                row.get('forward_calls_without_cuda_autocast') != row['forward_calls'] or
                row.get('tensor_devices') != ['cuda:0'] or row.get('floating_parameter_dtypes') != ['torch.float32'] or
                type(row.get('parameter_count')) is not int or row['parameter_count'] <= 0 or
                row.get('checkpoint_sha256') != bindings[str(row['fold'])][
                    'formula' if row['component'] == 'formula' else 'retriever'] for row in rows)):
        raise ValueError('Fifteen bound FP32 inference-mode AutoDL model components are required')
    adapter = report.get('adapter_report', {})
    if (adapter.get('folds') != list(range(5)) or adapter.get('molecules') != n or
            adapter.get('cuda_used') is not True or adapter.get('device') != 'cuda:0' or
            adapter.get('catalogue_or_embedding_index_opened') is not False):
        raise ValueError('Actual candidate-only five-fold AutoDL execution was not established')
    for key in ('baseline_rankings_modified', 'submission_csv_created', 'CV_or_leaderboard_gain_claimed',
                'truth_columns_read_into_query_features', 'np250_validation_performed',
                'full400_runtime_measured', 'kaggle_t4_runtime_measured', 't4x2_verified'):
        if report.get(key) is not False:
            raise ValueError('AutoDL diagnostic cannot claim Kaggle, full400 or scientific validation')
    for key in ('actual_t4x2_verified', 't4x2_verified', 'kaggle_t4_runtime_measured',
                'full400_runtime_measured', 'np250_cv_success_claimed'):
        if qualification.get(key) is not False:
            raise ValueError('AutoDL qualification cannot substitute for actual Kaggle validation')
    return {'mode': 'fixed_prior_online_experiment', 'activation_platform': 'autodl',
        'actual_single_rtx_pro_6000_diagnostic_passed': True, 'actual_diagnostic_molecules': n,
        'actual_t4x2_verified': False, 'kaggle_t4_runtime_measured': False,
        'diagnostic_report_canonical_sha256': canonical,
        'diagnostic_report_file_sha256': qualification['report_file_sha256'],
        'diagnostic_scores_file_sha256': qualification['scores_file_sha256'],
        'new_250_np_validation_run': False, 'new_250_np_validation_waived_by_user': True,
        'validation_or_leaderboard_gain_claimed': False,
        'base_training_exposure_removed_or_disjoint_claimed': False,
        'fixed_weights': {'ICEBERG_blind': .15, 'ICEBERG_covered': .08, 'C2_veto_margin': 1.0},
        'full400_runtime_still_requires_actual_measurement': True,
        'formal_kaggle_t4x2_validation_still_required': True}


def finite_zscores(candidates: Sequence[str], scores: Mapping[str, float]) -> dict[str, float]:
    """Population z-scores; missing values remain absent, constant scores become 0."""
    usable = {}
    for candidate in dict.fromkeys(candidates):
        try:
            value = float(scores[candidate])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            usable[candidate] = value
    if len(usable) < 2:
        return {}
    scale = max(1., max(abs(value) for value in usable.values()))
    scaled = {candidate: value / scale for candidate, value in usable.items()}
    mean = math.fsum(scaled.values()) / len(scaled)
    sd = math.sqrt(math.fsum((value - mean) ** 2 for value in scaled.values()) / len(scaled))
    return {candidate: (0.0 if sd < 1e-9 / scale else (value - mean) / sd)
            for candidate, value in scaled.items()}


def add_orthogonal_channel(candidates: Sequence[str], score_dicts: Sequence[Mapping[str, float]],
                           weights: Sequence[float], ours: Mapping[str, float], *,
                           has_forward_model: bool, policy: FusionPolicy):
    """Return inputs to gl_fuse.rerank_multi without ever moving rank 1 itself.

    The baseline's rerank_multi owns within-channel normalization and the exact
    same-formula fusion. Ours is appended as a new score dictionary. Existing
    weights retain their proportions and total one. No unusable score is imputed.
    """
    if len(score_dicts) != len(weights) or not weights:
        raise ValueError("One weight per baseline channel is required")
    if not all(math.isfinite(float(w)) and float(w) >= 0 for w in weights):
        raise ValueError("Invalid baseline weights")
    if not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("The baseline weights must sum to one")
    result, result_weights = list(score_dicts), list(weights)
    weight = policy.positive_weight if has_forward_model else policy.negative_weight
    standardized = finite_zscores(candidates, ours)
    if (not policy.enabled or weight == 0 or len(standardized) < 2 or
            not any(abs(value) > 1e-12 for value in standardized.values())):
        return result, result_weights, False
    return result + [standardized], [float(w) * (1 - weight) for w in weights] + [weight], True


def rerank_with_orthogonal(smis, keys, scores, formulas, score_dicts, weights, *,
        ours, has_forward_model, policy, original_rerank, top_n=60,
        min_covered=2, tie_eps=1e-9, audit=None):
    """Apply convex fusion only within informative same-formula groups.

    The native reranker keeps a fixed unit-weight rank-prior channel, so blindly
    shrinking old channels where ours is constant would change the prior's
    relative strength. Such groups use the original weights exactly. Groupwise
    native calls retain original rank-prior values and preserve every slot.
    """
    if not (len(smis) == len(scores) == len(formulas)) or (keys is not None and len(keys) != len(smis)):
        raise ValueError('Aligned candidate, formula, identity and baseline-score rows are required')
    if not policy.enabled:
        return original_rerank(smis, keys, scores, formulas, score_dicts, weights,
            top_n=top_n, min_covered=min_covered, tie_eps=tie_eps)
    groups = {}
    for position in range(min(int(top_n), len(smis))):
        groups.setdefault(formulas[position], []).append(position)
    order = list(range(len(smis)))
    for positions in groups.values():
        if len(positions) < 2:
            continue
        candidates = [smis[i] for i in positions]
        channels, lams, applied = add_orthogonal_channel(candidates, score_dicts, weights,
            ours, has_forward_model=has_forward_model, policy=policy)
        if audit is not None:
            key = 'informative_groups_fused' if applied else 'uninformative_groups_exact_baseline'
            audit[key] = audit.get(key, 0)+1
        local = list(original_rerank(candidates,
            None if keys is None else [keys[i] for i in positions], [scores[i] for i in positions],
            [formulas[i] for i in positions], channels, lams,
            top_n=len(positions), min_covered=min_covered, tie_eps=tie_eps))
        if sorted(local) != list(range(len(positions))):
            raise ValueError('The native group reranker did not return a complete permutation')
        for slot, source in zip(positions, local):
            order[slot] = positions[source]
    return order


def c2_heterogeneous_guard(candidates: Sequence[str], lead: str, challenger: str,
                           ours: Mapping[str, float], *, policy: FusionPolicy):
    """Filter/reprioritize an already unanimous four-model C2 challenger.

    Missing/constant orthogonal scores cannot veto or raise swap priority. The
    caller must retain all original formula, identity, library, and cap guards.
    """
    z = finite_zscores(candidates, ours)
    audit = {"available": lead in z and challenger in z, "veto": False,
             "orthogonal_margin": None, "priority_bonus": 0.0}
    if not policy.enabled or not audit["available"]:
        return audit
    margin = z[challenger] - z[lead]
    audit.update(orthogonal_margin=margin,
                 veto=-margin > policy.c2_veto_margin,
                 priority_bonus=max(0.0, margin) * policy.c2_priority_weight)
    return audit


def mass_consensus_weights(neutral_masses: Sequence[float], *, ppm=20.0,
                           outlier_weight=0.1) -> list[float]:
    """Conservative metadata-only outlier proposal; caller must validate before use.

    At least four spectra and a >=75% cluster of >=3 usable spectra are required.
    Ambiguous dual clusters, missing masses, and smaller groups remain untouched.
    This does not infer fragment incompatibility from metadata alone.
    """
    if not math.isfinite(ppm) or ppm <= 0 or not 0 <= outlier_weight <= 1:
        raise ValueError("Invalid outlier configuration")
    weights = [1.0] * len(neutral_masses)
    if len(neutral_masses) < 4:
        return weights
    masses = []
    for i, value in enumerate(neutral_masses):
        try:
            mass = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(mass) and mass > 0:
            masses.append((i, mass))
    if len(masses) < 4:
        return weights
    clusters = []
    for _, center in masses:
        members = frozenset(i for i, mass in masses if abs(mass - center) / center * 1e6 <= ppm)
        clusters.append(members)
    largest = max(map(len, clusters))
    winners = {group for group in clusters if len(group) == largest}
    if largest < 3 or largest < math.ceil(0.75 * len(masses)) or len(winners) != 1:
        return weights
    good = winners.pop()
    for i, _ in masses:
        if i not in good:
            weights[i] = outlier_weight
    return weights
