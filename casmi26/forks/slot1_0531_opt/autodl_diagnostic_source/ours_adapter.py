"""Candidate-only Stage5 scoring for the isolated 0.531 experiment.

No catalogue, retrieval index, spectral library, tree ranker, or network is
opened here. These independently implemented towers are not official MIST,
MIST-CF, or DreaMS pretrained checkpoints. Formula logits below are conditional
on proposed candidate formula features; they are NOT full-universe formula
probabilities. This module makes no claim of local-CV or leaderboard benefit.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np


def stable_z(values, valid=None, *, epsilon=1e-8):
    """Population z scores over finite available candidates; others remain zero."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("A score vector and positive finite epsilon are required")
    available = np.isfinite(values)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError("Availability mask differs from score shape")
        available &= mask
    result = np.zeros(values.shape, dtype=np.float64)
    if available.sum() < 2:
        return result
    selected = values[available]
    # Scaling before centering also avoids overflow on extreme finite values.
    scale = max(1., float(np.max(np.abs(selected))))
    centered = selected / scale - np.mean(selected / scale)
    std = float(np.sqrt(np.mean(centered * centered)))
    if std > epsilon / scale:
        result[available] = centered / std
    return result


def formula_subset_features(spectra, formulas, config):
    """Use existing 16-feature chemistry without enumerating all parent formulas.

    Mass-window eligibility, training atom caps and best observed mass-hypothesis
    selection match generate_formula_universe. Fragment features reuse its real
    batch helper. Enumeration-budget failures propagate: unavailable chemistry
    must not masquerade as a computed negative score. No truth fields are read.
    """
    from src.chemistry.adducts import precursor_error_ppm
    from src.chemistry.mass_triangulation import triangulate_mass
    from src.models.formula_features import observed_formula_features_batch
    from src.models.formula_net import (ELEMENTS, FormulaCandidate, exact_formula_mass,
        formula_counts, formula_feature_vector, rdbe, senior_valid)
    from src.pipeline.stage2 import observed_spectra

    config.validate()
    rows = observed_spectra(spectra)
    features = np.zeros((len(formulas), 16), dtype=np.float32)
    available = np.zeros(len(formulas), dtype=bool)
    mass = triangulate_mass(rows, ppm_tolerance=config.ppm,
        max_isotope_offset=config.max_isotope_offset, max_hypotheses=config.max_hypotheses)
    if not mass['mass_hypotheses'] or mass['hypotheses_truncated']:
        return features, available, {'status': 'mass_unavailable', 'formula_universe_enumerated': False}
    unique, mapped = {}, {}
    for position, formula in enumerate(formulas):
        try:
            counts = formula_counts(formula)
        except (TypeError, ValueError):
            continue
        if not senior_valid(counts):
            continue
        if config.max_counts is not None and any(
                count > config.max_counts.get(element, 0) for element, count in zip(ELEMENTS, counts)):
            continue
        candidate = FormulaCandidate(formula, counts, exact_formula_mass(counts), rdbe(counts))
        centers = []
        for hypothesis in mass['mass_hypotheses']:
            center = hypothesis['neutral_mass']
            width = max(config.ppm, hypothesis['ppm_window'])
            lo, hi = center * (1 - width * 1e-6), center * (1 + width * 1e-6)
            if hi <= 1500 and lo - 1e-9 <= candidate.exact_mass <= hi + 1e-9:
                centers.append((abs(candidate.ppm_error(center)), center))
        if not centers:
            continue
        # min is stable in hypothesis order, matching the original strict < update.
        center = min(centers, key=lambda item: item[0])[1]
        mapped[position] = counts
        unique.setdefault(counts, (candidate, center))
    ordered = list(unique)
    pairs = [unique[key] for key in ordered]
    diagnostics = {'status': 'ok', 'formula_universe_enumerated': False,
        'proposed_formulas': len(formulas), 'eligible_unique_formulas': len(pairs),
        'full_universe_probability_claimed': False}
    if not pairs:
        return features, available, diagnostics
    if config.fragment_explanation:
        matrix, fragment = observed_formula_features_batch(
            [item[0] for item in pairs], [item[1] for item in pairs], rows,
            explain_top_peaks=config.explain_top_peaks, fragment_ppm=config.fragment_ppm,
            max_fragment_states=config.max_fragment_states)
        diagnostics['fragment_features'] = fragment
    else:
        matrix = []
        for candidate, center in pairs:
            ppm_errors = []
            for row in rows:
                try:
                    ppm_errors.append(precursor_error_ppm(row.get('precursor_mz'),
                        candidate.exact_mass, row.get('adduct')))
                except (TypeError, ValueError):
                    pass
            matrix.append(formula_feature_vector(candidate, center, ppm_errors=ppm_errors))
        matrix = np.asarray(matrix, dtype=np.float32)
    lookup = {key: value for key, value in zip(ordered, matrix)}
    for position, key in mapped.items():
        features[position] = lookup[key]
        available[position] = True
    if not np.isfinite(features).all():
        raise RuntimeError('Nonfinite proposed-formula chemistry features')
    return features, available, diagnostics


def _formula_preparation_key(config):
    from src.pipeline.stage3_formula import _GENERATION_CONFIG_FIELDS
    return json.dumps({name: getattr(config, name) for name in _GENERATION_CONFIG_FIELDS},
        sort_keys=True, allow_nan=False)


def _prepare_formula_subsets(groups, formulas_by_query, config):
    return [formula_subset_features(rows, formulas, config)
            for rows, formulas in zip(groups, formulas_by_query)]


def _formula_logits_many(predictor, groups, formulas_by_query, *, batch_size, prepared=None):
    import torch
    from src.pipeline.stage3_formula import collate_observed_formula_spectra

    if prepared is None:
        prepared = _prepare_formula_subsets(groups, formulas_by_query, predictor.config)
    if len(prepared) != len(groups) or len(formulas_by_query) != len(groups):
        raise ValueError('Formula feature rows do not align with supplied queries')
    output = [np.full(len(formulas), np.nan, dtype=np.float64) for formulas in formulas_by_query]
    active = [index for index, (_, valid, _) in enumerate(prepared) if valid.any()]
    for start in range(0, len(active), batch_size):
        indices = active[start:start + batch_size]
        counts = [int(prepared[index][1].sum()) for index in indices]
        features = np.zeros((len(indices), max(counts), 16), dtype=np.float32)
        mask = np.zeros((len(indices), max(counts)), dtype=bool)
        for position, index in enumerate(indices):
            features[position, :counts[position]] = prepared[index][0][prepared[index][1]]
            mask[position, :counts[position]] = True
        inputs = collate_observed_formula_spectra([groups[index] for index in indices],
            top_peaks=predictor.config.top_peaks, device=predictor.device)
        with torch.inference_mode(), torch.autocast(torch.device(predictor.device).type, enabled=False):
            logits = predictor.model(**inputs,
                formula_features=torch.as_tensor(features, device=predictor.device),
                candidate_mask=torch.as_tensor(mask, device=predictor.device)).float().cpu().numpy()
        if not np.isfinite(logits[mask]).all():
            raise RuntimeError('Nonfinite proposed-formula model logits')
        for position, index in enumerate(indices):
            output[index][prepared[index][1]] = logits[position, :counts[position]]
    return output, [item[2] for item in prepared]


def _candidate(row):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.models.formula_net import exact_formula_mass, formula_counts

    text = row['smiles']
    if not isinstance(text, str) or not text:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(text)
    key = canonicalize_smiles_to_ik14(text)
    if mol is None or not key or not mol.GetNumAtoms() or Chem.GetFormalCharge(mol) != 0:
        return None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    try:
        mass = exact_formula_mass(formula_counts(formula))
    except ValueError:
        # Unsupported elements are explicit missing evidence, not fake model zeros.
        return None
    return SimpleNamespace(smiles=text, key=key, exact_mass=mass, formula=formula)


class Stage5TopKAdapter:
    """Load one fold at a time, score all supplied TopK groups, average scalars.

    ``fold_loader(fold, device)`` returns the audited RetrieverPredictor and
    FormulaPredictor. Production requires all five folds; validation explicitly
    chooses its held-out fold. No baseline ranking is changed by this class.
    """
    def __init__(self, fold_loader, *, reporting_fold=None, device='cuda:1',
                 query_batch_size=4, candidate_batch_size=256, require_cuda=True):
        import torch
        if reporting_fold is not None and (type(reporting_fold) is not int or reporting_fold not in range(5)):
            raise ValueError('Reporting fold must be 0..4 or production None')
        if any(type(value) is not int or value < 1 for value in (query_batch_size, candidate_batch_size)):
            raise ValueError('Positive integer batch sizes required')
        self.folds = tuple(range(5)) if reporting_fold is None else (reporting_fold,)
        self.fold_loader, self.device = fold_loader, torch.device(device)
        self.query_batch_size, self.candidate_batch_size = query_batch_size, candidate_batch_size
        if require_cuda and (self.device.type != 'cuda' or not torch.cuda.is_available()):
            raise RuntimeError('Real CUDA is required; no silent CPU fallback')
        self.last_report = None

    @classmethod
    def from_bundle(cls, root, *, expected_manifest_sha256, **kwargs):
        """Read only source-bound provenance and models, never catalogue assets."""
        from src.pipeline.stage3_evaluation import RetrieverPredictor
        from src.pipeline.stage3_formula import FormulaPredictor

        root = Path(root).resolve()
        def asset(relative):
            relative = Path(relative)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe relative asset path')
            path = root / relative
            if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents) if p != root.parent):
                raise ValueError('Nonregular/symlink model asset')
            if not path.resolve().is_relative_to(root):
                raise ValueError('Asset escaped bundle root')
            return path
        def digest(path):
            with path.open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest_path = asset('stage5_bundle_manifest.json')
        if digest(manifest_path) != expected_manifest_sha256:
            raise ValueError('Stage5 bundle manifest SHA mismatch')
        manifest = json.loads(manifest_path.read_text())
        files = {entry['path']: entry for entry in manifest['files']}
        provenance_name = manifest['layout']['model_provenance']
        provenance_path = asset(provenance_name)
        if digest(provenance_path) != files[provenance_name]['sha256']:
            raise ValueError('Stage5 model provenance SHA mismatch')
        rows = json.loads(provenance_path.read_text())['folds']
        if len(rows) != 5 or {row['fold'] for row in rows} != set(range(5)):
            raise ValueError('Actual five-fold model provenance required')
        by_fold = {row['fold']: row for row in rows}
        def load(fold, device):
            outputs = []
            for name, predictor in (('retriever', RetrieverPredictor), ('formula', FormulaPredictor)):
                row = by_fold[fold][name]
                record = files[row['path']]
                path = asset(row['path'])
                if (record['role'] != 'model' or record['sha256'] != row['checkpoint_sha256']
                        or path.stat().st_size != record['size_bytes']):
                    raise ValueError('Model manifest/provenance binding mismatch')
                proof = {**row['training_provenance'], 'checkpoint_sha256': row['checkpoint_sha256']}
                outputs.append(predictor.from_checkpoint(path, provenance=proof,
                    device=str(device), allow_production=False))
            return tuple(outputs)
        return cls(load, **kwargs)

    def score_requests(self, requests):
        import torch
        from src.pipeline.stage2 import observed_spectra
        from src.pipeline.stage3_gpu_scoring import score_retriever_many

        self.last_report = None
        started = time.monotonic()
        requests = list(requests)
        if not requests:
            raise ValueError('At least one query request is required')
        ids = [row['molecule_id'] for row in requests]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate molecule IDs')
        groups, candidates, positions = [], [], []
        for request in requests:
            raw = request['candidates']
            if not 1 <= len(raw) <= 40:
                raise ValueError('Each request requires 1..40 candidates')
            candidate_ids = [row['candidate_id'] for row in raw]
            if len(set(candidate_ids)) != len(candidate_ids):
                raise ValueError('Duplicate candidate IDs within a molecule')
            rows = observed_spectra(request['spectra'])
            if not 1 <= len(rows) <= 16:
                raise ValueError('Each request requires 1..16 observed spectra')
            parsed = [(index, _candidate(row)) for index, row in enumerate(raw)]
            parsed = [(index, candidate) for index, candidate in parsed if candidate is not None]
            groups.append(rows)
            candidates.append([candidate for _, candidate in parsed])
            positions.append([index for index, _ in parsed])
        cosine_sum = [np.zeros(len(group), dtype=np.float64) for group in candidates]
        formula_sum = [np.zeros(len(group), dtype=np.float64) for group in candidates]
        formula_count = [np.zeros(len(group), dtype=np.int32) for group in candidates]
        spec_z_sum = [np.zeros(len(group), dtype=np.float64) for group in candidates]
        formula_by_fold = []
        formula_prepared_cache = {}
        formulas_by_query = [[candidate.formula for candidate in group] for group in candidates]
        fold_reports = []
        for fold in self.folds:
            fold_started = time.monotonic()
            nn, cf = self.fold_loader(fold, self.device)
            try:
                def normalized_device(value):
                    device = torch.device(value)
                    if device.type == 'cuda' and device.index is None:
                        return torch.device('cuda', torch.cuda.current_device())
                    return device
                if any(normalized_device(model.device) != normalized_device(self.device) for model in (nn, cf)):
                    raise ValueError('Loaded model device differs from explicitly requested device')
                if any(normalized_device(t.device) != normalized_device(self.device)
                        for model in (nn.spectrum, nn.molecular, cf.model)
                        for t in (*model.parameters(), *model.buffers())):
                    raise ValueError('Loaded tensor device differs from explicitly requested device')
                if any(fold not in model.provenance.get('excluded_training_folds', []) for model in (nn, cf)):
                    raise ValueError('Fold scoring requires its matching held-out NN and CF')
                if cf.model.training or any(t.is_floating_point() and t.dtype != torch.float32
                        for t in (*cf.model.parameters(), *cf.model.buffers())):
                    raise ValueError('FormulaNet requires eval-mode FP32 parameters')
                with torch.inference_mode():
                    scored = score_retriever_many(nn, groups, candidates,
                        query_batch_size=self.query_batch_size, candidate_batch_size=self.candidate_batch_size)
                    generation_key = _formula_preparation_key(cf.config)
                    if generation_key not in formula_prepared_cache:
                        formula_prepared_cache[generation_key] = _prepare_formula_subsets(
                            groups, formulas_by_query, cf.config)
                    formula, diagnostics = _formula_logits_many(cf, groups, formulas_by_query,
                        batch_size=self.query_batch_size, prepared=formula_prepared_cache[generation_key])
                for index, (scores, logits) in enumerate(zip(scored, formula)):
                    cosine_sum[index] += scores[:, 0]
                    spec_z_sum[index] += stable_z(scores[:, 0])
                    valid = np.isfinite(logits)
                    formula_sum[index][valid] += logits[valid]
                    formula_count[index] += valid
                formula_by_fold.append(formula)
                fold_reports.append({'fold': fold, 'elapsed_seconds': time.monotonic() - fold_started,
                    'formula_status_counts': {status: sum(d['status'] == status for d in diagnostics)
                        for status in sorted({d['status'] for d in diagnostics})}})
            finally:
                del nn, cf
                gc.collect()
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        output = []
        for index, request in enumerate(requests):
            size = len(request['candidates'])
            common_formula_mask = formula_count[index] == len(self.folds)
            formula_z = np.mean([stable_z(values[index], common_formula_mask)
                                 for values in formula_by_fold], axis=0)
            row = {'molecule_id': request['molecule_id'],
                'candidate_ids': [item['candidate_id'] for item in request['candidates']],
                'smiles': [item['smiles'] for item in request['candidates']],
                'spec_available': [False] * size, 'formula_available': [False] * size,
                'cosine_mean': [None] * size, 'formula_logit_mean': [None] * size,
                'z_ours_spec': [0.] * size, 'z_ours_formula': [0.] * size}
            for inner, position in enumerate(positions[index]):
                row['spec_available'][position] = True
                row['cosine_mean'][position] = float(cosine_sum[index][inner] / len(self.folds))
                row['z_ours_spec'][position] = float(spec_z_sum[index][inner] / len(self.folds))
                # Fold-dependent eligibility cannot silently shrink the ensemble.
                if formula_count[index][inner] == len(self.folds):
                    row['formula_available'][position] = True
                    row['formula_logit_mean'][position] = float(formula_sum[index][inner] / len(self.folds))
                    row['z_ours_formula'][position] = float(formula_z[inner])
            output.append(row)
        self.last_report = {'format': 'stage6b-candidate-only-stage5-adapter-v1',
            'molecules': len(requests), 'proposed_candidates': sum(len(row['candidates']) for row in requests),
            'valid_neural_candidates': sum(map(len, candidates)), 'folds': list(self.folds),
            'device': str(self.device), 'cuda_used': self.device.type == 'cuda',
            'gpu_name': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
            'cuda_peak_allocated_bytes_since_process_start': torch.cuda.max_memory_allocated(self.device)
                if self.device.type == 'cuda' else None,
            'unique_formula_preparation_configurations': len(formula_prepared_cache),
            'fold_load_policy': 'sequential_one_NN_and_one_CF_then_release',
            'latent_vectors_averaged': False, 'full_formula_universe_probability_claimed': False,
            'catalogue_or_embedding_index_opened': False, 'elapsed_seconds': time.monotonic() - started,
            'fold_timings': fold_reports, 'validation_or_leaderboard_gain_claimed': False}
        return output
