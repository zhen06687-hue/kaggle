"""Fold-audited FormulaNet training and observed-only formula recall evaluation.

Formula candidates are generated before supervised labels are matched. Neither
training nor validation injects a true formula into the candidate universe.
Budget, feature and mass failures remain explicit and count as validation misses.
Formal training requires CUDA BF16; CPU is supported for feature preparation,
checkpoint inference and small unit tests of the optimizer step only.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import time
import zlib

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from src.chemistry.adducts import precursor_error_ppm
from src.chemistry.mass_triangulation import triangulate_mass
from src.data.spectra import clean_spectrum
from src.models.formula_net import (
    ELEMENTS, EnumerationBudgetExceeded, FormulaNet, enumerate_formulas,
    formula_counts, formula_feature_vector,
)
from src.pipeline.stage2 import OBSERVED_COLUMNS, observed_spectra
from src.pipeline.stage3 import (ObservedSpectrumStore, audit_fold_training,
                                 metadata_features, write_json)
from src.utils.artifacts import sha256_file

FORMULA_PIPELINE_VERSION = 'casmi26-formula-training-v1'


@dataclass
class FormulaTrainingConfig:
    preparation_workers: int = 1
    steps: int = 10000
    batch_size: int = 16
    learning_rate: float = 2e-4
    max_spectra: int = 16
    top_peaks: int = 256
    timstof_weight: float = 5.
    seed: int = 42
    d_model: int = 512
    spectrum_layers: int = 6
    aggregation_layers: int = 2
    embedding_dim: int = 256
    heads: int = 8
    ppm: float = 15.
    max_isotope_offset: int = 2
    max_hypotheses: int = 8
    max_states: int = 2_000_000
    max_candidates: int = 50_000
    max_counts: dict[str, int] | None = None
    bounds_from_training: bool = False
    training_bound_margin: int = 2
    explain_top_peaks: int = 10
    max_fragment_states: int = 100_000
    fragment_ppm: float = 15.
    fragment_explanation: bool = True
    smoke_seconds: float | None = None
    smoke_molecules: int = 32

    def validate(self):
        if (not 1 <= self.preparation_workers <= 64 or self.steps < 1 or self.batch_size < 1 or not 1 <= self.max_spectra <= 16
                or self.top_peaks < 1 or self.max_states < 1 or self.max_candidates < 1
                or self.learning_rate <= 0 or not math.isfinite(self.learning_rate)
                or self.timstof_weight <= 0 or self.training_bound_margin < 0
                or self.explain_top_peaks < 1 or self.max_fragment_states < 1
                or not 0 < self.ppm < 10000 or not 0 < self.fragment_ppm < 10000):
            raise ValueError('Invalid formula training/search configuration')
        if self.max_counts is not None:
            if set(self.max_counts) - set(ELEMENTS) or any(type(v) is not int or v < 0 for v in self.max_counts.values()):
                raise ValueError('Formula chemistry bounds must be supported nonnegative integer counts')
        if self.bounds_from_training and self.max_counts is not None:
            raise ValueError('Choose explicit bounds or training-derived bounds, not both')
        if self.smoke_seconds is not None and not 0 < self.smoke_seconds <= 120:
            raise ValueError('Formula smoke duration must be in (0,120] seconds')
        if self.smoke_molecules < 1:
            raise ValueError('Formula smoke molecule limit must be positive')


def derive_training_bounds(molecules, margin=2):
    """Use audited training formulas only; unseen validation elements may miss."""
    if not molecules or type(margin) is not int or margin < 0:
        raise ValueError('Need training molecules and a nonnegative bound margin')
    supported = []
    for molecule in molecules:
        try:
            supported.append(formula_counts(molecule.formula))
        except ValueError:
            continue
    if not supported:
        raise ValueError('No supported training formulas for deriving chemistry bounds')
    maxima = np.max(np.asarray(supported, dtype=np.int64), axis=0)
    return {element: int(count) + margin for element, count in zip(ELEMENTS, maxima)}


@dataclass
class FormulaUniverse:
    status: str
    candidates: list
    features: np.ndarray
    diagnostics: dict


def _failure(status, diagnostics, message=None):
    if message:
        diagnostics['error'] = message
    return FormulaUniverse(status, [], np.empty((0, 16), dtype=np.float32), diagnostics)


def generate_formula_universe(spectra, config=None):
    """Generate and featurize formulas using only whitelisted observations.

    Every retained isotope/multi-adduct mass hypothesis is searched. A truncated
    mass-hypothesis list or any incomplete DP/fragment search invalidates the
    universe, rather than making a partial candidate set look exhaustive.
    """
    cfg = config or FormulaTrainingConfig()
    cfg.validate()
    rows = observed_spectra(spectra)
    diagnostics = {'formula_pipeline_version': FORMULA_PIPELINE_VERSION,
                   'bounds_source': 'explicit_or_audited_training' if cfg.max_counts is not None else 'mass_limited_all_elements',
                   'max_counts': cfg.max_counts, 'fragment_explanation_enabled': cfg.fragment_explanation}
    try:
        mass = triangulate_mass(rows, ppm_tolerance=cfg.ppm,
                                max_isotope_offset=cfg.max_isotope_offset,
                                max_hypotheses=cfg.max_hypotheses)
    except (TypeError, ValueError) as exc:
        return _failure('mass_failure', diagnostics, str(exc))
    diagnostics['mass'] = mass
    if not mass['mass_hypotheses']:
        return _failure('mass_failure', diagnostics)
    if mass['hypotheses_truncated']:
        return _failure('mass_hypotheses_truncated', diagnostics)
    unique = {}
    try:
        for hypothesis in mass['mass_hypotheses']:
            center = hypothesis['neutral_mass']
            # Rounding envelopes can be wider than15ppm at small mass. Their
            # width is derived solely from observed precursor precision.
            width = max(cfg.ppm, hypothesis['ppm_window'])
            for candidate in enumerate_formulas(center, width, cfg.max_counts,
                                                cfg.max_states, cfg.max_candidates):
                previous = unique.get(candidate.counts)
                if previous is None or abs(candidate.ppm_error(center)) < previous[2]:
                    unique[candidate.counts] = (candidate, center, abs(candidate.ppm_error(center)))
                if len(unique) > cfg.max_candidates:
                    raise EnumerationBudgetExceeded('Combined mass hypotheses exceed formula candidate budget')
    except EnumerationBudgetExceeded as exc:
        return _failure('enumeration_budget_exceeded', diagnostics, str(exc))
    except ValueError as exc:
        return _failure('enumeration_failure', diagnostics, str(exc))
    if not unique:
        return _failure('no_formula_candidates', diagnostics)
    ordered = sorted(unique.values(), key=lambda row: (row[2], row[0].formula))
    features = []
    try:
        if cfg.fragment_explanation:
            from src.models.formula_features import observed_formula_features_batch
            features, feature_diagnostics = observed_formula_features_batch(
                [item[0] for item in ordered], [item[1] for item in ordered], rows,
                explain_top_peaks=cfg.explain_top_peaks, fragment_ppm=cfg.fragment_ppm,
                max_fragment_states=cfg.max_fragment_states)
            diagnostics['fragment_features'] = feature_diagnostics
        else:
            for candidate, center, _ in ordered:
                ppm_errors = []
                for row in rows:
                    try:
                        ppm_errors.append(precursor_error_ppm(row.get('precursor_mz'), candidate.exact_mass, row.get('adduct')))
                    except (TypeError, ValueError):
                        continue
                features.append(formula_feature_vector(candidate, center, ppm_errors=ppm_errors))
    except EnumerationBudgetExceeded as exc:
        return _failure('fragment_budget_exceeded', diagnostics, str(exc))
    except (TypeError, ValueError) as exc:
        return _failure('formula_feature_failure', diagnostics, str(exc))
    diagnostics['candidate_count'] = len(ordered)
    return FormulaUniverse('ok', [row[0] for row in ordered],
                           np.asarray(features, dtype=np.float32), diagnostics)


def collate_observed_formula_spectra(groups, *, top_peaks=256, device=None):
    """Tensorize only observed peaks, precursor and acquisition metadata."""
    import torch
    cleaned = []
    for group in groups:
        output = []
        for row in observed_spectra(group):
            spectrum = clean_spectrum(row.get('ms2_mzs'), row.get('ms2_normalized_intensities'),
                                      row.get('precursor_mz'), top_k=top_peaks)
            if len(spectrum.mzs):
                output.append((spectrum, row))
        if not output:
            raise ValueError('No nonempty observed spectra for formula inference')
        cleaned.append(output)
    if not cleaned:
        raise ValueError('At least one molecule is required')
    b, s = len(cleaned), max(map(len, cleaned))
    p = max(len(value.mzs) for group in cleaned for value, _ in group)
    arrays = {'mz': np.zeros((b, s, p), dtype='<f4'), 'intensity': np.zeros((b, s, p), dtype='<f4'),
              'peak_mask': np.zeros((b, s, p), dtype=bool), 'precursor_mz': np.zeros((b, s), dtype='<f4'),
              'metadata': np.zeros((b, s, 8), dtype='<f4'), 'spectrum_mask': np.zeros((b, s), dtype=bool)}
    for i, group in enumerate(cleaned):
        for j, (spectrum, row) in enumerate(group):
            n = len(spectrum.mzs)
            arrays['mz'][i, j, :n], arrays['intensity'][i, j, :n] = spectrum.mzs, spectrum.intensities
            arrays['peak_mask'][i, j, :n] = True
            arrays['precursor_mz'][i, j] = row['precursor_mz']
            arrays['metadata'][i, j] = metadata_features(row)
            arrays['spectrum_mask'][i, j] = True
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


class ObservedPrecursorTable:
    """Compact Arrow projection; never materialize raw training labels or peaks."""
    COLUMNS = ('precursor_mz', 'adduct', 'ionization_mode', 'base_peak_intensity')

    def __init__(self, raw_train):
        self.raw_train = Path(raw_train)
        columns = [name for name in self.COLUMNS if name in pq.read_schema(raw_train).names]
        if {'precursor_mz', 'adduct', 'ionization_mode'} - set(columns):
            raise ValueError('Observed precursor metadata is incomplete')
        self.table = pq.read_table(raw_train, columns=columns)

    def records(self, row_ids, store):
        if any(type(row) is not int or not 0 <= row < len(self.table) for row in row_ids):
            raise ValueError('Precursor row ID out of range')
        rows = self.table.take(pa.array(row_ids, type=pa.int64())).to_pylist()
        for row_id, row in zip(row_ids, rows):
            spectrum = store.spectrum(row_id)
            row['ms2_mzs'], row['ms2_normalized_intensities'] = spectrum['mz'], spectrum['intensity']
        return rows


def audit_formula_training(metadata, fold_dir, additional_excluded_fold_dirs=(), *, identity_cache_path=None):
    """Intersect independently audited train indices for honest nested OOF."""
    directories = [Path(fold_dir)] + [Path(path) for path in additional_excluded_fold_dirs]
    if len(set(map(str, directories))) != len(directories):
        raise ValueError('Duplicate excluded fold directory')
    audited, reports, excluded = [], [], []
    for directory in directories:
        match = __import__('re').fullmatch(r'fold_([0-4])', directory.name)
        if match is None:
            raise ValueError('Audited fold directories must be named fold_0..fold_4')
        excluded.append(int(match.group(1)))
        molecules, audit = audit_fold_training(metadata, directory,
            **({'identity_cache_path': identity_cache_path} if identity_cache_path is not None else {}))
        audited.append(molecules)
        reports.append(audit)
    common_rows = set(row for molecule in audited[0] for row in molecule.row_ids)
    for molecules in audited[1:]:
        common_rows.intersection_update(row for molecule in molecules for row in molecule.row_ids)
    selected = []
    for molecule in audited[0]:
        rows = [row for row in molecule.row_ids if row in common_rows]
        if rows:
            selected.append(replace(molecule, row_ids=rows,
                                    domain_row_ids=[row for row in molecule.domain_row_ids if row in common_rows],
                                    natural_row_ids=[row for row in molecule.natural_row_ids if row in common_rows]))
    if not selected:
        raise ValueError('No training molecules remain after fold isolation')
    return selected, {'fold_audits': reports, 'excluded_training_folds': sorted(excluded),
                      'training_molecules': len(selected), 'training_spectra': len(common_rows),
                      'training_row_ids_sha256': hashlib.sha256(np.asarray(sorted(common_rows), dtype='<i8').tobytes()).hexdigest()}


def _model(cfg):
    return FormulaNet(embedding_dim=cfg.embedding_dim, d_model=cfg.d_model,
                      num_layers=cfg.spectrum_layers, aggregation_layers=cfg.aggregation_layers,
                      heads=cfg.heads)


def _config_key(config, audit, raw_sha):
    payload = {'version': FORMULA_PIPELINE_VERSION, 'config': asdict(config), 'audit': audit,
               'raw_sha256': raw_sha}
    semantic_payload = {**payload, 'config': dict(payload['config'])}
    semantic_payload['config'].pop('preparation_workers', None)
    return payload, hashlib.sha256(json.dumps(semantic_payload, sort_keys=True).encode()).hexdigest()


def _prepare_formula_cache_row(molecule, store, precursors, cfg):
    counts = Counter()
    rng = random.Random(cfg.seed ^ int.from_bytes(hashlib.sha256(molecule.key.encode()).digest()[:8], 'little'))
    rows = sorted(rng.sample(molecule.row_ids, min(cfg.max_spectra, len(molecule.row_ids))))
    observed = precursors.records(rows, store)
    universe = generate_formula_universe(observed, cfg)
    counts['generation_' + universe.status] += 1
    try:
        target_counts = formula_counts(molecule.formula)
    except ValueError:
        target_counts = None
    target = next((i for i, candidate in enumerate(universe.candidates) if candidate.counts == target_counts), -1)
    status = universe.status if target_counts is not None else 'unsupported_training_formula'
    if status == 'ok' and target < 0:
        status = 'training_truth_outside_universe'
    counts[status] += 1
    counts['training_truth_covered'] += target >= 0 and status == 'ok'
    counts['training_truth_not_covered'] += target < 0
    weight = cfg.timstof_weight if set(rows).intersection(molecule.domain_row_ids) else 1.
    cache_row = (molecule.key, json.dumps(rows), json.dumps([c.formula for c in universe.candidates]),
                 zlib.compress(universe.features.tobytes()), target, weight, status,
                 json.dumps(universe.diagnostics, allow_nan=False))
    return cache_row, counts


_FORMULA_WORKER_CONTEXT = None


def _initialize_formula_worker(store_dir, raw_train, config):
    import torch
    global _FORMULA_WORKER_CONTEXT
    torch.set_num_threads(1)
    _FORMULA_WORKER_CONTEXT = (ObservedSpectrumStore(store_dir), ObservedPrecursorTable(raw_train), config)


def _prepare_formula_worker(molecule):
    return _prepare_formula_cache_row(molecule, *_FORMULA_WORKER_CONTEXT)


def _prepared_formula_examples(molecules, store, precursors, config):
    if config.preparation_workers == 1:
        for molecule in molecules:
            yield _prepare_formula_cache_row(molecule, store, precursors, config)
        return
    # A bounded task queue avoids retaining hundreds of thousands of Futures.
    with ProcessPoolExecutor(max_workers=config.preparation_workers,
            mp_context=mp.get_context('spawn'), initializer=_initialize_formula_worker,
            initargs=(str(store.root), str(precursors.raw_train), config)) as executor:
        pending = deque()
        for molecule in molecules:
            pending.append(executor.submit(_prepare_formula_worker, molecule))
            if len(pending) >= 2 * config.preparation_workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def prepare_formula_training_cache(molecules, store, precursors, output, config, audit):
    """Persist bounded-memory examples; failed/absent true formulas are recorded.

    Labels are matched only after independent candidate generation. No candidate
    injection is performed even for training examples with missing true formula.
    """
    cfg = config
    cfg.validate()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_sha = sha256_file(precursors.raw_train)
    if store.manifest['raw_sha256'] != raw_sha:
        raise ValueError('Formula cache/precursor raw provenance mismatch')
    payload, cache_key = _config_key(cfg, audit, raw_sha)
    path, manifest_path = output / 'formula_examples.sqlite', output / 'formula_examples_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['cache_key'] != cache_key or sha256_file(path) != manifest['sqlite_sha256']:
            raise ValueError('Formula example cache provenance/hash differs')
        return manifest
    connection = sqlite3.connect(path)
    counts = Counter()
    try:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('PRAGMA synchronous=NORMAL')
        connection.execute('PRAGMA cache_size=-32768')
        connection.execute('DROP TABLE IF EXISTS examples')
        connection.execute('CREATE TABLE examples(key TEXT PRIMARY KEY, row_ids TEXT, formula_keys TEXT, features BLOB, target INTEGER, weight REAL, status TEXT, diagnostics TEXT)')
        selected = molecules[:cfg.smoke_molecules] if cfg.smoke_seconds is not None else molecules
        for position, (cache_row, example_counts) in enumerate(_prepared_formula_examples(selected, store, precursors, cfg)):
            connection.execute('INSERT INTO examples VALUES(?,?,?,?,?,?,?,?)', cache_row)
            counts.update(example_counts)
            if position % 256 == 255:
                connection.commit()
                write_json(output / 'formula_preparation_progress.json',
                           {'examples_processed': position + 1, 'examples_total': len(selected),
                            'counts': dict(counts), 'complete': False})
        connection.commit()
        connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        connection.close()
    manifest = {'version': FORMULA_PIPELINE_VERSION, 'cache_key': cache_key, 'provenance': payload,
                'sqlite_sha256': sha256_file(path), 'counts': dict(counts),
                'development_smoke_limit': cfg.smoke_molecules if cfg.smoke_seconds is not None else None}
    write_json(output / 'formula_preparation_progress.json',
               {'examples_processed': len(selected), 'examples_total': len(selected),
                'counts': dict(counts), 'complete': True})
    write_json(manifest_path, manifest)
    return manifest


def _batch_features(rows, device):
    import torch
    size = max(len(json.loads(row[2])) for row in rows)
    features = np.zeros((len(rows), size, 16), dtype=np.float32)
    mask = np.zeros((len(rows), size), dtype=bool)
    for i, row in enumerate(rows):
        count = len(json.loads(row[2]))
        features[i, :count] = np.frombuffer(zlib.decompress(row[3]), dtype=np.float32).reshape(count, 16)
        mask[i, :count] = True
    return (torch.as_tensor(features, device=device), torch.as_tensor(mask, device=device),
            torch.tensor([row[4] for row in rows], dtype=torch.long, device=device))


def formula_optimization_step(model, optimizer, inputs, features, candidate_mask, targets,
                              *, bf16=False):
    """One actual optimizer step; CPU mode exists only for integration tests."""
    import torch
    import torch.nn.functional as F
    from contextlib import nullcontext
    device = features.device.type
    if bf16 and device != 'cuda':
        raise ValueError('BF16 formula training is restricted to the selected CUDA GPU')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
        logits = model(**inputs, formula_features=features, candidate_mask=candidate_mask)
        loss = F.cross_entropy(logits.float(), targets)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite formula training loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def bind_formula_training_audit(molecules, audit, metadata, fold_dir, output, *, store):
    """Publish actual supervised row manifest and immutable weight binding."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = dict(audit)
    if len(audit['excluded_training_folds']) == 1:
        actual_indices = Path(fold_dir) / 'train_indices.parquet'
    else:
        actual_indices = output / 'formula_train_indices.parquet'
        pl.DataFrame({'row_id': sorted(row for molecule in molecules for row in molecule.row_ids)}).write_parquet(actual_indices)
    audit.update({'train_indices_sha256': sha256_file(actual_indices),
                  'metadata_sha256': sha256_file(metadata), 'train_spectra': audit['training_spectra'],
                  'official_identity_overlap': 0, 'legacy_identity_overlap': 0, 'exact_spectrum_overlap': 0})
    audit_path = output / 'formula_training_audit.json'
    write_json(audit_path, audit)
    training_provenance = {'training_audit_sha256': sha256_file(audit_path),
                           'train_indices_sha256': audit['train_indices_sha256'],
                           'metadata_sha256': audit['metadata_sha256'],
                           'excluded_training_folds': audit['excluded_training_folds'],
                           'raw_train_sha256': store.manifest['raw_sha256'],
                           'observed_cache_manifest_sha256': sha256_file(store.root / 'manifest.json')}
    return audit, training_provenance


def train_formula_fold(raw_train, metadata, fold_dir, store_dir, output, config=None,
                       *, additional_excluded_fold_dirs=(), identity_cache_path=None):
    """Execute real audited BF16 supervised formula training on remote CUDA."""
    import torch
    cfg = config or FormulaTrainingConfig()
    cfg.validate()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Formal FormulaNet training requires the selected AutoDL CUDA BF16 GPU')
    molecules, audit = audit_formula_training(metadata, fold_dir, additional_excluded_fold_dirs,
                                               identity_cache_path=identity_cache_path)
    if cfg.bounds_from_training:
        cfg = replace(cfg, max_counts=derive_training_bounds(molecules, cfg.training_bound_margin), bounds_from_training=False)
        audit['formula_bound_source'] = 'audited_training_maxima_plus_configured_margin'
    else:
        audit['formula_bound_source'] = 'explicit_config' if cfg.max_counts is not None else 'mass_limited_all_elements'
    store = ObservedSpectrumStore(store_dir, verify_hashes=True)
    if store.manifest['raw_sha256'] != sha256_file(raw_train):
        raise ValueError('Spectrum cache and formula raw-train provenance differ')
    precursors = ObservedPrecursorTable(raw_train)
    if len(precursors.table) != store.manifest['rows']:
        raise ValueError('Observed precursor sidecar/cache row counts differ')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit, training_provenance = bind_formula_training_audit(molecules, audit, metadata, fold_dir, output, store=store)
    cache = prepare_formula_training_cache(molecules, store, precursors, output / 'examples', cfg, audit)
    connection = sqlite3.connect(output / 'examples/formula_examples.sqlite')
    try:
        pool = connection.execute("SELECT key,weight FROM examples WHERE status='ok' AND target>=0").fetchall()
        if not pool:
            raise ValueError('No training truth formulas are covered by complete independent candidate universes')
        pool_keys = [row[0] for row in pool]
        pool_cumulative_weights = np.cumsum([row[1] for row in pool], dtype=np.float64).tolist()
        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        model = _model(cfg).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        start, history, steps = time.monotonic(), [], 0
        for step in range(cfg.steps):
            if cfg.smoke_seconds is not None and time.monotonic() - start >= cfg.smoke_seconds:
                break
            keys = rng.choices(pool_keys, cum_weights=pool_cumulative_weights, k=cfg.batch_size)
            rows = [connection.execute('SELECT * FROM examples WHERE key=?', (key,)).fetchone() for key in keys]
            # Candidate features and spectrum tensors use the same fixed set of
            #1..16 observed acquisitions from the audited training molecule.
            groups = [json.loads(row[1]) for row in rows]
            inputs = store.collate(groups, device='cuda')
            features, mask, targets = _batch_features(rows, 'cuda')
            loss = formula_optimization_step(model, optimizer, inputs, features, mask, targets, bf16=True)
            steps += 1
            if step % 20 == 0:
                history.append({'step': step, 'loss': loss})
        torch.cuda.synchronize()
        completed = cfg.smoke_seconds is None and steps == cfg.steps
        checkpoint = output / ('formula_weights.pt' if completed else 'formula_smoke_weights.pt')
        provenance = {'version': FORMULA_PIPELINE_VERSION, 'config': asdict(cfg), 'audit': audit,
                      'formula_examples_manifest_sha256': sha256_file(output / 'examples/formula_examples_manifest.json'),
                      'fold': int(Path(fold_dir).name.rsplit('_', 1)[1]),
                      'excluded_training_folds': audit['excluded_training_folds'],
                      'training_provenance': training_provenance,
                      'formal_training_completed': completed, 'optimizer_steps': steps, 'precision': 'bf16'}
        torch.save({'formula': model.state_dict(), **provenance}, checkpoint)
        report = {**provenance, 'kind': 'formula_training' if completed else 'formula_gpu_smoke',
                  'formula_model_trained': steps > 0, 'full_five_fold_cv_completed': False,
                  'gpu_name': torch.cuda.get_device_name(), 'elapsed_seconds': time.monotonic() - start,
                  'history': history, 'training_candidate_coverage': cache['counts'],
                  'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256_file(checkpoint)}
        write_json(output / 'formula_training_report.json', report)
        return report
    finally:
        connection.close()


class FormulaPredictor:
    def __init__(self, model, config, *, device='cpu', provenance=None):
        self.model = model.to(device).eval().float()
        self.config, self.device, self.provenance = config, device, provenance or {}

    @classmethod
    def from_checkpoint(cls, path, *, device='cuda', require_formal=True, provenance=None):
        import torch
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('version') != FORMULA_PIPELINE_VERSION:
            raise ValueError('Unsupported formula checkpoint provenance')
        if require_formal and (payload.get('formal_training_completed') is not True
                               or payload.get('optimizer_steps', 0) < 1):
            raise ValueError('Smoke or untrained formula checkpoints cannot be reported as formal CV')
        binding = payload.get('training_provenance')
        if not isinstance(binding, dict) or any(not binding.get(key) for key in
                ('training_audit_sha256', 'train_indices_sha256', 'metadata_sha256', 'excluded_training_folds',
                 'raw_train_sha256', 'observed_cache_manifest_sha256')):
            raise ValueError('Formula checkpoint lacks a binding to its actual training audit')
        if set(binding['excluded_training_folds']) != set(payload.get('excluded_training_folds', [])):
            raise ValueError('Formula checkpoint held-out fold bindings disagree')
        if provenance is not None:
            if provenance.get('checkpoint_sha256') != sha256_file(path):
                raise ValueError('Formula checkpoint bytes differ from verified provenance')
            for key in ('training_audit_sha256', 'train_indices_sha256', 'metadata_sha256',
                        'raw_train_sha256', 'observed_cache_manifest_sha256', 'excluded_training_folds'):
                expected, actual = binding[key], provenance.get(key)
                matches = (set(expected) == set(actual or [])) if key == 'excluded_training_folds' else (expected == actual)
                if not matches:
                    raise ValueError('Formula checkpoint training provenance mismatch: ' + key)
            if provenance.get('metadata_sha256', binding['metadata_sha256']) != binding['metadata_sha256']:
                raise ValueError('Formula checkpoint metadata provenance mismatch')
        cfg = FormulaTrainingConfig(**payload['config'])
        cfg.validate()
        model = _model(cfg)
        model.load_state_dict(payload['formula'], strict=True)
        model_provenance = {key: value for key, value in payload.items() if key != 'formula'}
        model_provenance.update(provenance or {})
        model_provenance['checkpoint_sha256'] = sha256_file(path)
        return cls(model, cfg, device=device, provenance=model_provenance)

    def predict(self, spectra):
        import torch
        universe = generate_formula_universe(spectra, self.config)
        if universe.status != 'ok':
            return {'status': universe.status, 'probabilities': {}, 'candidate_count': 0,
                    'diagnostics': universe.diagnostics}
        try:
            inputs = collate_observed_formula_spectra([spectra], top_peaks=self.config.top_peaks, device=self.device)
        except (TypeError, ValueError) as exc:
            return {'status': 'spectrum_feature_failure', 'probabilities': {}, 'candidate_count': len(universe.candidates),
                    'diagnostics': {**universe.diagnostics, 'error': str(exc)}}
        with torch.no_grad():
            features = torch.as_tensor(universe.features[None], device=self.device)
            logits = self.model(**inputs, formula_features=features).float()[0]
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite formula inference logits')
            probabilities = logits.softmax(dim=-1).cpu().tolist()
        return {'status': 'ok', 'probabilities': {candidate.formula: probability for candidate, probability
                                               in zip(universe.candidates, probabilities)},
                'candidate_count': len(universe.candidates), 'diagnostics': universe.diagnostics}


def score_formula_candidates(predictor, spectra, formulas):
    """Lookup only after independent prediction; catalog formulas are not inputs."""
    prediction = predictor.predict(spectra)
    if prediction['status'] != 'ok':
        raise RuntimeError('Formula prediction incomplete: ' + prediction['status'])
    by_counts = {formula_counts(formula): probability for formula, probability in prediction['probabilities'].items()}
    return np.asarray([by_counts.get(formula_counts(formula), 0.) for formula in formulas], dtype=np.float32)


def load_fold_formula_queries(raw_train, fold_dir, *, batch_size=512):
    indices = pl.read_parquet(Path(fold_dir) / 'query_indices.parquet')
    if {'row_id', 'molecule_id'} - set(indices.columns):
        raise ValueError('Query indices need observed molecule grouping and row_id')
    ids = indices['row_id'].to_list()
    if len(set(ids)) != len(ids) or any(type(row) is not int or row < 0 for row in ids):
        raise ValueError('Query row IDs must be unique nonnegative integers')
    row_to_molecule = {row['row_id']: str(row['molecule_id']) for row in indices.to_dicts()}
    columns = [name for name in OBSERVED_COLUMNS if name in pq.read_schema(raw_train).names]
    queries, seen, offset = {}, set(), 0
    for batch in pq.ParquetFile(raw_train).iter_batches(columns=columns, batch_size=batch_size):
        chosen = [i for i in range(batch.num_rows) if offset + i in row_to_molecule]
        if chosen:
            for i, row in zip(chosen, batch.take(pa.array(chosen, type=pa.int64())).to_pylist()):
                row_id = offset + i
                molecule = row_to_molecule[row_id]
                row['molecule_id'] = molecule
                queries.setdefault(molecule, []).append(row)
                seen.add(row_id)
        offset += batch.num_rows
    if seen != set(ids):
        raise ValueError('Fold query rows are absent from raw train')
    return queries


def summarize_formula_recall(details):
    count = len(details)
    return {'molecules': count, **{f'top_{k}': sum(row['rank'] is not None and row['rank'] <= k
                                                    for row in details) / count if count else None
                                   for k in (1, 5, 10)},
            'status_counts': dict(Counter(row['status'] for row in details)),
            'candidate_coverage': sum(row['rank'] is not None for row in details) / count if count else None}


def evaluate_formula_fold(predictor, queries, truth_rows, *, fold, expected_molecules=None):
    """Evaluate every held-out molecule; truth is read only after prediction."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    if fold not in predictor.provenance.get('excluded_training_folds', []):
        raise ValueError('Formula checkpoint was not trained with this validation fold excluded')
    identifiers = [str(row['molecule_id']) for row in truth_rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Duplicate formula validation molecule')
    if set(queries) - set(identifiers):
        raise ValueError('Unknown observed formula query molecule')
    if expected_molecules is not None and len(identifiers) != expected_molecules:
        raise ValueError('Incomplete formula validation molecule count')
    details = []
    for truth in truth_rows:
        molecule_id = str(truth['molecule_id'])
        # Prediction receives observations only. No truth mass/formula/SMILES is
        # passed into enumeration, featurization, or neural inference.
        prediction = predictor.predict(queries.get(molecule_id, []))
        smiles = truth.get('normalized_smiles') or truth.get('canonical_smiles')
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if molecule is None:
            raise ValueError('Invalid formula validation truth structure')
        true_formula = rdMolDescriptors.CalcMolFormula(molecule)
        try:
            true_counts = formula_counts(true_formula)
        except ValueError:
            true_counts = None
        ordered = (sorted(prediction['probabilities'].items(), key=lambda row: (-row[1], row[0]))
                   if prediction['status'] == 'ok' else [])
        rank = next((i for i, (formula, _) in enumerate(ordered, 1)
                     if formula_counts(formula) == true_counts), None)
        details.append({'fold': fold, 'molecule_id': molecule_id, 'truth_formula': true_formula,
                        'rank': rank, 'status': prediction['status'] if true_counts is not None else 'unsupported_truth_formula',
                        'candidate_count': prediction['candidate_count'], 'top10': ordered[:10]})
    return {'version': FORMULA_PIPELINE_VERSION, 'fold': fold, 'metrics': summarize_formula_recall(details),
            'checkpoint_provenance': predictor.provenance, 'details': details,
            'formal_formula_checkpoint_verified': (predictor.provenance.get('formal_training_completed') is True
                and predictor.provenance.get('optimizer_steps', 0) > 0
                and isinstance(predictor.provenance.get('training_provenance'), dict)),
            'enumeration_failures_counted_as_misses': True, 'truth_candidate_injection': False}


def summarize_five_fold_formula(reports, *, expected_molecules=1250):
    if len(reports) != 5 or {report['fold'] for report in reports} != set(range(5)):
        raise ValueError('Exactly one report for each of five formula folds is required')
    for report in reports:
        provenance = report.get('checkpoint_provenance', {})
        if (report.get('formal_formula_checkpoint_verified') is not True
                or provenance.get('formal_training_completed') is not True
                or provenance.get('optimizer_steps', 0) < 1
                or report['fold'] not in provenance.get('excluded_training_folds', [])
                or report.get('truth_candidate_injection') is not False
                or report.get('enumeration_failures_counted_as_misses') is not True):
            raise ValueError('Five-fold formula recall requires five verified formal checkpoints')
    details = [row for report in reports for row in report['details']]
    markers = [(row['fold'], row['molecule_id']) for row in details]
    if len(set(markers)) != len(markers) or len(details) != expected_molecules:
        raise ValueError('Incomplete or duplicated five-fold formula OOF molecules')
    return {'version': FORMULA_PIPELINE_VERSION, 'full_five_fold_formula_cv_completed': True,
            'metrics': summarize_formula_recall(details),
            'per_fold': {str(report['fold']): report['metrics'] for report in reports},
            'enumeration_failures_counted_as_misses': True, 'truth_candidate_injection': False}
