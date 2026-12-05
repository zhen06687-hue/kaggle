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
    ELEMENTS, EnumerationBudgetExceeded, FormulaCandidate, FormulaNet, enumerate_formulas,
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
    checkpoint_interval: int = 100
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
        if (not 1 <= self.preparation_workers <= 64 or self.checkpoint_interval < 1 or self.steps < 1 or self.batch_size < 1 or not 1 <= self.max_spectra <= 16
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


_UNIVERSE_CACHE_VERSION = 'casmi26-observed-only-formula-universes-v2-zlib-candidates'
_GENERATION_CONFIG_FIELDS = ('ppm', 'max_isotope_offset', 'max_hypotheses', 'max_states',
    'max_candidates', 'max_counts', 'explain_top_peaks', 'max_fragment_states',
    'fragment_ppm', 'fragment_explanation', 'top_peaks')


def _universe_cache_namespace(store, config):
    import rdkit
    import inspect
    from src.chemistry.official_identity import assert_rdkit_version
    assert_rdkit_version()
    code_root = Path(__file__).resolve().parents[1]
    payload = {'version': _UNIVERSE_CACHE_VERSION, 'rdkit_version': rdkit.__version__,
        'raw_train_sha256': store.manifest['raw_sha256'],
        'observed_cache_manifest_sha256': sha256_file(store.root / 'manifest.json'),
        'spectrum_cache_format': store.manifest['format'],
        'generation_config': {name: getattr(config, name) for name in _GENERATION_CONFIG_FIELDS},
        'source_sha256': {name: sha256_file(code_root / name) for name in (
            'models/formula_net.py', 'models/formula_enum_accel.py', 'models/formula_features.py', 'chemistry/mass_triangulation.py', 'chemistry/adducts.py')},
        'formula_pipeline_version': FORMULA_PIPELINE_VERSION,
        'generation_functions_sha256': hashlib.sha256((''.join(inspect.getsource(function)
            for function in (_failure, generate_formula_universe, FormulaTrainingConfig.validate, observed_spectra))
            + repr(OBSERVED_COLUMNS)).encode()).hexdigest()}
    text = json.dumps(payload, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest(), text


def _observed_formula_digest(rows):
    def plain(value):
        if isinstance(value, np.ndarray):
            return [plain(item) for item in value.tolist()]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    observed = [{name: plain(value) for name, value in row.items()}
                for row in observed_spectra(rows)]
    return hashlib.sha256(json.dumps(observed, sort_keys=True, allow_nan=False).encode()).hexdigest()


class _FormulaUniverseCache:
    """Concurrent immutable mechanical universes; no target labels enter this KV."""
    def __init__(self, directory, namespace, namespace_payload):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        self.connection = sqlite3.connect(directory / 'formula_universes.sqlite', timeout=60)
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=NORMAL')
        self.connection.execute('PRAGMA cache_size=-16384')
        self.connection.execute('CREATE TABLE IF NOT EXISTS namespaces(namespace TEXT PRIMARY KEY,payload TEXT)')
        self.connection.execute('CREATE TABLE IF NOT EXISTS universes(namespace TEXT,observed_digest TEXT,status TEXT,candidates BLOB,features BLOB,diagnostics TEXT,payload_sha256 TEXT,PRIMARY KEY(namespace,observed_digest)) WITHOUT ROWID')
        existing = self.connection.execute('SELECT payload FROM namespaces WHERE namespace=?', (namespace,)).fetchone()
        if existing is not None and existing[0] != namespace_payload:
            raise ValueError('Shared formula universe namespace provenance differs')
        self.connection.execute('INSERT OR IGNORE INTO namespaces VALUES(?,?)', (namespace, namespace_payload))
        self.connection.commit()

    @staticmethod
    def _digest(status, candidates, features, diagnostics):
        value = hashlib.sha256()
        for item in (status.encode(), candidates, features, diagnostics.encode()):
            value.update(len(item).to_bytes(8, 'little'))
            value.update(item)
        return value.hexdigest()

    def get_or_generate(self, rows, config):
        key = _observed_formula_digest(rows)
        row = self.connection.execute('SELECT status,candidates,features,diagnostics,payload_sha256 FROM universes WHERE namespace=? AND observed_digest=?',
                                      (self.namespace, key)).fetchone()
        if row is not None:
            status, candidate_blob, compressed, diagnostic_text, payload_sha = row
            if self._digest(status, candidate_blob, compressed, diagnostic_text) != payload_sha:
                raise ValueError('Shared formula universe cache record integrity mismatch')
            try:
                candidate_rows = json.loads(zlib.decompress(candidate_blob))
            except (zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError('Shared formula universe cache compressed candidate payload is invalid') from exc
            candidates = [FormulaCandidate(item['formula'], tuple(item['counts']), item['exact_mass'], item['rdbe'])
                          for item in candidate_rows]
            features = np.frombuffer(zlib.decompress(compressed), dtype='<f4').reshape(len(candidates), 16)
            return FormulaUniverse(status, candidates, features, json.loads(diagnostic_text)), True
        universe = generate_formula_universe(rows, config)
        candidate_text = json.dumps([asdict(candidate) for candidate in universe.candidates], sort_keys=True, allow_nan=False)
        candidate_blob = zlib.compress(candidate_text.encode())
        compressed = zlib.compress(np.asarray(universe.features, dtype='<f4').tobytes())
        diagnostic_text = json.dumps(universe.diagnostics, sort_keys=True, allow_nan=False)
        payload_sha = self._digest(universe.status, candidate_blob, compressed, diagnostic_text)
        self.connection.execute('INSERT OR IGNORE INTO universes VALUES(?,?,?,?,?,?,?)',
            (self.namespace, key, universe.status, candidate_blob, compressed, diagnostic_text, payload_sha))
        self.connection.commit()
        return universe, False

    def close(self):
        self.connection.close()


def _prepare_formula_cache_row(molecule, store, precursors, cfg, universe_cache=None):
    counts = Counter()
    rng = random.Random(cfg.seed ^ int.from_bytes(hashlib.sha256(molecule.key.encode()).digest()[:8], 'little'))
    rows = sorted(rng.sample(molecule.row_ids, min(cfg.max_spectra, len(molecule.row_ids))))
    observed = precursors.records(rows, store)
    if universe_cache is None:
        universe = generate_formula_universe(observed, cfg)
    else:
        universe, hit = universe_cache.get_or_generate(observed, cfg)
        counts['universe_cache_hit' if hit else 'universe_cache_miss'] += 1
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


def _initialize_formula_worker(store_dir, raw_train, config, universe_cache_path, namespace):
    import torch
    global _FORMULA_WORKER_CONTEXT
    torch.set_num_threads(1)
    universe_cache = _FormulaUniverseCache(universe_cache_path, *namespace) if universe_cache_path is not None else None
    _FORMULA_WORKER_CONTEXT = (ObservedSpectrumStore(store_dir), ObservedPrecursorTable(raw_train), config, universe_cache)


def _prepare_formula_worker(molecule):
    return _prepare_formula_cache_row(molecule, *_FORMULA_WORKER_CONTEXT)


def _prepared_formula_examples(molecules, store, precursors, config, universe_cache_path=None):
    namespace = _universe_cache_namespace(store, config) if universe_cache_path is not None else None
    if config.preparation_workers == 1:
        shared = _FormulaUniverseCache(universe_cache_path, *namespace) if universe_cache_path is not None else None
        try:
            for molecule in molecules:
                yield _prepare_formula_cache_row(molecule, store, precursors, config, shared)
        finally:
            if shared is not None:
                shared.close()
        return
    if universe_cache_path is not None:
        # Publish schema once before spawned workers open concurrent connections.
        _FormulaUniverseCache(universe_cache_path, *namespace).close()
    # A bounded task queue avoids retaining hundreds of thousands of Futures.
    with ProcessPoolExecutor(max_workers=config.preparation_workers,
            mp_context=mp.get_context('spawn'), initializer=_initialize_formula_worker,
            initargs=(str(store.root), str(precursors.raw_train), config,
                      str(universe_cache_path) if universe_cache_path is not None else None, namespace)) as executor:
        # Per-molecule sampling is deterministic; consume completion order to
        # avoid leaving workers idle behind one slow oldest future. SQL rows are
        # subsequently sampled with ORDER BY key, independent of insertion order.
        yield from _bounded_formula_completion_results(executor, _prepare_formula_worker, molecules,
                                                        2 * config.preparation_workers)


def _sqlite_artifact_bytes(path):
    """Current SQLite+WAL+SHM footprint, for monitoring rather than provenance."""
    path = Path(path)
    total = 0
    for artifact in (path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')):
        try:
            total += artifact.stat().st_size
        except FileNotFoundError:
            pass
    return total


def prepare_formula_training_cache(molecules, store, precursors, output, config, audit, *, universe_cache_path=None):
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
    preparation_started = time.monotonic()
    connection = sqlite3.connect(path)
    counts = Counter()
    try:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('PRAGMA synchronous=NORMAL')
        connection.execute('PRAGMA cache_size=-32768')
        connection.execute('DROP TABLE IF EXISTS examples')
        connection.execute('CREATE TABLE examples(key TEXT PRIMARY KEY, row_ids TEXT, formula_keys TEXT, features BLOB, target INTEGER, weight REAL, status TEXT, diagnostics TEXT)')
        selected = molecules[:cfg.smoke_molecules] if cfg.smoke_seconds is not None else molecules
        for position, (cache_row, example_counts) in enumerate(_prepared_formula_examples(selected, store, precursors, cfg, universe_cache_path)):
            connection.execute('INSERT INTO examples VALUES(?,?,?,?,?,?,?,?)', cache_row)
            counts.update(example_counts)
            if position % 256 == 255:
                connection.commit()
                elapsed = time.monotonic() - preparation_started
                write_json(output / 'formula_preparation_progress.json',
                           {'examples_processed': position + 1, 'examples_total': len(selected),
                            'counts': dict(counts), 'elapsed_seconds': elapsed,
                            'examples_per_second': (position + 1) / elapsed if elapsed else 0., 'complete': False})
            if (position + 1) % 1000 == 0:
                elapsed = time.monotonic() - preparation_started
                print(json.dumps({'event': 'formula_examples_preparing',
                    'examples_processed': position + 1, 'examples_total': len(selected),
                    'elapsed_seconds': elapsed, 'examples_per_second': (position + 1) / elapsed if elapsed else 0.,
                    'universe_cache_hits': counts['universe_cache_hit'],
                    'universe_cache_misses': counts['universe_cache_miss'], 'statuses': dict(counts),
                    'examples_sqlite_bytes': _sqlite_artifact_bytes(path),
                    'shared_universe_sqlite_bytes': (_sqlite_artifact_bytes(Path(universe_cache_path) / 'formula_universes.sqlite')
                                                       if universe_cache_path is not None else None)}), flush=True)
        connection.commit()
        connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        connection.close()
    manifest = {'version': FORMULA_PIPELINE_VERSION, 'cache_key': cache_key, 'provenance': payload,
                'sqlite_sha256': sha256_file(path), 'counts': dict(counts),
                'preparation_elapsed_seconds': time.monotonic() - preparation_started,
                'development_smoke_limit': cfg.smoke_molecules if cfg.smoke_seconds is not None else None,
                'shared_universe_cache': ({'namespace': _universe_cache_namespace(store, cfg)[0],
                                           'directory': str(universe_cache_path), 'contains_supervised_labels': False}
                                          if universe_cache_path is not None else None)}
    write_json(output / 'formula_preparation_progress.json',
               {'examples_processed': len(selected), 'examples_total': len(selected),
                'counts': dict(counts), 'elapsed_seconds': manifest['preparation_elapsed_seconds'], 'complete': True})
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
    production = audit.get('training_scope') == 'all_clean_release'
    if production:
        actual_indices = Path(audit['training_indices_path'])
    elif len(audit['excluded_training_folds']) == 1:
        actual_indices = Path(fold_dir) / 'train_indices.parquet'
    else:
        actual_indices = output / 'formula_train_indices.parquet'
        pl.DataFrame({'row_id': sorted(row for molecule in molecules for row in molecule.row_ids)}).write_parquet(actual_indices)
    audit.update({'train_indices_sha256': sha256_file(actual_indices),
                  'metadata_sha256': sha256_file(metadata), 'train_spectra': audit['training_spectra'],
                  'official_identity_overlap': 0, 'legacy_identity_overlap': 0, 'exact_spectrum_overlap': 0})
    audit_path = output / ('production_training_audit.json' if production else 'formula_training_audit.json')
    write_json(audit_path, audit)
    training_provenance = {'training_audit_sha256': sha256_file(audit_path),
                           'train_indices_sha256': audit['train_indices_sha256'],
                           'metadata_sha256': audit['metadata_sha256'],
                           'excluded_training_folds': audit['excluded_training_folds'],
                           'raw_train_sha256': store.manifest['raw_sha256'],
                           'observed_cache_manifest_sha256': sha256_file(store.root / 'manifest.json')}
    if production:
        training_provenance.update({key: audit[key] for key in
            ('purpose', 'training_scope', 'cv_selection_report_sha256')})
    return audit, training_provenance


def _save_formula_training_state(path, model, optimizer, config, binding, rng, steps, history):
    import torch
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    torch.save({'kind': 'formula_optimizer_resume', 'version': FORMULA_PIPELINE_VERSION,
        'formula': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'config': asdict(config), 'training_provenance': binding,
        'optimizer_steps': steps, 'history': history, 'python_rng_state': rng.getstate(),
        'torch_rng_state': torch.random.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}, temporary)
    temporary.replace(path)


def _restore_formula_training_state(path, model, optimizer, config, binding, rng):
    import torch
    path = Path(path)
    if not path.exists():
        return 0, []
    state = torch.load(path, map_location='cpu', weights_only=True)
    expected_config = asdict(config)
    stored_config = dict(state.get('config', {}))
    for runtime_option in ('preparation_workers', 'checkpoint_interval'):
        expected_config.pop(runtime_option, None)
        stored_config.pop(runtime_option, None)
    if (state.get('kind') != 'formula_optimizer_resume' or state.get('version') != FORMULA_PIPELINE_VERSION
            or stored_config != expected_config or state.get('training_provenance') != binding):
        raise ValueError('Formula optimizer resume provenance/configuration differs')
    steps = state.get('optimizer_steps')
    if type(steps) is not int or not 0 <= steps <= config.steps:
        raise ValueError('Invalid formula resume optimizer step')
    model.load_state_dict(state['formula'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    rng.setstate(state['python_rng_state'])
    torch.random.set_rng_state(state['torch_rng_state'])
    if state['cuda_rng_state']:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA formula resume state cannot continue without its GPU')
        torch.cuda.set_rng_state_all(state['cuda_rng_state'])
    return steps, state['history']


def _initialize_formula_spectrum(model, checkpoint_path, config, target_binding, *, metadata_path,
        raw_train_path, observed_cache_manifest_path, target_row_ids, cv_root=None,
        cv_selection_report_path=None):
    """Load a formally trained, independently audited, leakage-safe spectrum tower.

    A source may hold out additional CV folds, but may never have seen a target
    held-out fold. Production initialization requires a production source bound
    to the same locked CV selection. Candidate generation/cache never calls this.
    """
    import torch
    from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION
    from src.pipeline.stage3_evaluation import (validate_checkpoint_provenance,
                                               validate_release_checkpoint_provenance)
    checkpoint_path = Path(checkpoint_path)
    loaded_checkpoint_sha256 = sha256_file(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    source_config, bound = payload.get('config'), payload.get('training_provenance')
    if not isinstance(source_config, dict) or not isinstance(bound, dict) or 'spectrum' not in payload:
        raise ValueError('Spectrum initialization requires a final retriever checkpoint')
    if (source_config.get('smoke_seconds') is not None
            or payload.get('completed_phases') != ['pretrain', 'domain_finetune']
            or type(source_config.get('pretrain_steps')) is not int or source_config['pretrain_steps'] < 1
            or type(source_config.get('finetune_steps')) is not int or source_config['finetune_steps'] < 1
            or 'training_progress' in payload or 'optimizer' in payload):
        raise ValueError('Spectrum initialization refuses smoke or incomplete retriever training')
    if payload.get('graph_feature_schema') != GRAPH_FEATURE_SCHEMA_VERSION:
        raise ValueError('Spectrum initialization retriever graph schema differs')
    source_architecture = {'d_model': source_config.get('d_model', 512),
        'spectrum_layers': source_config.get('spectrum_layers', 6),
        'aggregation_layers': source_config.get('aggregation_layers', 2),
        'embedding_dim': source_config.get('embedding_dim', 256), 'heads': source_config.get('heads', 8)}
    target_architecture = {name: getattr(config, name) for name in source_architecture}
    if (source_architecture != target_architecture
            or source_architecture['aggregation_layers'] != 2
            or source_architecture['embedding_dim'] != 256 or source_architecture['heads'] != 8
            or source_config.get('metadata_dim', 8) != 8
            or source_config.get('fingerprint_dim', 4263) != 4263
            or source_config.get('n_frequencies', 32) != 32
            or source_config.get('dropout', .1) != .1):
        raise ValueError('Spectrum initialization architecture differs from FormulaNet')
    for name in ('metadata_sha256', 'raw_train_sha256', 'observed_cache_manifest_sha256'):
        if bound.get(name) != target_binding.get(name):
            raise ValueError('Spectrum initialization data/cache binding mismatch: ' + name)
    target_production = target_binding.get('purpose') == 'production_all_clean'
    source_production = bound.get('purpose') == 'production_all_clean'
    if source_production != target_production:
        raise ValueError('Spectrum initialization cannot mix CV and production supervision')
    source_folds, target_folds = bound.get('excluded_training_folds'), target_binding.get('excluded_training_folds')
    if (not isinstance(source_folds, list) or not isinstance(target_folds, list)
            or any(type(fold) is not int or fold not in range(5) for fold in source_folds + target_folds)
            or len(set(source_folds)) != len(source_folds) or len(set(target_folds)) != len(target_folds)):
        raise ValueError('Spectrum initialization requires explicit valid held-out fold sets')
    if source_production:
        if (bound.get('training_scope') != 'all_clean_release'
                or target_binding.get('training_scope') != 'all_clean_release'
                or source_folds or target_folds or cv_selection_report_path is None
                or bound.get('cv_selection_report_sha256') != target_binding.get('cv_selection_report_sha256')):
            raise ValueError('Spectrum initialization production selection/scope differs')
        audit_path = checkpoint_path.parent / 'production_training_audit.json'
        indices_path = checkpoint_path.parent / 'production_manifest/train_indices.parquet'
        verified = validate_release_checkpoint_provenance(checkpoint_path, audit_path,
            metadata_path=metadata_path, raw_train_path=raw_train_path,
            train_indices_path=indices_path, cv_selection_report_path=cv_selection_report_path,
            observed_cache_manifest_path=observed_cache_manifest_path)
    else:
        if (bound.get('purpose') is not None or bound.get('training_scope') is not None
                or target_binding.get('purpose') is not None or target_binding.get('training_scope') is not None
                or not target_folds or not set(source_folds).issuperset(target_folds) or cv_root is None):
            raise ValueError('Spectrum initialization source does not exclude every FormulaNet held-out fold')
        audit_path = checkpoint_path.parent / 'fold_training_audit.json'
        indices_path = (Path(cv_root) / f'fold_{source_folds[0]}' / 'train_indices.parquet'
                        if len(source_folds) == 1 else checkpoint_path.parent / 'training_manifest/train_indices.parquet')
        verified = validate_checkpoint_provenance(checkpoint_path, audit_path,
            cv_root=cv_root, excluded_folds=source_folds, metadata_path=metadata_path,
            raw_train_path=raw_train_path, train_indices_path=indices_path,
            observed_cache_manifest_path=observed_cache_manifest_path)
    if (verified['checkpoint_sha256'] != loaded_checkpoint_sha256
            or sha256_file(checkpoint_path) != loaded_checkpoint_sha256):
        raise ValueError('Spectrum initialization checkpoint changed during verification')
    source_rows = set(pl.read_parquet(indices_path, columns=['row_id'])['row_id'].to_list())
    target_rows = set(target_row_ids)
    if not source_rows or not source_rows.issubset(target_rows) or (source_production and source_rows != target_rows):
        raise ValueError('Spectrum initialization source supervised rows exceed FormulaNet audited rows')
    state = payload['spectrum']
    if not isinstance(state, dict) or any(not isinstance(value, torch.Tensor)
            or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Spectrum initialization contains invalid/nonfinite parameters')
    if not torch.equal(state.get('fourier.frequencies', torch.empty(0)),
                       model.spectrum_encoder.fourier.frequencies.detach().cpu()):
        raise ValueError('Spectrum initialization Fourier frequencies differ')
    try:
        model.spectrum_encoder.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError('Spectrum initialization parameter shapes do not match architecture') from exc
    return {**verified, 'source_architecture': source_architecture,
            'required_excluded_training_folds': sorted(target_folds),
            'source_excluded_training_folds': sorted(source_folds),
            'initialization_scope': 'production_all_clean' if source_production else
                'same_fold' if set(source_folds) == set(target_folds) else 'stricter_fold_exclusions'}


def train_formula_fold(raw_train, metadata, fold_dir, store_dir, output, config=None,
                       *, additional_excluded_fold_dirs=(), identity_cache_path=None,
                       production_all_clean=False, cv_selection_report_path=None, universe_cache_path=None, require_resume=False, init_spectrum_checkpoint=None):
    """Execute real audited BF16 supervised formula training on remote CUDA."""
    import torch
    cfg = config or FormulaTrainingConfig()
    cfg.validate()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Formal FormulaNet training requires the selected AutoDL CUDA BF16 GPU')
    if require_resume:
        required_state = Path(output) / ('formula_smoke_training_state.pt' if cfg.smoke_seconds is not None else 'formula_training_state.pt')
        if not required_state.is_file():
            raise FileNotFoundError('Requested formula resume state is absent')
    if production_all_clean:
        if additional_excluded_fold_dirs or fold_dir is not None or cv_selection_report_path is None:
            raise ValueError('All-clean formula release requires locked CV selection and no held-out fold arguments')
        if cfg.smoke_seconds is not None:
            raise ValueError('Production formula release cannot use smoke training')
        from src.pipeline.stage3 import audit_production_training
        molecules, audit = audit_production_training(metadata, output,
            identity_cache_path=identity_cache_path, cv_selection_report_path=cv_selection_report_path,
            raw_train_sha256=sha256_file(raw_train))
    else:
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
    cache = prepare_formula_training_cache(molecules, store, precursors, output / 'examples', cfg, audit,
                                           universe_cache_path=universe_cache_path)
    connection = sqlite3.connect(output / 'examples/formula_examples.sqlite')
    try:
        pool = connection.execute("SELECT key,weight FROM examples WHERE status='ok' AND target>=0 ORDER BY key").fetchall()
        if not pool:
            raise ValueError('No training truth formulas are covered by complete independent candidate universes')
        pool_keys = [row[0] for row in pool]
        pool_cumulative_weights = np.cumsum([row[1] for row in pool], dtype=np.float64).tolist()
        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        model = _model(cfg).cuda().train()
        spectrum_initialization = None
        if init_spectrum_checkpoint is not None:
            spectrum_initialization = _initialize_formula_spectrum(model, init_spectrum_checkpoint, cfg,
                training_provenance, metadata_path=metadata, raw_train_path=raw_train,
                observed_cache_manifest_path=store.root / 'manifest.json',
                target_row_ids=(row for molecule in molecules for row in molecule.row_ids),
                cv_root=Path(fold_dir).parent if fold_dir is not None else None,
                cv_selection_report_path=cv_selection_report_path)
            training_provenance = {**training_provenance, 'spectrum_initialization': spectrum_initialization}
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        resume_binding = {**training_provenance,
            'formula_examples_manifest_sha256': sha256_file(output / 'examples/formula_examples_manifest.json')}
        resume_path = output / ('formula_smoke_training_state.pt' if cfg.smoke_seconds is not None else 'formula_training_state.pt')
        initial_steps, history = _restore_formula_training_state(resume_path, model, optimizer, cfg, resume_binding, rng)
        start, steps = time.monotonic(), initial_steps
        for step in range(initial_steps, cfg.steps):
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
            if steps % cfg.checkpoint_interval == 0:
                _save_formula_training_state(resume_path, model, optimizer, cfg, resume_binding, rng, steps, history)
                write_json(output / 'formula_training_progress.json',
                    {'optimizer_steps': steps, 'target_steps': cfg.steps, 'loss': loss,
                     'resumed_from_step': initial_steps, 'complete': False})
        _save_formula_training_state(resume_path, model, optimizer, cfg, resume_binding, rng, steps, history)
        torch.cuda.synchronize()
        completed = cfg.smoke_seconds is None and steps == cfg.steps
        checkpoint = output / ('formula_weights.pt' if completed else 'formula_smoke_weights.pt')
        provenance = {'version': FORMULA_PIPELINE_VERSION, 'config': asdict(cfg), 'audit': audit,
                      'formula_examples_manifest_sha256': sha256_file(output / 'examples/formula_examples_manifest.json'),
                      'fold': None if production_all_clean else int(Path(fold_dir).name.rsplit('_', 1)[1]),
                      'excluded_training_folds': audit['excluded_training_folds'],
                      'training_provenance': training_provenance,
                      'formal_training_completed': completed, 'optimizer_steps': steps, 'precision': 'bf16'}
        if spectrum_initialization is not None:
            provenance['init_spectrum_checkpoint_sha256'] = spectrum_initialization['checkpoint_sha256']
        if production_all_clean:
            provenance.update({key: audit[key] for key in ('purpose', 'training_scope', 'cv_selection_report_sha256')})
        torch.save({'formula': model.state_dict(), **provenance}, checkpoint)
        report = {**provenance, 'kind': ('formula_production_training' if production_all_clean else 'formula_training') if completed else 'formula_gpu_smoke',
                  'formula_model_trained': steps > 0, 'full_five_fold_cv_completed': False,
                  'gpu_name': torch.cuda.get_device_name(), 'elapsed_seconds': time.monotonic() - start,
                  'resumed_from_step': initial_steps,
                  'history': history, 'training_candidate_coverage': cache['counts'],
                  'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256_file(checkpoint)}
        write_json(output / 'formula_training_progress.json',
                   {'optimizer_steps': steps, 'target_steps': cfg.steps,
                    'resumed_from_step': initial_steps, 'complete': completed})
        write_json(output / 'formula_training_report.json', report)
        return report
    finally:
        connection.close()


class FormulaPredictor:
    def __init__(self, model, config, *, device='cpu', provenance=None):
        self.model = model.to(device).eval().float()
        self.config, self.device, self.provenance = config, device, provenance or {}

    @classmethod
    def from_checkpoint(cls, path, *, device='cuda', require_formal=True, provenance=None, allow_production=False):
        import torch
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('version') != FORMULA_PIPELINE_VERSION:
            raise ValueError('Unsupported formula checkpoint provenance')
        if require_formal and (payload.get('formal_training_completed') is not True
                               or payload.get('optimizer_steps', 0) < 1):
            raise ValueError('Smoke or untrained formula checkpoints cannot be reported as formal CV')
        binding = payload.get('training_provenance')
        if not isinstance(binding, dict) or any(not binding.get(key) for key in
                ('training_audit_sha256', 'train_indices_sha256', 'metadata_sha256',
                 'raw_train_sha256', 'observed_cache_manifest_sha256')):
            raise ValueError('Formula checkpoint lacks a binding to its actual training audit')
        if not isinstance(binding.get('excluded_training_folds'), list):
            raise ValueError('Formula checkpoint requires an explicit held-out fold list')
        production = (binding.get('purpose') == 'production_all_clean' and
                      binding.get('training_scope') == 'all_clean_release')
        if production:
            selection_sha = binding.get('cv_selection_report_sha256', '')
            if (not allow_production or binding['excluded_training_folds']
                    or not isinstance(selection_sha, str) or len(selection_sha) != 64
                    or any(c not in '0123456789abcdef' for c in selection_sha)
                    or payload.get('formal_training_completed') is not True
                    or payload.get('optimizer_steps', 0) < 1):
                raise ValueError('Production formula checkpoint requires explicit release authorization and locked CV provenance')
        elif (not binding['excluded_training_folds'] or binding.get('purpose') == 'production_all_clean'
              or binding.get('training_scope') == 'all_clean_release'):
            raise ValueError('Formula OOF checkpoint requires genuine held-out folds')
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
            if production:
                for key in ('purpose', 'training_scope', 'cv_selection_report_sha256'):
                    if provenance.get(key) != binding[key]:
                        raise ValueError('Production formula checkpoint release provenance mismatch: ' + key)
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
            'truth_outside_declared_bounds_molecules': sum(row.get('truth_formula_supported') is True
                and row.get('truth_within_declared_bounds') is False for row in details),
            'unsupported_truth_formula_molecules': sum(row.get('truth_formula_supported') is False for row in details),
            'candidate_generation_failure_molecules': sum(row.get('candidate_generation_status', row['status']) != 'ok'
                for row in details),
            'incomplete_candidate_search_molecules': sum(row.get('candidate_generation_status', row['status'])
                not in {'ok', 'no_formula_candidates'} for row in details),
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
        bounds = getattr(getattr(predictor, 'config', None), 'max_counts', None)
        within_bounds = (true_counts is not None and (bounds is None or all(
            count <= bounds.get(element, 0) for element, count in zip(ELEMENTS, true_counts))))
        ordered = (sorted(prediction['probabilities'].items(), key=lambda row: (-row[1], row[0]))
                   if prediction['status'] == 'ok' else [])
        rank = next((i for i, (formula, _) in enumerate(ordered, 1)
                     if formula_counts(formula) == true_counts), None)
        details.append({'fold': fold, 'molecule_id': molecule_id, 'truth_formula': true_formula,
                        'rank': rank, 'status': prediction['status'] if true_counts is not None else 'unsupported_truth_formula',
                        'candidate_count': prediction['candidate_count'], 'top10': ordered[:10],
                        'candidate_generation_status': prediction['status'],
                        'truth_formula_supported': true_counts is not None,
                        'truth_within_declared_bounds': within_bounds})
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
    checkpoint_provenance_by_fold = {}
    for report in reports:
        provenance = report['checkpoint_provenance']
        binding = provenance.get('training_provenance', {})
        restricted = {name: provenance.get(name, binding.get(name)) for name in (
            'checkpoint_sha256', 'metadata_sha256', 'raw_train_sha256',
            'excluded_training_folds', 'formal_training_completed', 'optimizer_steps')}
        for name in ('checkpoint_sha256', 'metadata_sha256', 'raw_train_sha256'):
            digest = restricted[name]
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(character not in '0123456789abcdef' for character in digest)):
                raise ValueError('Formula recall report lacks verified checkpoint/data hash provenance')
        checkpoint_provenance_by_fold[str(report['fold'])] = restricted
    if any(len({item[name] for item in checkpoint_provenance_by_fold.values()}) != 1
           for name in ('metadata_sha256', 'raw_train_sha256')):
        raise ValueError('Five formula reports use different raw data or metadata')
    return {'version': FORMULA_PIPELINE_VERSION, 'full_five_fold_formula_cv_completed': True,
            'checkpoint_provenance_by_fold': checkpoint_provenance_by_fold,
            'metrics': summarize_formula_recall(details),
            'per_fold': {str(report['fold']): report['metrics'] for report in reports},
            'enumeration_failures_counted_as_misses': True, 'truth_candidate_injection': False}


def _bounded_formula_completion_results(executor, worker, inputs, window):
    """Refill a bounded queue from any completion before yielding result batches."""
    from concurrent.futures import FIRST_COMPLETED, wait
    iterator = iter(inputs)
    pending = set()
    for _ in range(window):
        try:
            item = next(iterator)
        except StopIteration:
            break
        pending.add(executor.submit(worker, item))
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        completed = []
        for future in done:
            completed.append(future.result())
            pending.remove(future)
        for _ in completed:
            try:
                item = next(iterator)
            except StopIteration:
                break
            pending.add(executor.submit(worker, item))
        yield from completed


@dataclass(frozen=True)
class _FormulaPrefetchInput:
    # Identity is used only for the same deterministic acquisition sampling as
    # the active preparer. No SMILES, molecular formula, target or mass is sent.
    key: str
    row_ids: tuple[int, ...]


def _prefetch_formula_worker(item):
    store, precursors, config, universe_cache = _FORMULA_WORKER_CONTEXT
    return _prefetch_formula_input(item, store, precursors, config, universe_cache)


def _prefetch_formula_input(item, store, precursors, config, universe_cache):
    if universe_cache is None:
        raise ValueError('Observed-only prefetch requires a shared universe cache')
    started = time.monotonic()
    rng = random.Random(config.seed ^ int.from_bytes(hashlib.sha256(item.key.encode()).digest()[:8], 'little'))
    rows = sorted(rng.sample(item.row_ids, min(config.max_spectra, len(item.row_ids))))
    universe, hit = universe_cache.get_or_generate(precursors.records(rows, store), config)
    return {'status': universe.status, 'cache_hit': int(hit), 'cache_miss': int(not hit),
            'candidate_count': len(universe.candidates), 'worker_seconds': time.monotonic() - started}


def _prefetch_formula_inputs_after_prefix(molecules, skip_prepared_examples):
    inputs = sorted((_FormulaPrefetchInput(m.key, tuple(m.row_ids)) for m in molecules), key=lambda item: item.key)
    if skip_prepared_examples is None:
        return inputs, 0
    # A MAX(key) skip is safe only for the old, ordered preparer's contiguous
    # prefix. Refuse holes from an unordered context instead of skipping work.
    source = Path(skip_prepared_examples).resolve()
    connection = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=30)
    try:
        connection.execute('PRAGMA query_only=ON')
        existing = [row[0] for row in connection.execute('SELECT key FROM examples ORDER BY key')]
        # Derive MAX from the same ordered SELECT snapshot, avoiding a race
        # with the active preparer's next commit between two read statements.
        maximum = existing[-1] if existing else None
    finally:
        connection.close()
    if existing != [item.key for item in inputs[:len(existing)]]:
        raise ValueError('Prepared examples are not a contiguous audited-key prefix; refuse MAX-key skip')
    remaining = [item for item in inputs if maximum is None or item.key > maximum]
    return remaining, len(existing)


def prefetch_formula_universes(molecules, store, precursors, output, config, *, universe_cache_path,
                              skip_prepared_examples=None):
    """Populate only mechanical universes, without targets or an examples DB.

    Intended as an independent low-priority sidecar. It neither replaces the
    active first-fold preparer nor writes any learned state or supervised row.
    """
    config.validate()
    if universe_cache_path is None:
        raise ValueError('Prefetch requires --universe-cache')
    if store.manifest['raw_sha256'] != sha256_file(precursors.raw_train):
        raise ValueError('Prefetch raw/cache provenance differs')
    selected = molecules[:config.smoke_molecules] if config.smoke_seconds is not None else molecules
    inputs, skipped = _prefetch_formula_inputs_after_prefix(selected, skip_prepared_examples)
    namespace = _universe_cache_namespace(store, config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    statuses, hits, misses, processed, worker_seconds = Counter(), 0, 0, 0, 0.
    started = time.monotonic()
    def record(result):
        nonlocal hits, misses, processed, worker_seconds
        processed += 1
        hits += result['cache_hit']
        misses += result['cache_miss']
        worker_seconds += result['worker_seconds']
        statuses[result['status']] += 1
        if processed % 1000 == 0:
            print(json.dumps({'event': 'formula_universe_prefetch', 'processed': processed,
                'total': len(inputs), 'skipped_prepared': skipped, 'cache_hits': hits, 'cache_misses': misses,
                'status_counts': dict(statuses), 'elapsed_seconds': time.monotonic() - started}), flush=True)
    if config.preparation_workers == 1:
        cache = _FormulaUniverseCache(universe_cache_path, *namespace)
        try:
            for item in inputs:
                record(_prefetch_formula_input(item, store, precursors, config, cache))
        finally:
            cache.close()
    else:
        _FormulaUniverseCache(universe_cache_path, *namespace).close()
        with ProcessPoolExecutor(max_workers=config.preparation_workers, mp_context=mp.get_context('spawn'),
                initializer=_initialize_formula_worker, initargs=(str(store.root), str(precursors.raw_train), config,
                                                                str(universe_cache_path), namespace)) as executor:
            for result in _bounded_formula_completion_results(executor, _prefetch_formula_worker, inputs,
                                                               2 * config.preparation_workers):
                record(result)
    report = {'version': FORMULA_PIPELINE_VERSION, 'kind': 'observed_only_universe_prefetch',
        'audited_molecules': len(selected), 'skipped_prepared_molecules': skipped, 'processed_molecules': processed,
        'cache_hits': hits, 'cache_misses': misses, 'status_counts': dict(statuses),
        'summed_worker_wall_seconds': worker_seconds, 'elapsed_seconds': time.monotonic() - started,
        'generation_namespace_sha256': namespace[0], 'workers': config.preparation_workers,
        'neural_training_executed': False, 'workers_receive_supervised_labels': False,
        'examples_database_written': False, 'complete': processed == len(inputs)}
    write_json(output / 'prefetch_report.json', report)
    return report
