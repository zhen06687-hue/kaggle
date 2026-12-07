"""Audited Stage 4 training with exact, resumable molecule/spectrum epochs.

An epoch visits every fold-allowed molecule and every allowed observation.
Molecules with more than ``max_spectra`` observations contribute several windows;
window presentations are reported separately from distinct molecule coverage.
No old Stage 3 checkpoint, optimizer state or mechanical cache is overwritten.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np


def _seed(seed, epoch, phase):
    data = json.dumps([int(seed), int(epoch), str(phase)], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def epoch_index_batches(length, batch_size, *, seed, epoch, phase="train", start_batch=0):
    """Deterministic no-replacement order, including the final incomplete batch."""
    if (type(length) is not int or length < 1 or type(batch_size) is not int or batch_size < 1
            or type(epoch) is not int or epoch < 0 or type(start_batch) is not int or start_batch < 0):
        raise ValueError("Epoch length/batch/cursor must be valid positive integers")
    count = math.ceil(length / batch_size)
    if start_batch > count:
        raise ValueError("Epoch batch cursor is outside the schedule")
    order = np.random.default_rng(_seed(seed, epoch, phase)).permutation(length)
    for start in range(start_batch * batch_size, length, batch_size):
        yield order[start:start + batch_size].tolist()


def validate_epoch_cursor(progress, *, phase_epochs, batches_per_epoch):
    """Validate the exact optimizer step implied by a normalized phase cursor."""
    if (not phase_epochs or len(phase_epochs) != len(batches_per_epoch)
            or any(type(v) is not int or v < 1 for v in (*phase_epochs, *batches_per_epoch))):
        raise ValueError("Positive phase epochs and batch counts are required")
    p, e, b, steps = (progress.get(k) for k in
        ("phase_index", "epoch_index", "next_batch", "optimizer_steps"))
    if any(type(v) is not int or v < 0 for v in (p, e, b, steps)) or p > len(phase_epochs):
        raise ValueError("Invalid resumable epoch cursor")
    completed_steps = sum(n * m for n, m in zip(phase_epochs[:p], batches_per_epoch[:p]))
    if p == len(phase_epochs):
        if e or b or steps != completed_steps:
            raise ValueError("Completed cursor must end exactly after the final epoch")
    elif e >= phase_epochs[p] or b >= batches_per_epoch[p] or steps != completed_steps + e * batches_per_epoch[p] + b:
        raise ValueError("Epoch cursor does not match the exact optimizer step")
    return dict(progress)


@dataclass(frozen=True)
class TrainingWindow:
    molecule_index: int
    row_ids: tuple[int, ...]


def allowed_phase_rows(molecule, phase):
    if phase == "pretrain":
        return sorted(set(molecule.row_ids))
    if phase == "domain_finetune":
        return sorted(set(molecule.domain_row_ids) | set(molecule.natural_row_ids))
    raise ValueError("Unknown Stage 4 training phase")


def build_training_windows(molecules, *, phase, max_spectra, seed, epoch):
    """All permitted observations once per epoch, in independently shuffled windows."""
    if not 1 <= max_spectra <= 16:
        raise ValueError("A spectrum window contains 1..16 observations")
    windows = []
    for index, molecule in enumerate(molecules):
        rows = allowed_phase_rows(molecule, phase)
        if not rows:
            continue
        rng = random.Random(_seed(seed, epoch, phase + ":" + molecule.key))
        rng.shuffle(rows)
        windows.extend(TrainingWindow(index, tuple(rows[start:start + max_spectra]))
                       for start in range(0, len(rows), max_spectra))
    if not windows:
        raise ValueError("Training phase has no eligible molecules/spectra")
    return windows


def window_batch_indices(windows, batch_size, *, seed, epoch, phase, start_batch=0):
    """Length bucketing bounds padding; no spectrum or tail window is dropped."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    buckets = {}
    for index, window in enumerate(windows):
        n = len(window.row_ids)
        if not 1 <= n <= 16:
            raise ValueError("Invalid training spectrum window")
        buckets.setdefault(1 << (n - 1).bit_length(), []).append(index)
    rng = np.random.default_rng(_seed(seed, epoch, phase + ":buckets"))
    batches = []
    for bucket in sorted(buckets):
        order = np.asarray(buckets[bucket], dtype=np.int64)
        rng.shuffle(order)
        batches.extend(order[start:start + batch_size].tolist()
                       for start in range(0, len(order), batch_size))
    rng.shuffle(batches)
    if type(start_batch) is not int or not 0 <= start_batch <= len(batches):
        raise ValueError("Invalid window batch resume cursor")
    return batches[start_batch:]


@dataclass
class Stage4RetrieverTrainingConfig:
    batch_size: int = 256
    pretrain_epochs: int = 6
    finetune_epochs: int = 3
    learning_rate: float = 2e-4
    finetune_learning_rate: float = 2e-5
    max_spectra: int = 16
    hard_negatives: int = 15
    hard_weight: float = 1.
    fingerprint_weight: float = 1.
    fingerprint_pos_weight: float = 20.
    fingerprint_bce_weight: float = 1.
    fingerprint_tanimoto_weight: float = 1.
    fingerprint_cosine_weight: float = 1.
    seed: int = 42
    d_model: int = 512
    spectrum_layers: int = 6
    graph_cache_size: int = 300000
    graph_disk_cache: str | None = None
    checkpoint_interval: int = 100
    progress_interval: int = 20
    gradient_probe_interval: int = 100
    diagnostic_batch_size: int = 64
    smoke_seconds: float | None = None
    smoke_steps: int | None = None

    def validate(self):
        smoke = self.smoke_seconds is not None or self.smoke_steps is not None
        integer_fields = (self.batch_size, self.pretrain_epochs, self.finetune_epochs,
            self.max_spectra, self.hard_negatives, self.seed, self.d_model,
            self.spectrum_layers, self.graph_cache_size, self.checkpoint_interval,
            self.progress_interval, self.gradient_probe_interval, self.diagnostic_batch_size)
        if (any(type(v) is not int for v in integer_fields)
                or self.batch_size < 2 or self.d_model < 8 or self.d_model % 8
                or self.spectrum_layers < 1 or self.graph_cache_size < 1
                or not 1 <= self.max_spectra <= 16 or self.hard_negatives < 0
                or min(self.pretrain_epochs, self.finetune_epochs, self.checkpoint_interval,
                       self.progress_interval, self.gradient_probe_interval, self.diagnostic_batch_size) < 1
                or not all(math.isfinite(v) and v > 0 for v in
                    (self.learning_rate, self.finetune_learning_rate, self.fingerprint_weight,
                     self.fingerprint_pos_weight))):
            raise ValueError("Invalid Stage 4 retriever training configuration")
        if not smoke and (self.batch_size not in (256, 512) or not 6 <= self.pretrain_epochs <= 8
                          or self.finetune_epochs != 3):
            raise ValueError("Formal Stage 4 requires batch 256/512, 6..8 pretrain and 3 domain epochs")
        if self.smoke_seconds is not None and not 0 < self.smoke_seconds <= 180:
            raise ValueError("GPU smoke duration must be in (0,180] seconds")
        if self.smoke_steps is not None and (type(self.smoke_steps) is not int or self.smoke_steps < 1):
            raise ValueError("Smoke steps must be a positive integer")
        if (any(not math.isfinite(v) or v < 0 for v in (self.hard_weight,
                self.fingerprint_bce_weight, self.fingerprint_tanimoto_weight, self.fingerprint_cosine_weight))
                or self.fingerprint_bce_weight + self.fingerprint_tanimoto_weight + self.fingerprint_cosine_weight <= 0):
            raise ValueError("Invalid nonnegative objective components")
        if self.graph_disk_cache is not None and not isinstance(self.graph_disk_cache, str):
            raise ValueError("Graph cache path must be serialized as a string")


def molecule_pool_sha256(molecules):
    digest = hashlib.sha256()
    for molecule in molecules:
        row = {"key": molecule.key, "smiles": molecule.smiles,
            "row_ids": sorted(molecule.row_ids), "domain_row_ids": sorted(molecule.domain_row_ids),
            "natural_row_ids": sorted(molecule.natural_row_ids), "formula": molecule.formula,
            "exact_mass": molecule.exact_mass}
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _validate_molecules(molecules, store_rows):
    keys, rows = set(), set()
    for molecule in molecules:
        if not molecule.key or molecule.key in keys or not molecule.smiles or not molecule.row_ids:
            raise ValueError("Training molecules require unique identities and nonempty observations")
        keys.add(molecule.key)
        if (len(set(molecule.row_ids)) != len(molecule.row_ids)
                or any(type(i) is not int or not 0 <= i < store_rows for i in molecule.row_ids)
                or rows.intersection(molecule.row_ids)
                or not set(molecule.domain_row_ids).issubset(molecule.row_ids)
                or not set(molecule.natural_row_ids).issubset(molecule.row_ids)):
            raise ValueError("Training observations must be valid, uniquely assigned, and fold-contained")
        rows.update(molecule.row_ids)
    if not keys:
        raise ValueError("Training molecule pool is empty")


def _validate_provenance(provenance, store):
    from src.utils.artifacts import sha256_file
    required = ("training_audit_sha256", "train_indices_sha256", "metadata_sha256",
                "raw_train_sha256", "observed_cache_manifest_sha256")
    if (not isinstance(provenance, dict)
            or any(not isinstance(provenance.get(k), str) or len(provenance[k]) != 64
                   or any(c not in "0123456789abcdef" for c in provenance[k]) for k in required)
            or provenance.get("purpose") is not None or provenance.get("training_scope") is not None):
        raise ValueError("Stage 4 requires independently audited fold/data SHA bindings")
    try:
        json.dumps(provenance, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Fold provenance must contain finite JSON-serializable data") from error
    folds = provenance.get("excluded_training_folds")
    if (not isinstance(folds, list) or len(folds) != 1
            or type(folds[0]) is not int or not 0 <= folds[0] < 5):
        raise ValueError("Stage 4 training requires exactly one excluded outer fold")
    if (not store.hashes_verified or store.manifest["raw_sha256"] != provenance["raw_train_sha256"]
            or sha256_file(store.root / "manifest.json") != provenance["observed_cache_manifest_sha256"]):
        raise ValueError("Observed training cache differs from the verified fold bindings")


def _implementation_binding():
    from src.utils.artifacts import sha256_file
    root = Path(__file__).resolve().parents[2]
    return {name: sha256_file(root / name) for name in (
        "src/pipeline/stage4_training.py", "src/models/stage4_losses.py",
        "src/pipeline/stage3.py", "src/models/jestr_mist_retriever.py")}


def verify_audited_molecule_pool(molecules, output, provenance, *, smoke):
    """Formal epochs must cover the actual audit's entire row universe."""
    from src.pipeline.stage3 import _read_unique_ids
    from src.utils.artifacts import sha256_file
    path = Path(output) / "fold_training_audit.json"
    if not path.is_file():
        if smoke:
            return {"scope": "smoke_pool_caller_audit_binding", "formal_full_pool_verified": False}
        raise FileNotFoundError("Formal weights require their matching adjacent fold_training_audit.json")
    audit = json.loads(path.read_text())
    indices = Path(audit.get("training_indices_path", ""))
    if (sha256_file(path) != provenance["training_audit_sha256"]
            or audit.get("metadata_sha256") != provenance["metadata_sha256"]
            or audit.get("excluded_training_folds") != provenance["excluded_training_folds"]
            or not indices.is_file() or sha256_file(indices) != provenance["train_indices_sha256"]
            or any(audit.get(k) != 0 for k in ("official_identity_overlap", "legacy_identity_overlap", "exact_spectrum_overlap"))):
        raise ValueError("Adjacent audit, data boundaries or train-index file differs")
    expected = set(_read_unique_ids(indices))
    rows = {row for molecule in molecules for row in molecule.row_ids}
    if audit.get("train_spectra") != len(expected) or not rows.issubset(expected):
        raise ValueError("Provided molecule observations exceed the audited training rows")
    if not smoke and (rows != expected or len(molecules) != audit.get("train_molecules")):
        raise ValueError("Formal molecule epochs cannot be a subset of the audited fold")
    return {"scope": "audited_subset_smoke" if smoke else "full_audited_fold",
        "formal_full_pool_verified": not smoke, "audited_spectra": len(expected),
        "provided_spectra": len(rows), "provided_molecules": len(molecules),
        "audit_sha256": provenance["training_audit_sha256"],
        "train_indices_sha256": provenance["train_indices_sha256"]}


def validate_stage4_retriever_resume(payload, config, provenance, pool_sha, batches_per_epoch,
                                    implementation_binding, *, phase_targets=None):
    if payload.get("format") != "casmi26-stage4-retriever-training-state-v1":
        raise ValueError("Not a Stage 4 resumable training state")
    saved, actual = dict(payload.get("config", {})), asdict(config)
    saved.pop("graph_disk_cache", None)
    actual.pop("graph_disk_cache", None)
    if (saved != actual or payload.get("training_provenance") != provenance
            or payload.get("molecule_pool_sha256") != pool_sha
            or payload.get("implementation_binding") != implementation_binding):
        raise ValueError("Resume recipe, source, molecule pool or fold/data binding differs")
    if config.smoke_seconds is not None or config.smoke_steps is not None:
        raise ValueError("A smoke run cannot resume or masquerade as formal training")
    progress = validate_epoch_cursor(payload.get("training_progress", {}),
        phase_epochs=[config.pretrain_epochs, config.finetune_epochs],
        batches_per_epoch=batches_per_epoch)
    if payload.get("completed_phases") != completed_training_phases(progress["phase_index"], smoke=False):
        raise ValueError("Resume phase-completion flags differ from its exact cursor")
    coverage = payload.get("epoch_coverage", [])
    expected_count = sum((config.pretrain_epochs, config.finetune_epochs)[:progress["phase_index"]]) + progress["epoch_index"]
    if not isinstance(coverage, list) or len(coverage) != expected_count:
        raise ValueError("Resume lacks the completed epoch coverage evidence")
    index = 0
    for phase_index, (phase, count) in enumerate(zip(("pretrain", "domain_finetune"),
                                                   (config.pretrain_epochs, config.finetune_epochs))):
        done = count if phase_index < progress["phase_index"] else progress["epoch_index"] if phase_index == progress["phase_index"] else 0
        for epoch in range(done):
            row = coverage[index]
            if (row.get("phase") != phase or row.get("epoch") != epoch + 1
                    or row.get("all_molecules_covered") is not True or row.get("all_spectra_covered") is not True):
                raise ValueError("Resume epoch coverage order or completion proof differs")
            if phase_targets is not None:
                target = phase_targets[phase_index]
                if (row.get("expected") != target or row.get("molecules_covered") != target["molecules"]
                        or row.get("spectra_covered") != target["spectra"]
                        or row.get("training_windows") != target["windows"]):
                    raise ValueError("Resume completed epoch did not cover the actual phase pool")
            index += 1
    return progress


def completed_training_phases(phase_index, *, smoke):
    """A smoke checkpoint must remain unloadable as a formal legacy fold."""
    if type(phase_index) is not int or not 0 <= phase_index <= 2:
        raise ValueError("Invalid phase index")
    return [] if smoke else ["pretrain", "domain_finetune"][:phase_index]


def _load_fold_initialization(path, spectrum, molecular, cfg, provenance, graph_schema):
    import torch
    from src.utils.artifacts import sha256_file
    payload = torch.load(path, map_location="cpu", weights_only=True)
    source_config = payload.get("config", {})
    bound = payload.get("training_provenance", {})
    if (source_config.get("smoke_seconds") is not None or source_config.get("smoke_steps") is not None
            or payload.get("completed_phases") != ["pretrain", "domain_finetune"]
            or bound.get("purpose") == "production_all_clean"
            or bound.get("excluded_training_folds") != provenance["excluded_training_folds"]
            or any(bound.get(k) != provenance[k] for k in (
                "train_indices_sha256", "metadata_sha256", "raw_train_sha256", "observed_cache_manifest_sha256"))
            or source_config.get("d_model", 512) != cfg.d_model
            or source_config.get("spectrum_layers", 6) != cfg.spectrum_layers
            or payload.get("graph_feature_schema") != graph_schema):
        raise ValueError("Warm initialization must be a complete same-fold, same-data compatible model")
    spectrum.load_state_dict(payload["spectrum"], strict=True)
    molecular.load_state_dict(payload["molecular"], strict=True)
    return {"checkpoint_sha256": sha256_file(path),
        "source_excluded_training_folds": bound["excluded_training_folds"],
        "source_training_provenance": bound, "same_fold_and_data_verified": True,
        "optimizer_reused": False, "external_pretrained_base_used": False}


def _fingerprint_diagnostics(spectrum, molecules, store, cfg):
    import torch
    from src.models.jestr_mist_retriever import molecular_graph_batch
    from src.models.stage4_losses import fingerprint_metrics, debiased_fingerprint_logits
    if not molecules:
        return None
    was_training = spectrum.training
    spectrum.eval()
    logits, targets = [], []
    try:
        with torch.inference_mode():
            for start in range(0, len(molecules), cfg.diagnostic_batch_size):
                part = molecules[start:start + cfg.diagnostic_batch_size]
                rows = [sorted(m.row_ids)[:cfg.max_spectra] for m in part]
                inputs = store.collate(rows, device="cuda")
                graph = molecular_graph_batch([m.smiles for m in part], device="cuda")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    result = spectrum(**inputs)
                logits.append(result["fingerprint_logits"].float().cpu())
                targets.append(graph["fingerprints"].float().cpu())
        logits, targets = torch.cat(logits), torch.cat(targets)
        return {"molecules": len(molecules), "raw_weighted_head": fingerprint_metrics(logits, targets),
            "analytic_weight_debiasing": fingerprint_metrics(
                debiased_fingerprint_logits(logits, cfg.fingerprint_pos_weight), targets),
            "used_for_weight_selection": False, "independent_validation_keys": True,
            "retrieval_mrr_measured": False}
    finally:
        spectrum.train(was_training)


def load_fold_fingerprint_diagnostics(metadata_path, fold_dir, *, identity_cache_path=None):
    """Load held-out labels solely for diagnostic AP/recall, never supervision.

    The query row IDs are selected before reading their structure annotations.
    Returned structures are still checked disjoint from the audited training
    pool by ``train_stage4_retriever_fold``.
    """
    import polars as pl
    from src.pipeline.stage3 import TrainingMolecule, _read_unique_ids
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    ids = _read_unique_ids(Path(fold_dir) / "query_indices.parquet")
    frame = pl.read_parquet(metadata_path, columns=["row_id", "normalized_smiles"])
    selected = frame.filter(pl.col("row_id").is_in(ids))
    if selected.height != len(ids):
        raise ValueError("Held-out diagnostic rows are missing from metadata")
    cache = None
    if identity_cache_path is not None:
        from src.data.stage3_identity_cache import load_identity_cache
        cache = load_identity_cache(identity_cache_path, metadata_path)
    groups = {}
    for row in selected.iter_rows(named=True):
        smiles = row["normalized_smiles"]
        if cache is not None:
            if smiles not in cache or cache[smiles]["status"] != "ok":
                raise ValueError("Diagnostic structure is absent from the verified identity cache")
            key = cache[smiles]["official_key"]
        else:
            key = canonicalize_smiles_to_ik14(smiles)
        if not key:
            raise ValueError("Invalid held-out diagnostic structure")
        if key not in groups:
            groups[key] = TrainingMolecule(key, smiles, [], [], [], 0., "")
        groups[key].row_ids.append(row["row_id"])
    return sorted(groups.values(), key=lambda molecule: molecule.key)


def train_stage4_retriever_fold(molecules, store, output, config=None, *, training_provenance,
        resume_path=None, init_checkpoint=None, diagnostic_molecules=()):
    """Execute real BF16 CUDA training; return measured progress, never invented CV.

    ``diagnostic_molecules`` must be disjoint fold-held-out structures and rows.
    Their fingerprint AP/recall is diagnostic only: it never selects weights,
    tunes the loss, early-stops the recipe, or enters a training batch.
    """
    import torch
    from src.models.jestr_mist_retriever import (HierarchicalSpectrumEncoder, MolecularGraphEncoder,
        molecular_graph_batch, GRAPH_FEATURE_SCHEMA_VERSION, configure_molecular_graph_cache,
        configure_molecular_graph_disk_cache, molecular_graph_disk_cache_info)
    from src.models.stage4_losses import stage4_retrieval_loss, fingerprint_metrics, fingerprint_gradient_probe
    from src.pipeline.stage3 import HardNegativeIndex, atomic_torch_save, write_json
    from src.utils.artifacts import sha256_file
    cfg = config or Stage4RetrieverTrainingConfig()
    cfg.validate()
    _validate_provenance(training_provenance, store)
    _validate_molecules(molecules, store.manifest["rows"])
    if len(molecules) < cfg.batch_size:
        raise ValueError("Distinct training identities are fewer than the configured full batch")
    diagnostic_molecules = list(diagnostic_molecules)
    diagnostic_pool_sha = molecule_pool_sha256(diagnostic_molecules)
    if diagnostic_molecules:
        _validate_molecules(diagnostic_molecules, store.manifest["rows"])
        train_keys = {m.key for m in molecules}
        train_rows = {r for m in molecules for r in m.row_ids}
        if (train_keys.intersection(m.key for m in diagnostic_molecules)
                or train_rows.intersection(r for m in diagnostic_molecules for r in m.row_ids)):
            raise ValueError("Fingerprint diagnostics overlap supervised training identities or observations")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 4 training requires the selected real CUDA BF16 GPU")
    if resume_path is not None and init_checkpoint is not None:
        raise ValueError("Choose optimizer resume or same-fold weight initialization, not both")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    smoke = cfg.smoke_seconds is not None or cfg.smoke_steps is not None
    pool_verification = verify_audited_molecule_pool(molecules, output, training_provenance, smoke=smoke)
    checkpoint = output / ("smoke_weights.pt" if smoke else "retriever_weights.pt")
    if checkpoint.exists() and resume_path is None:
        raise FileExistsError("Existing model weights are protected; use an exact resume or a new output directory")
    phases, epochs = ("pretrain", "domain_finetune"), (cfg.pretrain_epochs, cfg.finetune_epochs)
    phase_counts, targets = [], []
    for phase in phases:
        windows = build_training_windows(molecules, phase=phase, max_spectra=cfg.max_spectra,
                                         seed=cfg.seed, epoch=0)
        phase_counts.append(len(window_batch_indices(windows, cfg.batch_size, seed=cfg.seed, epoch=0, phase=phase)))
        target_molecules = {w.molecule_index for w in windows}
        target_rows = {r for w in windows for r in w.row_ids}
        targets.append({"molecules": len(target_molecules), "spectra": len(target_rows),
                        "windows": len(windows)})
    pool_sha, implementations = molecule_pool_sha256(molecules), _implementation_binding()
    if resume_path is not None and checkpoint.is_file() and (output / "training_report.json").is_file():
        existing = json.loads((output / "training_report.json").read_text())
        if existing.get("formal_training_completed") is True:
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            cursor = validate_stage4_retriever_resume(state, cfg, training_provenance, pool_sha,
                phase_counts, implementations, phase_targets=targets)
            old_config, new_config = dict(existing.get("config", {})), asdict(cfg)
            old_config.pop("graph_disk_cache", None)
            new_config.pop("graph_disk_cache", None)
            if (cursor["phase_index"] != 2 or existing.get("molecule_pool_sha256") != pool_sha
                    or existing.get("training_provenance") != training_provenance
                    or existing.get("implementation_binding") != implementations or old_config != new_config
                    or existing.get("diagnostic_pool_sha256") != diagnostic_pool_sha
                    or state.get("diagnostic_pool_sha256") != diagnostic_pool_sha
                    or existing.get("optimizer_steps") != cursor["optimizer_steps"]
                    or existing.get("epoch_coverage") != state.get("epoch_coverage")
                    or state.get("total_window_presentations") != sum(
                        row["training_windows"] for row in state["epoch_coverage"])
                    or state.get("total_spectrum_presentations") != sum(
                        row["spectra_covered"] for row in state["epoch_coverage"])
                    or sha256_file(checkpoint) != existing.get("checkpoint_sha256")
                    or state.get("epoch_windows_seen") != 0
                    or state["epoch_seen_rows"].any() or state["epoch_seen_molecules"].any()):
                raise ValueError("Existing completed training artifacts do not match a terminal resume")
            # Do not reserialize completed weights: their SHA may already bind
            # catalogue embeddings, model inventories and downstream CF state.
            return {**existing, "reuse_verified_no_weight_rewrite": True}
    configure_molecular_graph_cache(maxsize=cfg.graph_cache_size, preserve_existing=True)
    configure_molecular_graph_disk_cache(cfg.graph_disk_cache, read_only=True)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    spectrum = HierarchicalSpectrumEncoder(d_model=cfg.d_model, num_layers=cfg.spectrum_layers).cuda()
    molecular = MolecularGraphEncoder().cuda()
    initialization = (_load_fold_initialization(init_checkpoint, spectrum, molecular, cfg,
        training_provenance, GRAPH_FEATURE_SCHEMA_VERSION) if init_checkpoint is not None else None)
    optimizer = torch.optim.AdamW(list(spectrum.parameters()) + list(molecular.parameters()), lr=cfg.learning_rate)
    negatives, rng = HardNegativeIndex(molecules), random.Random(cfg.seed)
    progress = {"phase_index": 0, "epoch_index": 0, "next_batch": 0, "optimizer_steps": 0}
    history, coverage = [], []
    epoch_seen_rows = np.zeros(store.manifest["rows"], dtype=bool)
    epoch_seen_molecules = np.zeros(len(molecules), dtype=bool)
    epoch_windows_seen, total_spectrum_presentations, total_window_presentations = 0, 0, 0
    previous_elapsed, resumed_from_steps, initial_diagnostics = 0., 0, None
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        progress = validate_stage4_retriever_resume(state, cfg, training_provenance, pool_sha,
                                                   phase_counts, implementations, phase_targets=targets)
        if state.get("diagnostic_pool_sha256") != diagnostic_pool_sha:
            raise ValueError("Resume fingerprint diagnostic identities/rows differ")
        spectrum.load_state_dict(state["spectrum"], strict=True)
        molecular.load_state_dict(state["molecular"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        rng.setstate(state["python_rng_state"])
        history, coverage = state["history"], state["epoch_coverage"]
        epoch_seen_rows = state["epoch_seen_rows"].numpy().astype(bool, copy=True)
        epoch_seen_molecules = state["epoch_seen_molecules"].numpy().astype(bool, copy=True)
        if epoch_seen_rows.shape != (store.manifest["rows"],) or epoch_seen_molecules.shape != (len(molecules),):
            raise ValueError("Resume coverage mask has a different row/molecule universe")
        epoch_windows_seen = state["epoch_windows_seen"]
        total_spectrum_presentations = state["total_spectrum_presentations"]
        total_window_presentations = state["total_window_presentations"]
        initialization = state.get("initialization")
        initial_diagnostics = state.get("fingerprint_diagnostics_before")
        if diagnostic_molecules and initial_diagnostics is None:
            raise ValueError("Resume cannot replace the original fingerprint diagnostic baseline")
        previous_elapsed, resumed_from_steps = state["elapsed_seconds"], progress["optimizer_steps"]
        expected_rows = np.zeros(store.manifest["rows"], dtype=bool)
        expected_molecules = np.zeros(len(molecules), dtype=bool)
        prefix_windows, prefix_spectra = 0, 0
        if progress["phase_index"] < len(phases):
            phase, epoch = phases[progress["phase_index"]], progress["epoch_index"]
            windows = build_training_windows(molecules, phase=phase, max_spectra=cfg.max_spectra,
                                             seed=cfg.seed, epoch=epoch)
            schedule = window_batch_indices(windows, cfg.batch_size, seed=cfg.seed, epoch=epoch, phase=phase)
            for batch in schedule[:progress["next_batch"]]:
                for index in batch:
                    window = windows[index]
                    expected_rows[list(window.row_ids)] = True
                    expected_molecules[window.molecule_index] = True
                    prefix_windows += 1
                    prefix_spectra += len(window.row_ids)
        if (not np.array_equal(expected_rows, epoch_seen_rows)
                or not np.array_equal(expected_molecules, epoch_seen_molecules)
                or epoch_windows_seen != prefix_windows
                or total_window_presentations != sum(row["training_windows"] for row in coverage) + prefix_windows
                or total_spectrum_presentations != sum(row["spectra_covered"] for row in coverage) + prefix_spectra):
            raise ValueError("Resume coverage masks/presentation counts differ from the exact consumed prefix")
    if resume_path is None:
        initial_diagnostics = _fingerprint_diagnostics(spectrum, diagnostic_molecules, store, cfg)
    started = time.monotonic()
    state_path = output / ("smoke_training_state.pt" if smoke else "training_state.pt")

    def snapshot():
        atomic_torch_save({"format": "casmi26-stage4-retriever-training-state-v1",
            "spectrum": spectrum.state_dict(), "molecular": molecular.state_dict(),
            "optimizer": optimizer.state_dict(), "config": asdict(cfg),
            "training_provenance": dict(training_provenance), "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
            "molecule_pool_sha256": pool_sha, "implementation_binding": implementations,
            "training_progress": dict(progress),
            "completed_phases": completed_training_phases(progress["phase_index"], smoke=smoke),
            "history": history, "epoch_coverage": coverage,
            "epoch_seen_rows": torch.from_numpy(epoch_seen_rows.copy()),
            "epoch_seen_molecules": torch.from_numpy(epoch_seen_molecules.copy()),
            "epoch_windows_seen": epoch_windows_seen,
            "total_spectrum_presentations": total_spectrum_presentations,
            "total_window_presentations": total_window_presentations,
            "elapsed_seconds": previous_elapsed + time.monotonic() - started,
            "initialization": initialization, "python_rng_state": rng.getstate(),
            "diagnostic_pool_sha256": diagnostic_pool_sha,
            "fingerprint_diagnostics_before": initial_diagnostics,
            "torch_rng_state": torch.get_rng_state(), "cuda_rng_states": torch.cuda.get_rng_state_all()}, state_path)

    stopped = False
    try:
        while progress["phase_index"] < len(phases):
            pi, ei, first_batch = (progress[k] for k in ("phase_index", "epoch_index", "next_batch"))
            phase = phases[pi]
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate if pi == 0 else cfg.finetune_learning_rate
            windows = build_training_windows(molecules, phase=phase, max_spectra=cfg.max_spectra,
                                             seed=cfg.seed, epoch=ei)
            batches = window_batch_indices(windows, cfg.batch_size, seed=cfg.seed, epoch=ei, phase=phase)
            if len(batches) != phase_counts[pi]:
                raise RuntimeError("Epoch bucket schedule unexpectedly changed its batch count")
            for batch_index in range(first_batch, len(batches)):
                if ((cfg.smoke_seconds is not None and time.monotonic() - started >= cfg.smoke_seconds)
                        or (cfg.smoke_steps is not None and progress["optimizer_steps"] >= cfg.smoke_steps)):
                    stopped = True
                    break
                selected = [windows[i] for i in batches[batch_index]]
                chosen = [w.molecule_index for w in selected]
                groups = [list(w.row_ids) for w in selected]
                inputs = store.collate(groups, device="cuda")
                hard_ids = [negatives.sample(index, rng, count=cfg.hard_negatives) for index in chosen]
                unique_ids = list(dict.fromkeys(chosen + [i for ids in hard_ids for i in ids]))
                positions = {index: i for i, index in enumerate(unique_ids)}
                graph = molecular_graph_batch([molecules[i].smiles for i in unique_ids], device="cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    spec, mol = spectrum(**inputs), molecular(**graph)
                    positive_positions = torch.tensor([positions[i] for i in chosen], device="cuda")
                    maximum = max(map(len, hard_ids), default=0)
                    hard_embeddings = mol.new_zeros((len(chosen), maximum, mol.shape[-1]))
                    hard_mask = torch.zeros((len(chosen), maximum), dtype=torch.bool, device="cuda")
                    for row, ids in enumerate(hard_ids):
                        if ids:
                            hard_embeddings[row, :len(ids)] = mol[[positions[i] for i in ids]]
                            hard_mask[row, :len(ids)] = True
                    losses = stage4_retrieval_loss(spec["embedding"], mol[positive_positions],
                        spec["fingerprint_logits"], graph["fingerprints"][positive_positions],
                        identity_labels=torch.tensor(chosen, device="cuda"),
                        hard_negative_embeddings=hard_embeddings if maximum else None,
                        hard_negative_mask=hard_mask if maximum else None,
                        hard_weight=cfg.hard_weight, fingerprint_weight=cfg.fingerprint_weight,
                        pos_weight=cfg.fingerprint_pos_weight, bce_weight=cfg.fingerprint_bce_weight,
                        tanimoto_weight=cfg.fingerprint_tanimoto_weight, cosine_weight=cfg.fingerprint_cosine_weight)
                if not torch.isfinite(losses["loss"]):
                    raise RuntimeError("Nonfinite Stage 4 training loss")
                probe = {}
                if progress["optimizer_steps"] % cfg.gradient_probe_interval == 0:
                    probe = fingerprint_gradient_probe(losses, spectrum.molecule_cls)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(list(spectrum.parameters()) + list(molecular.parameters()), 1.,
                                               error_if_nonfinite=True)
                head_gradient = float(spectrum.fingerprint_head.weight.grad.float().norm())
                optimizer.step()
                progress["optimizer_steps"] += 1
                progress["next_batch"] = batch_index + 1
                epoch_seen_molecules[chosen] = True
                for rows in groups:
                    epoch_seen_rows[rows] = True
                epoch_windows_seen += len(selected)
                total_spectrum_presentations += sum(map(len, groups))
                total_window_presentations += len(selected)
                if (progress["optimizer_steps"] % cfg.progress_interval == 0 or probe
                        or batch_index + 1 == len(batches)):
                    event = {"phase": phase, "epoch": ei + 1, "batch": batch_index + 1,
                        "batches_in_epoch": len(batches), "actual_batch_size": len(selected),
                        "batch_distinct_molecules": len(set(chosen)),
                        "configured_batch_size": cfg.batch_size, "optimizer_steps": progress["optimizer_steps"],
                        **{k: float(v.detach()) for k, v in losses.items()}, **probe,
                        "fingerprint_head_gradient_l2": head_gradient,
                        "training_fingerprint_metrics": fingerprint_metrics(spec["fingerprint_logits"].detach(),
                            graph["fingerprints"][positive_positions]),
                        "elapsed_seconds": previous_elapsed + time.monotonic() - started,
                        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
                    history.append(event)
                    write_json(output / "training_progress.json", event)
                    print(json.dumps({"event": "stage4_retriever_training", **event}), flush=True)
                if (progress["optimizer_steps"] % cfg.checkpoint_interval == 0
                        and progress["next_batch"] < len(batches)):
                    snapshot()
            if stopped:
                break
            actual_coverage = {"phase": phase, "epoch": ei + 1,
                "molecules_covered": int(epoch_seen_molecules.sum()), "spectra_covered": int(epoch_seen_rows.sum()),
                "training_windows": epoch_windows_seen, "expected": targets[pi]}
            if (actual_coverage["molecules_covered"] != targets[pi]["molecules"]
                    or actual_coverage["spectra_covered"] != targets[pi]["spectra"]
                    or epoch_windows_seen != targets[pi]["windows"]):
                raise RuntimeError("An epoch did not cover every allowed molecule/spectrum window")
            actual_coverage.update(all_molecules_covered=True, all_spectra_covered=True)
            coverage.append(actual_coverage)
            epoch_seen_rows.fill(False)
            epoch_seen_molecules.fill(False)
            epoch_windows_seen = 0
            progress.update(epoch_index=ei + 1, next_batch=0)
            if progress["epoch_index"] == epochs[pi]:
                progress.update(phase_index=pi + 1, epoch_index=0, next_batch=0)
            snapshot()
            # Epoch snapshots above are normalized.  Intermediate snapshots use
            # the same exact cursor but never publish a partial optimizer step.
    except torch.cuda.OutOfMemoryError:
        write_json(output / "training_failure.json", {"status": "CUDA_OOM_NO_AUTOMATIC_BATCH_REDUCTION",
            "configured_batch_size": cfg.batch_size, "last_completed_optimizer_steps": progress["optimizer_steps"],
            "resume_previous_published_state_only": True,
            "previous_state_sha256": sha256_file(state_path) if state_path.is_file() else None})
        raise
    snapshot()
    torch.cuda.synchronize()
    complete = not smoke and not stopped and progress["phase_index"] == len(phases)
    completed_phases = completed_training_phases(progress["phase_index"], smoke=smoke)
    final_diagnostics = _fingerprint_diagnostics(spectrum, diagnostic_molecules, store, cfg)
    # These are exact derived counts, preserving the old FormulaNet initializer
    # schema without reverting to with-replacement step-based training.
    weight_config = {**asdict(cfg), "pretrain_steps": cfg.pretrain_epochs * phase_counts[0],
                     "finetune_steps": cfg.finetune_epochs * phase_counts[1]}
    atomic_torch_save({"spectrum": spectrum.state_dict(), "molecular": molecular.state_dict(),
        "config": weight_config, "completed_phases": completed_phases,
        "training_provenance": dict(training_provenance), "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
        "stage4_epoch_coverage": coverage, "formal_training_completed": complete,
        "implementation_binding": implementations, "initialization": initialization}, checkpoint)
    report = {"kind": "stage4_retriever_training_completed" if complete else "stage4_retriever_gpu_smoke",
        "formal_training_completed": complete, "completed_phases": completed_phases,
        "full_five_fold_cv_completed": False, "formula_model_trained": False,
        "optimizer_steps": progress["optimizer_steps"], "resumed_from_steps": resumed_from_steps,
        "training_progress": progress, "epoch_coverage": coverage, "phase_targets": dict(zip(phases, targets)),
        "complete_molecule_epochs": {phase: sum(r["phase"] == phase for r in coverage) for phase in phases},
        "total_spectrum_presentations": total_spectrum_presentations,
        "total_window_presentations": total_window_presentations,
        "molecule_pool_sha256": pool_sha, "training_molecules": len(molecules),
        "training_pool_verification": pool_verification,
        "training_provenance": dict(training_provenance), "config": asdict(cfg),
        "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION, "precision": "bf16",
        "gpu_name": torch.cuda.get_device_name(), "elapsed_seconds": previous_elapsed + time.monotonic() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(), "history": history,
        "fingerprint_diagnostics_before": initial_diagnostics, "fingerprint_diagnostics_after": final_diagnostics,
        "diagnostic_pool_sha256": diagnostic_pool_sha,
        "diagnostic_metrics_used_for_model_selection": False,
        "checkpoint_sha256": sha256_file(checkpoint), "implementation_binding": implementations,
        "initialization": initialization, "automatic_batch_reduction": False}
    if initial_diagnostics is not None and final_diagnostics is not None:
        before, after = initial_diagnostics["raw_weighted_head"], final_diagnostics["raw_weighted_head"]
        report["fingerprint_diagnostic_delta"] = {
            "positive_bit_recall_at_half": after["positive_bit_recall_at_half"] - before["positive_bit_recall_at_half"],
            "sample_average_precision": after["sample_average_precision"] - before["sample_average_precision"],
            "significant_improvement_test_performed": False,
            "retrieval_mrr_change_measured": False}
    if cfg.graph_disk_cache is not None:
        report["mechanical_graph_disk_cache"] = molecular_graph_disk_cache_info()
    write_json(output / "training_report.json", report)
    return report


def run_stage4_retriever_smoke(molecules, store, output, config=None, *, training_provenance,
        diagnostic_molecules=(), init_checkpoint=None, steps=4, time_budget_seconds=180):
    """Actual full-batch CUDA capacity/gradient probe; never release-eligible.

    The six-plus-three formal epoch recipe remains unchanged in the config.
    Only an explicitly named smoke run may stop after a few optimizer steps.
    Model/cache/audit loading and diagnostic timings are visible in the caller's
    wall clock; ``time_budget_seconds`` bounds the optimizer-loop probe.
    """
    from dataclasses import replace
    from src.pipeline.stage3 import write_json
    cfg = config or Stage4RetrieverTrainingConfig()
    if cfg.batch_size not in (256, 512):
        raise ValueError("The capacity smoke must actually request batch 256 or 512")
    cfg = replace(cfg, smoke_steps=steps, smoke_seconds=time_budget_seconds)
    started = time.monotonic()
    report = train_stage4_retriever_fold(molecules, store, output, cfg,
        training_provenance=training_provenance, diagnostic_molecules=diagnostic_molecules,
        init_checkpoint=init_checkpoint)
    report.update(status="STAGE4_RETRIEVER_GPU_SMOKE_ONLY", release_eligible=False,
        requested_smoke_steps=steps, configured_smoke_batch_size=cfg.batch_size,
        actual_full_configured_batch_observed=any(
            row["actual_batch_size"] == cfg.batch_size for row in report["history"]),
        whole_smoke_wall_seconds=time.monotonic() - started,
        optimizer_loop_time_budget_seconds=time_budget_seconds)
    if report["formal_training_completed"] or report["completed_phases"]:
        raise RuntimeError("A smoke result cannot satisfy the formal checkpoint contract")
    write_json(Path(output) / "smoke_report.json", report)
    return report

