"""Complete molecular epochs for the existing, fold-audited FormulaNet.

Stage 3 example databases remain immutable. Their optimization settings are not
part of the preparation semantics: a new batch size must not regenerate the
large, observed-only candidate universes. Uncovered/unsupported training truths
are explicitly excluded from the optimization pool rather than injected.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time
from urllib.parse import quote

from src.pipeline.stage3 import ObservedSpectrumStore, write_json
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, FormulaPredictor, FormulaTrainingConfig,
    ObservedPrecursorTable, _GENERATION_CONFIG_FIELDS, _batch_features, _model,
    _initialize_formula_spectrum,
    audit_formula_training, bind_formula_training_audit, derive_training_bounds,
    formula_counts, formula_optimization_step, prepare_formula_training_cache,
)
from src.utils.artifacts import sha256_file

STAGE4_FORMULA_VERSION = "casmi26-stage4-formula-complete-epochs-v1"
_PREPARATION_FIELDS = tuple(dict.fromkeys((*_GENERATION_CONFIG_FIELDS, "seed", "max_spectra")))
_ARCHITECTURE_FIELDS = ("embedding_dim", "d_model", "spectrum_layers", "aggregation_layers", "heads")


@dataclass
class Stage4FormulaTrainingConfig(FormulaTrainingConfig):
    batch_size: int = 64
    epochs: int = 5
    epoch_seed: int = 42

    def validate(self, *, formal=False):
        super().validate()
        if (type(self.epochs) is not int or not 1 <= self.epochs <= 100 or type(self.epoch_seed) is not int
                or type(self.batch_size) is not int):
            raise ValueError("Formula molecular epochs/seed must be valid integers")
        if formal and (self.epochs < 5 or self.batch_size not in (64, 128) or self.smoke_seconds is not None):
            raise ValueError("Formal Stage4 formula training needs at least five complete epochs and batch64/128")


def _file_entity(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _plain_config(config):
    """Keep old predictor compatibility; epoch accounting lives separately."""
    return {field.name: getattr(config, field.name) for field in fields(FormulaTrainingConfig)}


def _semantic_config(config):
    result = asdict(config)
    for key in ("checkpoint_interval", "preparation_workers", "smoke_seconds"):
        result.pop(key, None)
    result["development_smoke"] = config.smoke_seconds is not None
    return result


def _pool_digest(keys):
    return hashlib.sha256(json.dumps(list(keys), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def open_verified_formula_examples(examples_dir, molecules, audit, store, config, *,
                                   adopt_cache_preparation=True):
    """Return a read-only connection and actual eligible keys, without rebuilding.

    Legacy cache keys contain batch/step values; compare the actual preparation
    semantics and independently audited supervised rows instead. A matching
    immutable SQLite digest is still mandatory. No legacy file is modified.
    """
    directory = Path(examples_dir)
    path = directory / "formula_examples.sqlite"
    manifest_path = directory / "formula_examples_manifest.json"
    if not path.is_file() or not manifest_path.is_file() or path.is_symlink() or manifest_path.is_symlink():
        raise FileNotFoundError("A finalized existing formula example database and manifest are required")
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Formula example cache has an active transaction sidecar")
    entity = _file_entity(path)
    manifest = json.loads(manifest_path.read_text())
    provenance = manifest.get("provenance", {})
    source_config, source_audit = provenance.get("config", {}), provenance.get("audit", {})
    if (manifest.get("version") != FORMULA_PIPELINE_VERSION
            or provenance.get("version") != FORMULA_PIPELINE_VERSION
            or manifest.get("development_smoke_limit") is not None
            or source_config.get("smoke_seconds") is not None
            or provenance.get("raw_sha256") != store.manifest["raw_sha256"]):
        raise ValueError("Formula example cache is incomplete, smoke-only, or bound to different raw data")
    for key in ("excluded_training_folds", "training_row_ids_sha256", "training_molecules",
                "training_spectra", "train_indices_sha256", "metadata_sha256"):
        if key not in audit or source_audit.get(key) != audit[key]:
            raise ValueError("Formula example cache audited supervision differs: " + key)
    missing = set(_PREPARATION_FIELDS) - set(source_config)
    if missing:
        raise ValueError("Formula example manifest lacks preparation semantics")
    changed = {key: source_config[key] for key in _PREPARATION_FIELDS
               if getattr(config, key) != source_config[key]}
    if changed and not adopt_cache_preparation:
        raise ValueError("Requested formula preparation differs from the immutable existing cache")
    effective = replace(config, **changed, bounds_from_training=False)
    effective.validate()
    if sha256_file(path) != manifest.get("sqlite_sha256") or _file_entity(path) != entity:
        raise ValueError("Formula example database changed or its digest differs")
    connection = sqlite3.connect("file:" + quote(str(path.resolve()), safe="/") + "?mode=ro&immutable=1", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        columns = [row[1] for row in connection.execute("PRAGMA table_info(examples)")]
        if columns != ["key", "row_ids", "formula_keys", "features", "target", "weight", "status", "diagnostics"]:
            raise ValueError("Unsupported formula example database schema")
        by_key = {molecule.key: molecule for molecule in molecules}
        if len(by_key) != len(molecules):
            raise ValueError("Audited formula molecule keys must be unique")
        seen, eligible, used_spectra, statuses = set(), [], set(), Counter()
        for key, serialized_rows, target, status in connection.execute(
                "SELECT key,row_ids,target,status FROM examples ORDER BY key"):
            if key in seen or key not in by_key:
                raise ValueError("Cached formula molecule is duplicated or outside audited training")
            seen.add(key)
            rows = json.loads(serialized_rows)
            if (not isinstance(rows, list) or not rows or len(set(rows)) != len(rows)
                    or any(type(row) is not int for row in rows)
                    or not set(rows).issubset(by_key[key].row_ids)):
                raise ValueError("Cached formula spectra exceed audited molecular rows")
            statuses[status] += 1
            if status == "ok" and type(target) is int and target >= 0:
                eligible.append(key)
                used_spectra.update(rows)
        if seen != set(by_key) or not eligible:
            raise ValueError("Formula cache does not cover the complete audited molecule set or has no eligible truths")
        binding = {"version": STAGE4_FORMULA_VERSION,
            "example_manifest_sha256": sha256_file(manifest_path),
            "sqlite_sha256": manifest["sqlite_sha256"], "sqlite_entity": list(entity),
            "eligible_pool_sha256": _pool_digest(eligible), "eligible_training_molecules": len(eligible),
            "audited_training_molecules": len(molecules),
            "not_optimized_due_to_independent_universe_miss_or_failure": len(molecules) - len(eligible),
            "eligible_observed_spectra": len(used_spectra), "cache_status_counts": dict(statuses),
            "adopted_preparation_fields": changed,
            "spectrum_selection": "unchanged cache-bound observed row sets; no mismatched spectrum rotation",
            "truth_candidate_injection": False, "legacy_cache_modified": False}
        return connection, eligible, effective, binding
    except BaseException:
        connection.close()
        raise


def _check_training_rows(rows, molecule_by_key):
    """Validate the supervised match already made by independent generation."""
    for row in rows:
        molecule = molecule_by_key.get(row[0])
        if molecule is None or row[6] != "ok" or type(row[4]) is not int or row[4] < 0:
            raise ValueError("Invalid formula optimization example")
        formulas = json.loads(row[2])
        if row[4] >= len(formulas) or not set(json.loads(row[1])).issubset(molecule.row_ids):
            raise ValueError("Formula target/spectrum alignment differs from audited training")
        if formula_counts(formulas[row[4]]) != formula_counts(molecule.formula):
            raise ValueError("Cached formula target is not the audited training formula")


def _cursor_config(config, pool_size):
    from src.pipeline.stage4_training import validate_epoch_cursor
    batches = math.ceil(pool_size / config.batch_size)
    return validate_epoch_cursor, batches


def _save_state(path, model, optimizer, config, binding, progress, history, epochs, *, device):
    import torch
    state = {"kind": "stage4_formula_optimizer_resume", "version": STAGE4_FORMULA_VERSION,
        "formula": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": _semantic_config(config), "training_provenance": binding,
        "progress": dict(progress), "history": history, "completed_epochs": epochs,
        "execution_mode": "cuda_bf16" if device == "cuda" else "local_cpu_fixture",
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if device == "cuda" else []}
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def _restore_state(path, model, optimizer, config, binding, *, pool_size, device):
    import torch
    validator, batches = _cursor_config(config, pool_size)
    if not Path(path).exists():
        return {"phase_index": 0, "epoch_index": 0, "next_batch": 0, "optimizer_steps": 0}, [], []
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("kind") != "stage4_formula_optimizer_resume"
            or state.get("version") != STAGE4_FORMULA_VERSION
            or state.get("config") != _semantic_config(config)
            or state.get("training_provenance") != binding
            or state.get("execution_mode") != ("cuda_bf16" if device == "cuda" else "local_cpu_fixture")):
        raise ValueError("Stage4 formula resume configuration/provenance/mode differs")
    progress = validator(state.get("progress", {}), phase_epochs=[config.epochs], batches_per_epoch=[batches])
    epochs = state.get("completed_epochs", [])
    expected = config.epochs if progress["phase_index"] == 1 else progress["epoch_index"]
    if len(epochs) != expected or any(row.get("molecules_optimized") != pool_size for row in epochs):
        raise ValueError("Stage4 formula resume epoch coverage is incomplete")
    model.load_state_dict(state["formula"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.random.set_rng_state(state["torch_rng_state"])
    if state["cuda_rng_state"]:
        if device != "cuda" or not torch.cuda.is_available():
            raise ValueError("CUDA formula state cannot resume as a CPU fixture")
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    return progress, state["history"], epochs


def execute_formula_epochs(model, optimizer, connection, pool_keys, molecules, store, config, output,
                           binding, *, device="cuda", stop_after_steps=None):
    """Shared real epoch loop; CPU mode is an explicitly labelled unit fixture.

    ``stop_after_steps`` is only a development interruption hook. A partial run
    can never satisfy the formal completion predicate.
    """
    from src.pipeline.stage4_training import epoch_index_batches
    import torch
    if device not in ("cpu", "cuda"):
        raise ValueError("Formula epoch device must be cpu or cuda")
    config.validate(formal=device == "cuda" and config.smoke_seconds is None)
    if not pool_keys or len(set(pool_keys)) != len(pool_keys) or list(pool_keys) != sorted(pool_keys):
        raise ValueError("Formula epoch pool must be nonempty, unique, and stably sorted")
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 0):
        raise ValueError("Invalid development interruption step")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / ("formula_smoke_training_state.pt" if config.smoke_seconds is not None else "formula_training_state.pt")
    progress, history, epochs = _restore_state(state_path, model, optimizer, config, binding,
                                               pool_size=len(pool_keys), device=device)
    initial_steps, started = progress["optimizer_steps"], time.monotonic()
    validator, batches = _cursor_config(config, len(pool_keys))
    molecule_by_key = {molecule.key: molecule for molecule in molecules}
    model.train()
    while progress["phase_index"] == 0:
        epoch, start_batch = progress["epoch_index"], progress["next_batch"]
        interrupted = False
        for batch_number, indices in enumerate(epoch_index_batches(len(pool_keys), config.batch_size,
                seed=config.epoch_seed, epoch=epoch, phase="formula_train", start_batch=start_batch), start=start_batch):
            if ((stop_after_steps is not None and progress["optimizer_steps"] >= stop_after_steps)
                    or (config.smoke_seconds is not None and time.monotonic() - started >= config.smoke_seconds)):
                interrupted = True
                break
            rows = [connection.execute("SELECT * FROM examples WHERE key=?", (pool_keys[index],)).fetchone() for index in indices]
            if any(row is None for row in rows):
                raise ValueError("A bound formula optimization example disappeared")
            _check_training_rows(rows, molecule_by_key)
            inputs = store.collate([json.loads(row[1]) for row in rows], device=device)
            features, mask, targets = _batch_features(rows, device)
            loss = formula_optimization_step(model, optimizer, inputs, features, mask, targets, bf16=device == "cuda")
            progress["optimizer_steps"] += 1
            progress["next_batch"] = batch_number + 1
            if batch_number + 1 == batches:
                epochs.append({"epoch": epoch, "molecules_optimized": len(pool_keys),
                    "optimizer_batches": batches, "tail_batch_size": len(indices),
                    "eligible_pool_sha256": _pool_digest(pool_keys), "replacement_sampling": False})
                progress.update(epoch_index=epoch + 1, next_batch=0)
                if epoch + 1 == config.epochs:
                    progress.update(phase_index=1, epoch_index=0)
            progress = validator(progress, phase_epochs=[config.epochs], batches_per_epoch=[batches])
            if progress["optimizer_steps"] == 1 or progress["optimizer_steps"] % 20 == 0 or batch_number + 1 == batches:
                history.append({"optimizer_step": progress["optimizer_steps"], "epoch": epoch,
                    "batch": batch_number, "batch_molecules": len(indices), "loss": loss})
            if progress["optimizer_steps"] % config.checkpoint_interval == 0 or batch_number + 1 == batches:
                _save_state(state_path, model, optimizer, config, binding, progress, history, epochs, device=device)
                write_json(output / "formula_training_progress.json", {"version": STAGE4_FORMULA_VERSION,
                    **progress, "target_epochs": config.epochs, "eligible_training_molecules": len(pool_keys),
                    "completed_epochs": len(epochs), "loss": loss, "complete": False})
        if interrupted:
            break
    _save_state(state_path, model, optimizer, config, binding, progress, history, epochs, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    complete = (progress["phase_index"] == 1 and len(epochs) == config.epochs
                and progress["optimizer_steps"] == batches * config.epochs)
    return {"progress": progress, "completed_epochs": epochs, "history": history,
        "complete_schedule": complete,
        "formal_training_completed": complete and device == "cuda" and config.smoke_seconds is None,
        "resumed_from_step": initial_steps, "elapsed_seconds": time.monotonic() - started,
        "training_molecule_examples": (len(epochs) * len(pool_keys)
            + (progress["next_batch"] * config.batch_size if progress["phase_index"] == 0 else 0)),
        "eligible_training_molecules": len(pool_keys), "target_epochs": config.epochs,
        "actual_batch_size": config.batch_size, "execution_mode": "cuda_bf16" if device == "cuda" else "local_cpu_fixture"}


def _initialize_from_formula(model, path, config, binding, example_manifest_sha256):
    """Warm-start only a final, identical-fold FormulaNet on identical data."""
    import torch
    path = Path(path)
    source = torch.load(path, map_location="cpu", weights_only=True)
    predictor = FormulaPredictor.from_checkpoint(path, device="cpu", require_formal=True)
    if (predictor.config.smoke_seconds is not None or source.get("optimizer_steps") != predictor.config.steps
            or "optimizer" in source or "progress" in source):
        raise ValueError("Formula warm-start requires complete final weights, not smoke/optimizer state")
    bound = source["training_provenance"]
    for key in ("excluded_training_folds", "train_indices_sha256", "metadata_sha256",
                "raw_train_sha256", "observed_cache_manifest_sha256"):
        if bound.get(key) != binding.get(key):
            raise ValueError("Formula warm-start must have the identical held-out fold and data: " + key)
    audit_path = path.parent / "formula_training_audit.json"
    if not audit_path.is_file() or sha256_file(audit_path) != bound["training_audit_sha256"]:
        raise ValueError("Formula warm-start actual audit hash differs")
    audit = json.loads(audit_path.read_text())
    if audit.get("train_indices_sha256") != binding["train_indices_sha256"]:
        raise ValueError("Formula warm-start supervised row binding differs")
    if source.get("formula_examples_manifest_sha256") != example_manifest_sha256:
        raise ValueError("Formula warm-start was trained against a different example cache")
    if any(getattr(predictor.config, key) != getattr(config, key) for key in _ARCHITECTURE_FIELDS):
        raise ValueError("Formula warm-start architecture differs")
    if any(not torch.isfinite(tensor).all() for tensor in predictor.model.state_dict().values()):
        raise ValueError("Formula warm-start contains nonfinite model parameters")
    model.load_state_dict(predictor.model.state_dict(), strict=True)
    return {"checkpoint_sha256": sha256_file(path), "scope": "identical_audited_fold_and_example_cache"}


def _completed_formula_report(output, config, binding, *, pool_size):
    """Reuse a genuinely complete result without rewriting its weight bytes."""
    import torch
    output = Path(output)
    checkpoint, report_path = output / "formula_weights.pt", output / "formula_training_report.json"
    if not checkpoint.exists() and not report_path.exists():
        return None
    if not checkpoint.is_file() or not report_path.is_file():
        raise FileExistsError("Preserve partial final FormulaNet artifacts; a matching weights/report pair is required")
    report = json.loads(report_path.read_text())
    stored = Stage4FormulaTrainingConfig(**report.get("stage4_config", {}))
    validator, batches = _cursor_config(config, pool_size)
    progress = validator(report.get("progress", {}), phase_epochs=[config.epochs], batches_per_epoch=[batches])
    if (report.get("stage4_training_version") != STAGE4_FORMULA_VERSION
            or report.get("formal_training_completed") is not True or progress["phase_index"] != 1
            or report.get("training_provenance") != binding or _semantic_config(stored) != _semantic_config(config)
            or report.get("eligible_training_molecules") != pool_size
            or report.get("completed_molecular_epochs") != config.epochs
            or sha256_file(checkpoint) != report.get("checkpoint_sha256")):
        raise ValueError("Completed FormulaNet report/configuration/provenance differs")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload.get("formal_training_completed") is not True
            or payload.get("training_provenance") != binding
            or payload.get("optimizer_steps") != batches * config.epochs
            or payload.get("stage4_training_version") != STAGE4_FORMULA_VERSION):
        raise ValueError("Completed FormulaNet weight payload disagrees with the actual epoch report")
    return {**report, "reused_completed_checkpoint": True}


def train_stage4_formula_fold(raw_train, metadata, fold_dir, store_dir, output, config=None, *,
        examples_dir=None, universe_cache_path=None, identity_cache_path=None, require_resume=False,
        init_checkpoint=None, init_spectrum_checkpoint=None, adopt_cache_preparation=True, allow_prepare=False,
        shared_examples=False):
    """Train actual CUDA BF16 epochs, reusing frozen examples and observed data."""
    import torch
    cfg = config or Stage4FormulaTrainingConfig()
    cfg.validate(formal=cfg.smoke_seconds is None)
    if init_checkpoint is not None and init_spectrum_checkpoint is not None:
        raise ValueError("Choose a full FormulaNet initialization or a retriever spectrum initialization")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage4 FormulaNet training requires an actual CUDA BF16 GPU")
    molecules, audit = audit_formula_training(metadata, fold_dir, identity_cache_path=identity_cache_path)
    if cfg.bounds_from_training:
        cfg = replace(cfg, max_counts=derive_training_bounds(molecules, cfg.training_bound_margin), bounds_from_training=False)
    audit["formula_bound_source"] = "immutable_existing_cache" if examples_dir is not None else "requested_configuration"
    store = ObservedSpectrumStore(store_dir, verify_hashes=True)
    if store.manifest["raw_sha256"] != sha256_file(raw_train):
        raise ValueError("Stage4 formula raw/cache provenance differs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit, provenance = bind_formula_training_audit(molecules, audit, metadata, fold_dir, output, store=store)
    examples_dir = Path(examples_dir) if examples_dir is not None else output / "examples"
    if shared_examples:
        from src.pipeline.stage4_shared_formula_cache import open_verified_shared_formula_examples
        connection, keys, cfg, cache_binding = open_verified_shared_formula_examples(
            examples_dir, molecules, audit, store, cfg)
    elif not (examples_dir / "formula_examples_manifest.json").is_file():
        if not allow_prepare:
            raise FileNotFoundError("Existing formula examples are required; new preparation was not authorized")
        if cfg.smoke_seconds is not None:
            raise ValueError("Prepare complete formula examples separately before a bounded GPU smoke")
        precursor = ObservedPrecursorTable(raw_train)
        prepare_formula_training_cache(molecules, store, precursor, examples_dir,
                                       FormulaTrainingConfig(**_plain_config(cfg)), audit,
                                       universe_cache_path=universe_cache_path)
    if not shared_examples:
        connection, keys, cfg, cache_binding = open_verified_formula_examples(examples_dir, molecules, audit, store, cfg,
            adopt_cache_preparation=adopt_cache_preparation)
    try:
        cfg = replace(cfg, steps=math.ceil(len(keys) / cfg.batch_size) * cfg.epochs)
        # Device/inode identifiers and request-to-cache adoption are runtime
        # observations, not portable supervision semantics. Verified hashes
        # keep resumes valid after moving the same persistent volume to a GPU.
        portable_cache_binding = {key: value for key, value in cache_binding.items()
                                  if key not in ("sqlite_entity", "adopted_preparation_fields")}
        provenance = {**provenance, "stage4_formula_cache_binding": portable_cache_binding}
        write_json(output / "stage4_formula_cache_binding.json", cache_binding)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        model = _model(cfg).cuda().train()
        initialization_manifest = cache_binding["example_manifest_sha256"]
        if shared_examples and init_checkpoint is not None:
            from src.pipeline.stage4_shared_formula_cache import legacy_shared_warmstart_manifest
            initialization_manifest = legacy_shared_warmstart_manifest(cache_binding, init_checkpoint)
        initialization = (_initialize_from_formula(model, init_checkpoint, cfg, provenance,
            initialization_manifest) if init_checkpoint is not None else None)
        if initialization is not None and shared_examples:
            initialization = {**initialization, "scope": "identical_audited_fold_and_preparation_with_new_compact_shared_view",
                "legacy_example_manifest_sha256": initialization_manifest,
                "new_shared_view_manifest_sha256": cache_binding["example_manifest_sha256"],
                "historical_examples_restored_byte_identically": False}
        if initialization is not None:
            provenance = {**provenance, "formula_initialization": initialization}
        spectrum_initialization = None
        if init_spectrum_checkpoint is not None:
            spectrum_initialization = _initialize_formula_spectrum(model, init_spectrum_checkpoint, cfg,
                provenance, metadata_path=metadata, raw_train_path=raw_train,
                observed_cache_manifest_path=store.root / "manifest.json",
                target_row_ids=(row for molecule in molecules for row in molecule.row_ids),
                cv_root=Path(fold_dir).parent)
            provenance = {**provenance, "spectrum_initialization": spectrum_initialization}
        state_path = output / ("formula_smoke_training_state.pt" if cfg.smoke_seconds is not None else "formula_training_state.pt")
        existing = _completed_formula_report(output, cfg, provenance, pool_size=len(keys))
        if existing is not None:
            return existing
        if require_resume and not state_path.is_file():
            raise FileNotFoundError("Requested Stage4 formula optimizer resume state is missing")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        result = execute_formula_epochs(model, optimizer, connection, keys, molecules, store, cfg, output,
                                         provenance, device="cuda")
        if shared_examples:
            from src.pipeline.stage4_shared_formula_cache import verify_shared_formula_entities
            verify_shared_formula_entities(cache_binding)
        elif _file_entity(examples_dir / "formula_examples.sqlite") != tuple(cache_binding["sqlite_entity"]):
            raise ValueError("Immutable formula example cache changed during optimization")
        completed = result["formal_training_completed"]
        checkpoint = output / ("formula_weights.pt" if completed else "formula_smoke_weights.pt")
        payload = {"formula": model.state_dict(), "version": FORMULA_PIPELINE_VERSION,
            "stage4_training_version": STAGE4_FORMULA_VERSION, "config": _plain_config(cfg),
            "stage4_config": asdict(cfg), "audit": audit, "training_provenance": provenance,
            "formula_examples_manifest_sha256": cache_binding["example_manifest_sha256"],
            "fold": int(Path(fold_dir).name.rsplit("_", 1)[1]),
            "excluded_training_folds": audit["excluded_training_folds"],
            "formal_training_completed": completed, "optimizer_steps": result["progress"]["optimizer_steps"],
            "precision": "bf16", "completed_molecular_epochs": len(result["completed_epochs"])}
        if spectrum_initialization is not None:
            payload["init_spectrum_checkpoint_sha256"] = spectrum_initialization["checkpoint_sha256"]
        temporary = checkpoint.with_suffix(".partial")
        torch.save(payload, temporary)
        temporary.replace(checkpoint)
        report = {key: value for key, value in payload.items() if key != "formula"}
        report.update(**result, kind="stage4_formula_epoch_training" if completed else "stage4_formula_gpu_smoke",
            formula_model_trained=result["progress"]["optimizer_steps"] > 0,
            full_five_fold_cv_completed=False, gpu_name=torch.cuda.get_device_name(),
            actual_optimizer_steps=result["progress"]["optimizer_steps"],
            optimization_epoch_scope="all audited molecules whose independent universe already contains their training formula",
            sampling_strategy="uniform_no_replacement_eligible_molecules",
            legacy_example_sampling_weights_used=False,
            full_audited_training_molecule_coverage=(len(keys) == len(molecules)),
            training_candidate_coverage=cache_binding, checkpoint_sha256=sha256_file(checkpoint),
            checkpoint_path=str(checkpoint))
        write_json(output / ("formula_training_report.json" if completed else "formula_smoke_training_report.json"), report)
        write_json(output / "formula_training_progress.json", {**result["progress"],
            "completed_epochs": len(result["completed_epochs"]), "target_epochs": cfg.epochs,
            "eligible_training_molecules": len(keys), "complete": completed})
        return report
    finally:
        connection.close()


def main(argv=None):
    """Explicit CUDA entry point; a local CPU test cannot publish formal weights."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "fold-dir", "store-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("config", "examples-dir", "universe-cache-path", "identity-cache-path",
                 "init-checkpoint", "init-spectrum-checkpoint"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--require-resume", action="store_true")
    parser.add_argument("--allow-prepare", action="store_true")
    parser.add_argument("--strict-cache-preparation", action="store_true")
    parser.add_argument("--shared-examples", action="store_true", help="Use an explicitly frozen Stage4 compact shared-universe view")
    args = parser.parse_args(argv)
    config = Stage4FormulaTrainingConfig(**json.loads(args.config.read_text())) if args.config else None
    report = train_stage4_formula_fold(args.raw_train, args.metadata, args.fold_dir, args.store_dir,
        args.output, config, examples_dir=args.examples_dir, universe_cache_path=args.universe_cache_path,
        identity_cache_path=args.identity_cache_path, require_resume=args.require_resume,
        init_checkpoint=args.init_checkpoint, init_spectrum_checkpoint=args.init_spectrum_checkpoint,
        adopt_cache_preparation=not args.strict_cache_preparation, allow_prepare=args.allow_prepare,
        shared_examples=args.shared_examples)
    print(json.dumps({key: report[key] for key in ("kind", "formal_training_completed", "optimizer_steps",
        "completed_molecular_epochs", "actual_batch_size", "eligible_training_molecules", "checkpoint_sha256")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
