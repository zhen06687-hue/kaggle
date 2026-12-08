"""Same-fold Stage4 warm starts with an explicit, audited 80/20 Stage5 recipe.

This is a new fine-tuning experiment, not a relabelled Stage4 checkpoint. An
epoch is one pass over public/NP spectrum windows plus one Enveda-180 window
presentation per four such windows. Repeated/subsampled domain windows are
reported honestly; this is not a claim to cover every Enveda observation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np

from src.pipeline.stage4_training import TrainingWindow, _seed

FORMAT = "casmi26-stage5-np-finetune-v1"
PUBLIC_SOURCES = frozenset({"riken", "gnps", "massbank", "mona"})
NP_MEMBERSHIP_SOURCES = ("coconut", "lotus", "npatlas", "hmdb")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


@dataclass
class Stage5RetrieverTrainingConfig:
    batch_size: int = 160
    epochs: int = 3
    learning_rate: float = 5e-5
    minimum_learning_rate: float = 5e-6
    natural_fraction: float = .8
    max_spectra: int = 8
    hard_negatives: int = 15
    hard_weight: float = 1.
    fingerprint_weight: float = 1.5
    fingerprint_pos_weight: float = 30.
    fingerprint_bce_weight: float = 1.25
    fingerprint_tanimoto_weight: float = 1.
    fingerprint_cosine_weight: float = 1.5
    seed: int = 42
    d_model: int = 512
    spectrum_layers: int = 6
    graph_cache_size: int = 300000
    graph_disk_cache: str | None = None
    checkpoint_interval: int = 100
    progress_interval: int = 20
    gradient_probe_interval: int = 100
    diagnostic_batch_size: int = 16
    smoke_steps: int | None = None
    smoke_seconds: float | None = None

    def validate(self):
        ints = (self.batch_size, self.epochs, self.max_spectra, self.hard_negatives,
            self.seed, self.d_model, self.spectrum_layers, self.graph_cache_size,
            self.checkpoint_interval, self.progress_interval,
            self.gradient_probe_interval, self.diagnostic_batch_size)
        if (any(type(v) is not int for v in ints) or self.batch_size < 5
                or self.batch_size % 5 or not 2 <= self.epochs <= 3
                or self.natural_fraction != .8 or not 1 <= self.max_spectra <= 16
                or self.hard_negatives < 0 or self.d_model < 8 or self.d_model % 8
                or min(self.spectrum_layers, self.graph_cache_size,
                    self.checkpoint_interval, self.progress_interval,
                    self.gradient_probe_interval, self.diagnostic_batch_size) < 1):
            raise ValueError("Stage5 requires 2..3 epochs, exact 80/20 batches, and valid resource sizes")
        if (not 0 < self.minimum_learning_rate <= self.learning_rate <= 5e-5
                or any(not math.isfinite(v) or v < 0 for v in (
                    self.hard_weight, self.fingerprint_weight, self.fingerprint_pos_weight,
                    self.fingerprint_bce_weight, self.fingerprint_tanimoto_weight,
                    self.fingerprint_cosine_weight))
                or min(self.fingerprint_weight, self.fingerprint_pos_weight) <= 0
                or self.fingerprint_bce_weight + self.fingerprint_tanimoto_weight + self.fingerprint_cosine_weight <= 0):
            raise ValueError("Invalid fixed Stage5 small-LR/fingerprint recipe")
        if self.smoke_steps is not None and (type(self.smoke_steps) is not int or self.smoke_steps < 1):
            raise ValueError("Smoke steps must be positive")
        if self.smoke_seconds is not None and not 0 < self.smoke_seconds <= 180:
            raise ValueError("Smoke is limited to 180 optimization seconds")


def cosine_learning_rate(step, total_steps, maximum=5e-5, minimum=5e-6):
    if (type(step) is not int or type(total_steps) is not int or total_steps < 1
            or not 0 <= step < total_steps or not 0 < minimum <= maximum):
        raise ValueError("Invalid cosine schedule")
    fraction = step / max(1, total_steps - 1)
    return minimum + .5 * (maximum - minimum) * (1 + math.cos(math.pi * fraction))


def _source(row):
    return str(row.get("ingest_lib", "")).strip().lower().replace("_", "-")


def build_stage5_pool(molecules, metadata_rows, *, np_membership_keys, excluded_keys=()):
    """Select only already fold-audited rows; public source != proof of pure NP.

    Pluskal is admitted only by a separately bound COCONUT/LOTUS/NPAtlas/HMDB
    identity membership. Official Enveda-NP examples must still be in-fold.
    """
    from src.pipeline.stage3 import TrainingMolecule
    by_row = {}
    for row in metadata_rows:
        rid = row["row_id"]
        if type(rid) is not int or rid in by_row:
            raise ValueError("Metadata row IDs must be unique integers")
        by_row[rid] = row
    excluded, np_keys = set(excluded_keys), set(np_membership_keys)
    if excluded.intersection(m.key for m in molecules):
        raise ValueError("An outer validation IK14 occurs in the supplied training pool")
    result, counts, dropped = [], Counter(), Counter()
    for original in molecules:
        natural, domain = [], []
        for rid in original.row_ids:
            if rid not in by_row:
                raise ValueError("Audited training observation missing from metadata")
            row = by_row[rid]
            if row.get("is_clean") is not True:
                raise ValueError("Unclean spectrum entered an audited Stage5 training pool")
            source = _source(row)
            is_domain = source == "enveda-180" and bool(re.search(
                r"tims[\s_-]*tof", str(row.get("instrument_type", "")), re.I))
            is_natural = (source in PUBLIC_SOURCES or source == "enveda-np-examples"
                or source == "pluskal-ms2" and original.key in np_keys)
            if is_natural:
                natural.append(rid)
                counts["public_np:" + source] += 1
            elif is_domain:
                domain.append(rid)
                counts["enveda180_timstof"] += 1
            else:
                dropped[source] += 1
        rows = sorted(set(natural + domain))
        if rows:
            result.append(TrainingMolecule(original.key, original.smiles, rows,
                sorted(domain), sorted(natural), original.exact_mass, original.formula))
    if not result or not any(m.natural_row_ids for m in result) or not any(m.domain_row_ids for m in result):
        raise ValueError("Stage5 needs both reviewed public/NP and Enveda-180 timsTOF pools")
    return result, {"eligible_molecules": len(result),
        "eligible_spectra": sum(len(m.row_ids) for m in result),
        "source_spectrum_counts": dict(sorted(counts.items())),
        "excluded_source_spectrum_counts": dict(sorted(dropped.items())),
        "public_sources_are_not_all_proven_natural_products": True,
        "pluskal_requires_external_np_metabolite_membership": True,
        "outer_identity_overlap": 0,
        "sampling_epoch": "all_public_np_windows_once_plus_one_domain_window_per_four",
        "all_enveda180_rows_per_epoch_guaranteed": False}


def load_np_membership(candidate_db, requested_keys):
    """Read only fixed public NP/metabolite flags, never train bit or labels."""
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    from src.retrieval.candidate_db import SOURCE_FLAGS
    root = Path(candidate_db)
    verifier = OnceSHA256Verifier()
    manifest, manifest_sha = verifier.manifest(root / "manifest.json")
    arrays = {}
    for name in ("keys.npy", "source_flags.npy"):
        info = manifest["files"][name]
        verifier.verify(root / name, info["sha256"], expected_bytes=info.get("bytes", info.get("size_bytes")))
        arrays[name] = np.load(root / name, mmap_mode="r", allow_pickle=False)
    keys, flags = arrays["keys.npy"], arrays["source_flags.npy"]
    if len(keys) != len(flags):
        raise ValueError("NP membership catalogue arrays are misaligned")
    mask = sum(SOURCE_FLAGS[name] for name in NP_MEMBERSHIP_SOURCES)
    wanted, found = set(requested_keys), set()
    for start in range(0, len(keys), 65536):
        block = keys[start:start + 65536]
        for value, flag in zip(block, flags[start:start + len(block)]):
            key = bytes(value).rstrip(b"\0").decode() if isinstance(value, (bytes, np.bytes_)) else str(value)
            if int(flag) & mask and key in wanted:
                found.add(key)
    return found, {"candidate_manifest_sha256": manifest_sha,
        "membership_sources": list(NP_MEMBERSHIP_SOURCES), "source_mask": mask,
        "selected_keys_sha256": _digest(sorted(found)), "selected_keys": len(found),
        "train_bit_used": False, "integrity": verifier.report()}


def balanced_epoch_batches(molecules, cfg, epoch):
    """Deterministic public windows without replacement; domain cycling is explicit."""
    cfg.validate()
    natural, domain = [], []
    for index, molecule in enumerate(molecules):
        for group, rows in ((natural, molecule.natural_row_ids), (domain, molecule.domain_row_ids)):
            rows = sorted(rows)
            random.Random(_seed(cfg.seed, epoch, "stage5:" + molecule.key + (":np" if group is natural else ":domain"))).shuffle(rows)
            group.extend(TrainingWindow(index, tuple(rows[start:start + cfg.max_spectra]))
                for start in range(0, len(rows), cfg.max_spectra))
    if not natural or not domain:
        raise ValueError("Both Stage5 domain pools require nonempty spectrum windows")
    rng = random.Random(_seed(cfg.seed, epoch, "stage5-balanced"))
    # Buckets lower spectrum padding without changing the observation universe.
    natural.sort(key=lambda window: (len(window.row_ids), rng.random()))
    rng.shuffle(domain)
    n_natural = cfg.batch_size * 4 // 5
    chunks = [natural[start:start + n_natural] for start in range(0, len(natural), n_natural)]
    rng.shuffle(chunks)
    domain_cursor, batches = 0, []
    for chunk in chunks:
        n_domain = max(1, math.ceil(len(chunk) / 4))
        chosen = []
        for _ in range(n_domain):
            if domain_cursor and domain_cursor % len(domain) == 0:
                rng.shuffle(domain)
            chosen.append(domain[domain_cursor % len(domain)])
            domain_cursor += 1
        batch = [(w, "public_np") for w in chunk] + [(w, "enveda180") for w in chosen]
        rng.shuffle(batch)
        batches.append(batch)
    presentations = sum(map(len, batches))
    return batches, {"natural_windows": len(natural), "available_domain_windows": len(domain),
        "domain_window_presentations": domain_cursor,
        "domain_sampling_repeated_windows": max(0, domain_cursor - len(domain)),
        "domain_windows_not_presented": max(0, len(domain) - domain_cursor),
        "natural_fraction_actual": len(natural) / presentations,
        "window_presentations": presentations, "batches": len(batches),
        "natural_spectra": sum(len(w.row_ids) for w in natural),
        "public_np_all_rows_covered": True, "all_domain_rows_covered": domain_cursor >= len(domain)}


def implementation_binding():
    from src.utils.artifacts import sha256_file
    root = Path(__file__).resolve().parents[2]
    return {name: sha256_file(root / name) for name in (
        "src/pipeline/stage5_training.py", "src/pipeline/stage4_training.py",
        "src/pipeline/stage3.py", "src/data/stage3_graph_cache.py",
        "src/models/stage4_losses.py", "src/models/jestr_mist_retriever.py")}


def validate_stage5_parent(payload, report, audit, *, parent_sha256, fold, provenance,
                          source_root=None):
    """Verify complete real Stage4 evidence, original code, same fold and raw data."""
    from src.retrieval.stage4_embeddings import validate_formal_epoch_evidence
    from src.utils.artifacts import sha256_file
    parent_impl = payload.get("implementation_binding", {})
    if not parent_impl:
        raise ValueError("Stage4 parent lacks its original training implementation binding")
    if source_root is not None:
        for name, expected in parent_impl.items():
            path = Path(source_root) / name
            if Path(name).is_absolute() or ".." in Path(name).parts or sha256_file(path) != expected:
                raise ValueError("The frozen original Stage4 training source differs")
    evidence = validate_formal_epoch_evidence(payload, report, audit, fold=fold,
        checkpoint_sha256=parent_sha256, implementation_binding=parent_impl)
    parent = payload.get("training_provenance", {})
    required = ("excluded_training_folds", "train_indices_sha256", "metadata_sha256",
        "raw_train_sha256", "observed_cache_manifest_sha256")
    if any(parent.get(k) != provenance.get(k) for k in required):
        raise ValueError("Stage5 warm start must match its Stage4 parent fold and raw data")
    return {"parent_checkpoint_sha256": parent_sha256, "same_fold_and_data_verified": True,
        "stage4_formal_evidence": evidence, "stage4_implementation_binding": parent_impl,
        "frozen_parent_source_verified": source_root is not None,
        "external_pretrained_base_used": False, "existing_stage4_files_modified": False}


def validate_resume(state, *, config, provenance, parent, pool_sha256, binding, schedules):
    saved, actual = dict(state.get("config", {})), asdict(config)
    saved.pop("graph_disk_cache", None)
    actual.pop("graph_disk_cache", None)
    if (state.get("format") != FORMAT or saved != actual
            or state.get("training_provenance") != provenance
            or state.get("initialization") != parent or state.get("pool_sha256") != pool_sha256
            or state.get("implementation_binding") != binding):
        raise ValueError("Stage5 resume recipe/fold/parent/source/pool binding differs")
    cursor = state.get("training_progress", {})
    e, b, step = (cursor.get(k) for k in ("epoch_index", "next_batch", "optimizer_steps"))
    if (any(type(v) is not int or v < 0 for v in (e, b, step)) or e > config.epochs
            or e == config.epochs and b != 0
            or e < config.epochs and b >= len(schedules[e])
            or step != sum(len(s) for s in schedules[:e]) + b
            or len(state.get("epoch_coverage", [])) != e):
        raise ValueError("Stage5 resume cursor does not match exact consumed batches")
    for index, evidence in enumerate(state["epoch_coverage"]):
        expected = _epoch_evidence(schedules[index], index)
        if evidence != expected:
            raise ValueError("Stage5 resume completed epoch evidence differs")
    return cursor


def _epoch_evidence(schedule, epoch):
    rows, natural, domain = set(), [], []
    for batch in schedule:
        for window, source in batch:
            rows.update(window.row_ids)
            (natural if source == "public_np" else domain).append(window)
    return {"epoch": epoch + 1, "batches_completed": len(schedule),
        "natural_windows_presented": len(natural), "domain_windows_presented": len(domain),
        "spectrum_presentations": sum(len(w.row_ids) for w in natural + domain),
        "distinct_spectra_presented": len(rows),
        "window_schedule_sha256": _digest([[(w.molecule_index, w.row_ids, source)
            for w, source in batch] for batch in schedule]), "all_scheduled_batches_completed": True}


def validate_stage5_checkpoint(payload, report, *, checkpoint_sha256, fold):
    """A partial/smoke fine tune can never substitute for a completed Stage5 fold."""
    cfg = Stage5RetrieverTrainingConfig(**{k: v for k, v in payload.get("config", {}).items()
        if k in Stage5RetrieverTrainingConfig.__dataclass_fields__})
    cfg.validate()
    coverage = payload.get("stage5_epoch_coverage", [])
    targets = payload.get("stage5_epoch_targets", [])
    if (payload.get("stage5_format") != FORMAT or payload.get("formal_training_completed") is not True
            or report.get("formal_training_completed") is not True
            or cfg.smoke_steps is not None or cfg.smoke_seconds is not None
            or payload.get("training_provenance", {}).get("excluded_training_folds") != [fold]
            or report.get("training_provenance") != payload.get("training_provenance")
            or report.get("checkpoint_sha256") != checkpoint_sha256
            or report.get("config") != asdict(cfg)
            or len(coverage) != cfg.epochs or coverage != report.get("epoch_coverage")
            or len(targets) != cfg.epochs or targets != report.get("epoch_targets")
            or any(row.get("epoch") != i + 1 or row.get("all_scheduled_batches_completed") is not True
                   for i, row in enumerate(coverage))
            or report.get("optimizer_steps") != sum(r.get("batches_completed", -1) for r in coverage)
            or report.get("initialization") != payload.get("initialization")
            or payload.get("initialization", {}).get("same_fold_and_data_verified") is not True
            or not payload.get("initialization", {}).get("frozen_parent_source_verified")
            or payload.get("implementation_binding") != report.get("implementation_binding")
            or payload.get("pool_selection_audit_sha256") != report.get("pool_selection_audit_sha256")
            or report.get("pool_selection_audit_sha256") != _digest(report.get("pool_selection_audit"))
            or report.get("training_progress") != {"epoch_index": cfg.epochs, "next_batch": 0,
                "optimizer_steps": report.get("optimizer_steps")}):
        raise ValueError("Stage5 fold is incomplete, smoke-only, or has mismatched provenance")
    for evidence, target in zip(coverage, targets):
        if (evidence.get("batches_completed") != target.get("batches")
                or evidence.get("natural_windows_presented") != target.get("natural_windows")
                or evidence.get("domain_windows_presented") != target.get("domain_window_presentations")
                or target.get("public_np_all_rows_covered") is not True
                or target.get("window_presentations") != target.get("natural_windows", 0)
                    + target.get("domain_window_presentations", 0)
                or not .7 < target.get("natural_fraction_actual", 0) <= .8):
            raise ValueError("Stage5 epoch evidence does not match the registered source-balanced schedule")
    return {"stage5_completed_epochs": cfg.epochs, "optimizer_steps": report["optimizer_steps"],
        "parent_checkpoint_sha256": payload["initialization"]["parent_checkpoint_sha256"],
        "stage5_epoch_coverage_sha256": _digest(coverage), "same_fold_parent_verified": True}


def train_stage5_retriever(molecules, store, output, cfg, *, training_provenance,
        parent_checkpoint, parent_report, parent_audit, parent_source_root,
        pool_selection_audit, diagnostic_molecules=(), resume_path=None, parent_state=None):
    """Real CUDA BF16 fine tuning; preserved parent and independent optimizer state."""
    import torch
    from src.models.jestr_mist_retriever import (HierarchicalSpectrumEncoder, MolecularGraphEncoder,
        molecular_graph_batch, GRAPH_FEATURE_SCHEMA_VERSION, configure_molecular_graph_cache,
        configure_molecular_graph_disk_cache)
    from src.models.stage4_losses import stage4_retrieval_loss, fingerprint_gradient_probe
    from src.pipeline.stage3 import HardNegativeIndex, atomic_torch_save, write_json
    from src.pipeline.stage4_training import (_validate_molecules, _validate_provenance,
        _fingerprint_diagnostics, molecule_pool_sha256)
    from src.utils.artifacts import sha256_file
    cfg.validate()
    _validate_provenance(training_provenance, store)
    _validate_molecules(molecules, store.manifest["rows"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage5 formal fine tuning requires real CUDA BF16")
    output = Path(output).resolve()
    parent_checkpoint = Path(parent_checkpoint).resolve()
    if (output == parent_checkpoint.parent or output.is_relative_to(parent_checkpoint.parent)
            or parent_checkpoint.is_relative_to(output)):
        raise ValueError("Stage5 output must be disjoint from the preserved Stage4 parent")
    output.mkdir(parents=True, exist_ok=True)
    smoke = cfg.smoke_steps is not None or cfg.smoke_seconds is not None
    weight_path = output / ("smoke_weights.pt" if smoke else "retriever_weights.pt")
    state_path = output / ("smoke_training_state.pt" if smoke else "training_state.pt")
    if weight_path.exists() and resume_path is None:
        raise FileExistsError("Use explicit exact Stage5 resume; existing weights are protected")
    if parent_source_root is None:
        raise ValueError("Stage5 requires the frozen original Stage4 training source tree")
    payload = torch.load(parent_checkpoint, map_location="cpu", weights_only=True)
    initialization = validate_stage5_parent(payload, json.loads(Path(parent_report).read_text()),
        json.loads(Path(parent_audit).read_text()), parent_sha256=sha256_file(parent_checkpoint),
        fold=training_provenance["excluded_training_folds"][0], provenance=training_provenance,
        source_root=parent_source_root)
    if payload.get("graph_feature_schema") != GRAPH_FEATURE_SCHEMA_VERSION:
        raise ValueError("Stage4 parent graph schema differs")
    if (payload.get("config", {}).get("d_model", 512) != cfg.d_model
            or payload.get("config", {}).get("spectrum_layers", 6) != cfg.spectrum_layers):
        raise ValueError("Stage5 cannot change the parent encoder architecture")
    diagnostics = list(diagnostic_molecules)
    if set(m.key for m in diagnostics).intersection(m.key for m in molecules):
        raise ValueError("Diagnostic held-out identities overlap Stage5 training")
    train_rows = {r for m in molecules for r in m.row_ids}
    if train_rows.intersection(r for m in diagnostics for r in m.row_ids):
        raise ValueError("Diagnostic spectra overlap Stage5 training")
    schedules, targets = [], []
    for epoch in range(cfg.epochs):
        schedule, target = balanced_epoch_batches(molecules, cfg, epoch)
        schedules.append(schedule)
        targets.append(target)
    pool_sha, binding = molecule_pool_sha256(molecules), implementation_binding()
    pool_audit_sha, diagnostic_sha = _digest(pool_selection_audit), molecule_pool_sha256(diagnostics)
    configure_molecular_graph_cache(maxsize=cfg.graph_cache_size, preserve_existing=True)
    configure_molecular_graph_disk_cache(cfg.graph_disk_cache, read_only=True)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    spectrum = HierarchicalSpectrumEncoder(d_model=cfg.d_model, num_layers=cfg.spectrum_layers).cuda()
    molecular = MolecularGraphEncoder().cuda()
    spectrum.load_state_dict(payload["spectrum"], strict=True)
    molecular.load_state_dict(payload["molecular"], strict=True)
    parameters = list(spectrum.parameters()) + list(molecular.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate)
    initialization.update(optimizer_reused=False, parent_optimizer_preserved=True)
    if parent_state is not None:
        state = torch.load(parent_state, map_location="cpu", weights_only=True)
        if (state.get("format") != "casmi26-stage4-retriever-training-state-v1"
                or state.get("training_provenance") != payload.get("training_provenance")
                or state.get("training_progress", {}).get("phase_index") != 2):
            raise ValueError("Stage4 optimizer source is not the completed matching parent")
        for tower in ("spectrum", "molecular"):
            if set(state[tower]) != set(payload[tower]) or any(
                    not torch.equal(state[tower][k], payload[tower][k]) for k in payload[tower]):
                raise ValueError("Stage4 optimizer state weights differ from the warm-start checkpoint")
        optimizer.load_state_dict(state["optimizer"])
        initialization.update(optimizer_reused=True, parent_state_sha256=sha256_file(Path(parent_state)),
            parent_optimizer_steps=state["training_progress"]["optimizer_steps"])
        del state
    del payload
    progress = {"epoch_index": 0, "next_batch": 0, "optimizer_steps": 0}
    history, coverage, previous_elapsed = [], [], 0.
    rng = random.Random(cfg.seed)
    before = None
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        progress = validate_resume(state, config=cfg, provenance=training_provenance,
            parent=initialization, pool_sha256=pool_sha, binding=binding, schedules=schedules)
        if state.get("pool_selection_audit_sha256") != pool_audit_sha or state.get("diagnostic_pool_sha256") != diagnostic_sha:
            raise ValueError("Stage5 resume selection audit/diagnostics differs")
        spectrum.load_state_dict(state["spectrum"], strict=True)
        molecular.load_state_dict(state["molecular"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        rng.setstate(state["python_rng_state"])
        history, coverage, previous_elapsed = state["history"], state["epoch_coverage"], state["elapsed_seconds"]
        before = state["fingerprint_diagnostics_before"]
        del state
        # A repeated terminal pipeline invocation verifies and reuses bytes;
        # reserializing would invalidate already-produced embedding bindings.
        report_path = output / "training_report.json"
        if not smoke and progress["epoch_index"] == cfg.epochs and weight_path.is_file() and report_path.is_file():
            existing = json.loads(report_path.read_text())
            stored = torch.load(weight_path, map_location="cpu", weights_only=True)
            validate_stage5_checkpoint(stored, existing, checkpoint_sha256=sha256_file(weight_path),
                fold=training_provenance["excluded_training_folds"][0])
            if (existing.get("initialization") != initialization
                    or existing.get("implementation_binding") != binding
                    or existing.get("molecule_pool_sha256") != pool_sha
                    or existing.get("diagnostic_pool_sha256") != diagnostic_sha):
                raise ValueError("Completed Stage5 output differs from exact terminal resume")
            return {**existing, "reuse_verified_no_weight_rewrite": True}
    else:
        before = _fingerprint_diagnostics(spectrum, diagnostics, store, cfg)
    resumed_from = progress["optimizer_steps"]
    started = time.monotonic()
    negatives = HardNegativeIndex(molecules)
    total_steps = sum(map(len, schedules))

    def snapshot():
        atomic_torch_save({"format": FORMAT, "spectrum": spectrum.state_dict(),
            "molecular": molecular.state_dict(), "optimizer": optimizer.state_dict(),
            "config": asdict(cfg), "training_provenance": training_provenance,
            "initialization": initialization, "pool_sha256": pool_sha,
            "pool_selection_audit_sha256": pool_audit_sha, "implementation_binding": binding,
            "training_progress": dict(progress), "history": history, "epoch_coverage": coverage,
            "fingerprint_diagnostics_before": before, "diagnostic_pool_sha256": diagnostic_sha,
            "elapsed_seconds": previous_elapsed + time.monotonic() - started,
            "torch_rng_state": torch.get_rng_state(), "cuda_rng_states": torch.cuda.get_rng_state_all(),
            "python_rng_state": rng.getstate()}, state_path)

    stopped = False
    spectrum.train()
    molecular.train()
    for epoch in range(progress["epoch_index"], cfg.epochs):
        schedule = schedules[epoch]
        first = progress["next_batch"] if epoch == progress["epoch_index"] else 0
        for batch_index in range(first, len(schedule)):
            if ((cfg.smoke_steps is not None and progress["optimizer_steps"] >= cfg.smoke_steps)
                    or (cfg.smoke_seconds is not None and time.monotonic() - started >= cfg.smoke_seconds)):
                stopped = True
                break
            batch = schedule[batch_index]
            chosen = [window.molecule_index for window, _ in batch]
            inputs = store.collate([list(w.row_ids) for w, _ in batch], device="cuda")
            hard_ids = [negatives.sample(i, rng, count=cfg.hard_negatives) for i in chosen]
            unique = list(dict.fromkeys(chosen + [i for group in hard_ids for i in group]))
            positions = {index: i for i, index in enumerate(unique)}
            graph = molecular_graph_batch([molecules[i].smiles for i in unique], device="cuda")
            lr = cosine_learning_rate(progress["optimizer_steps"], total_steps,
                cfg.learning_rate, cfg.minimum_learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                spec, mol = spectrum(**inputs), molecular(**graph)
                positive = torch.tensor([positions[i] for i in chosen], device="cuda")
                maximum = max(map(len, hard_ids), default=0)
                hard = mol.new_zeros((len(chosen), maximum, mol.shape[-1]))
                hard_mask = torch.zeros((len(chosen), maximum), dtype=torch.bool, device="cuda")
                for row, ids in enumerate(hard_ids):
                    if ids:
                        hard[row, :len(ids)] = mol[[positions[i] for i in ids]]
                        hard_mask[row, :len(ids)] = True
                losses = stage4_retrieval_loss(spec["embedding"], mol[positive],
                    spec["fingerprint_logits"], graph["fingerprints"][positive],
                    identity_labels=torch.tensor(chosen, device="cuda"),
                    hard_negative_embeddings=hard if maximum else None,
                    hard_negative_mask=hard_mask if maximum else None, hard_weight=cfg.hard_weight,
                    fingerprint_weight=cfg.fingerprint_weight, pos_weight=cfg.fingerprint_pos_weight,
                    bce_weight=cfg.fingerprint_bce_weight,
                    tanimoto_weight=cfg.fingerprint_tanimoto_weight, cosine_weight=cfg.fingerprint_cosine_weight)
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError("Stage5 nonfinite loss; no successful state published")
            probe = fingerprint_gradient_probe(losses, spectrum.molecule_cls) if progress["optimizer_steps"] % cfg.gradient_probe_interval == 0 else {}
            losses["loss"].backward()
            head_norm = float(spectrum.fingerprint_head.weight.grad.float().norm())
            if not math.isfinite(head_norm) or head_norm == 0:
                raise RuntimeError("Fingerprint head lacks a finite nonzero measured gradient")
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            progress.update(epoch_index=epoch, next_batch=batch_index + 1,
                optimizer_steps=progress["optimizer_steps"] + 1)
            if progress["optimizer_steps"] % cfg.progress_interval == 0 or probe or batch_index + 1 == len(schedule):
                event = {"epoch": epoch + 1, "batch": batch_index + 1, "batches_in_epoch": len(schedule),
                    "optimizer_steps": progress["optimizer_steps"], "target_optimizer_steps": total_steps,
                    "learning_rate": lr, "actual_batch_size": len(batch),
                    "natural_windows": sum(source == "public_np" for _, source in batch),
                    "domain_windows": sum(source == "enveda180" for _, source in batch),
                    "fingerprint_head_gradient_l2_before_clipping": head_norm,
                    **probe, **{k: float(v.detach()) for k, v in losses.items()},
                    "elapsed_seconds": previous_elapsed + time.monotonic() - started,
                    "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
                history.append(event)
                write_json(output / "training_progress.json", event)
                print(json.dumps({"event": "stage5_np_finetune", **event}), flush=True)
            if progress["optimizer_steps"] % cfg.checkpoint_interval == 0 and batch_index + 1 < len(schedule):
                snapshot()
        if stopped:
            break
        coverage.append(_epoch_evidence(schedule, epoch))
        progress.update(epoch_index=epoch + 1, next_batch=0)
        snapshot()
    snapshot()
    torch.cuda.synchronize()
    after = _fingerprint_diagnostics(spectrum, diagnostics, store, cfg)
    complete = not smoke and not stopped and progress["epoch_index"] == cfg.epochs
    # Legacy two-tower loaders remain compatible; Stage5 completion is a separate
    # mandatory evidence block. These inherited phases were completed by parent.
    atomic_torch_save({"stage5_format": FORMAT, "spectrum": spectrum.state_dict(),
        "molecular": molecular.state_dict(), "config": asdict(cfg),
        "completed_phases": ["pretrain", "domain_finetune"] if complete else [],
        "formal_training_completed": complete, "training_provenance": training_provenance,
        "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
        "stage5_epoch_coverage": coverage, "stage5_epoch_targets": targets, "initialization": initialization,
        "pool_selection_audit_sha256": pool_audit_sha, "implementation_binding": binding}, weight_path)
    report = {"kind": FORMAT, "formal_training_completed": complete,
        "config": asdict(cfg), "training_provenance": training_provenance,
        "initialization": initialization, "pool_selection_audit": pool_selection_audit,
        "pool_selection_audit_sha256": pool_audit_sha, "molecule_pool_sha256": pool_sha,
        "training_molecules": len(molecules), "diagnostic_pool_sha256": diagnostic_sha,
        "epoch_targets": targets, "epoch_coverage": coverage, "training_progress": progress,
        "optimizer_steps": progress["optimizer_steps"], "resumed_from_steps": resumed_from,
        "fingerprint_diagnostics_before": before, "fingerprint_diagnostics_after": after,
        "diagnostics_used_for_weight_selection": False, "history": history,
        "checkpoint_sha256": sha256_file(weight_path), "implementation_binding": binding,
        "elapsed_seconds": previous_elapsed + time.monotonic() - started,
        "gpu_name": torch.cuda.get_device_name(), "actual_cuda": True, "precision": "bf16",
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "np2_cosine_target": .20, "np2_fingerprint_target": .12,
        "retrieval_targets_measured": False, "full_five_fold_cv_completed": False}
    if complete:
        validate_stage5_checkpoint(torch.load(weight_path, map_location="cpu", weights_only=True), report,
            checkpoint_sha256=report["checkpoint_sha256"], fold=training_provenance["excluded_training_folds"][0])
    write_json(output / ("smoke_report.json" if smoke else "training_report.json"), report)
    return report
