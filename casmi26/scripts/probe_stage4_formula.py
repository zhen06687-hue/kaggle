#!/usr/bin/env python3
"""One/two real B64 FormulaNet capacity steps, never a formal training result.

Select a heavy subset from the existing immutable, independently generated
formula examples. No universes or supervised labels are regenerated. The old
same-fold final FormulaNet initializes a new in-memory model; its files remain
untouched. Probe optimizer states use an isolated smoke-only output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

EXPECTED_FORMULA_SOURCE_SHA256 = "ff0d8b696ef5daf7dd83ecdac69cc2282d49b5c17a21d653ff03c799c23a6cd4"


def select_heavy_formula_keys(connection, eligible_keys, batch_size):
    """Force global candidate/spectrum maxima into one full, heavy GPU batch.

    The remaining slots maximize candidate-count × spectrum-count. No feature
    blobs, formulas or structural identities are returned in the public stats.
    At exactly one batch of keys, every optimizer step contains both maxima.
    """
    if type(batch_size) is not int or batch_size not in (64, 128):
        raise ValueError("Capacity probes require the actual configured batch64/128")
    eligible = set(eligible_keys)
    if len(eligible) < batch_size or len(eligible) != len(eligible_keys):
        raise ValueError("Need at least a full batch of distinct eligible audited molecules")
    best, max_candidates, max_spectra, seen = [], None, None, set()
    try:
        compact = connection.execute("SELECT 1 FROM main.sqlite_master WHERE type='table' AND name='labels'").fetchone()
        rows = connection.execute("SELECT key,candidate_count,spectrum_count FROM main.labels WHERE status='ok' AND target>=0" if compact else
            "SELECT key,json_array_length(formula_keys),json_array_length(row_ids) FROM examples WHERE status='ok' AND target>=0")
        numeric = True
    except sqlite3.OperationalError as error:
        if "no such function" not in str(error).lower():
            raise
        rows = connection.execute("SELECT key,formula_keys,row_ids FROM examples WHERE status='ok' AND target>=0")
        numeric = False
    for key, candidates, spectra in rows:
        if not numeric:
            candidates, spectra = len(json.loads(candidates)), len(json.loads(spectra))
        if (key not in eligible or key in seen or type(candidates) is not int or candidates < 1
                or type(spectra) is not int or spectra < 1):
            raise ValueError("Heavy probe scan differs from the bound eligible cache pool")
        seen.add(key)
        entry = (candidates * spectra, candidates, spectra, key)
        if len(best) < batch_size:
            heapq.heappush(best, entry)
        else:
            heapq.heappushpop(best, entry)
        candidate_entry, spectrum_entry = (candidates, spectra, key), (spectra, candidates, key)
        if max_candidates is None or candidate_entry > max_candidates:
            max_candidates = candidate_entry
        if max_spectra is None or spectrum_entry > max_spectra:
            max_spectra = spectrum_entry
    if seen != eligible:
        raise ValueError("Heavy probe did not scan every eligible training key")
    selected = {max_candidates[2], max_spectra[2]}
    for _, _, _, key in sorted(best, reverse=True):
        if len(selected) == batch_size:
            break
        selected.add(key)
    if len(selected) != batch_size:
        raise ValueError("Could not construct a complete distinct heavy batch")
    keys = sorted(selected)
    digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    return keys, {"selection": "top candidate_count*spectrum_count plus both global extrema",
        "eligible_molecules_scanned": len(seen), "selected_training_molecules": len(keys),
        "selected_key_list_sha256": digest, "maximum_candidates_in_eligible_cache": max_candidates[0],
        "maximum_spectra_in_eligible_cache": max_spectra[0],
        "one_full_batch_includes_both_global_maxima": True}


class _CapacityPeakPadding:
    """Add only masked zeros to stress the immutable observed-cache peak cap."""
    def __init__(self, store):
        self.store = store
        self.padded_batches = 0
        self.last_observed_peak_axis = None

    def collate(self, groups, *, device=None):
        import torch.nn.functional as functional
        inputs = self.store.collate(groups, device=device)
        cap = int(self.store.manifest["top_peaks"])
        original = int(inputs["mz"].shape[-1])
        if original > cap:
            raise ValueError("Observed spectra exceed their frozen cache peak cap")
        self.last_observed_peak_axis = original
        if original < cap:
            for name in ("mz", "intensity", "peak_mask"):
                inputs[name] = functional.pad(inputs[name], (0, cap - original), value=0)
            self.padded_batches += 1
        return inputs


def run_probe(args):
    started = time.monotonic()
    source_root = args.source_root.resolve()
    source = source_root / "src/pipeline/stage4_formula_training.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED_FORMULA_SOURCE_SHA256:
        raise ValueError("Frozen Stage4 FormulaNet source changed; review before probing")
    sys.path.insert(0, str(source_root))
    import torch
    from dataclasses import asdict, replace
    from src.pipeline.stage3 import ObservedSpectrumStore, write_json
    from src.pipeline.stage3_formula import audit_formula_training, bind_formula_training_audit, _model
    from src.pipeline.stage4_formula_training import (Stage4FormulaTrainingConfig,
        open_verified_formula_examples, execute_formula_epochs, _initialize_from_formula, _file_entity)
    from src.utils.artifacts import sha256_file
    cfg = Stage4FormulaTrainingConfig(**json.loads(args.config.read_text()))
    cfg.validate(formal=True)
    if cfg.batch_size not in (64, 128) or not 1 <= args.steps <= 2 or not 0 < args.gpu_budget_seconds <= 120:
        raise ValueError("Need batch64/128, one/two real optimizer steps, and <=120s loop budget")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A real selected CUDA BF16 GPU is required for this probe")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh isolated probe output; never reuse formal model directories")
    output.mkdir(parents=True, exist_ok=True)
    molecules, audit = audit_formula_training(args.metadata, args.fold_dir,
        identity_cache_path=args.identity_cache_path)
    store = ObservedSpectrumStore(args.store_dir, verify_hashes=True)
    if store.manifest["raw_sha256"] != sha256_file(args.raw_train):
        raise ValueError("Probe observed cache/raw training hashes differ")
    audit, provenance = bind_formula_training_audit(molecules, audit, args.metadata,
        args.fold_dir, output, store=store)
    if getattr(args, "shared_examples", False):
        from src.pipeline.stage4_shared_formula_cache import open_verified_shared_formula_examples
        connection, pool, cfg, cache = open_verified_shared_formula_examples(args.examples_dir, molecules, audit, store, cfg)
    else:
        connection, pool, cfg, cache = open_verified_formula_examples(args.examples_dir,
            molecules, audit, store, cfg, adopt_cache_preparation=False)
    original_database_sha = cache["sqlite_sha256"]
    report = {"status": "STAGE4_CF_CAPACITY_PROBE_RUNNING", "smoke_only": True,
        "release_eligible": False, "formal_training_completed": False,
        "formal_optimizer_resume_allowed": False, "batch_size_reduced": False,
        "requested_optimizer_steps": args.steps, "configured_batch_size": cfg.batch_size,
        "gpu_name": torch.cuda.get_device_name(), "precision": "bf16",
        "formula_source_sha256": EXPECTED_FORMULA_SOURCE_SHA256,
        "script_sha256": sha256_file(Path(__file__)), "existing_database_sha256": original_database_sha,
        "existing_example_manifest_sha256": cache["example_manifest_sha256"],
        "audited_full_fold_molecules": len(molecules), "full_eligible_fold_molecules": len(pool),
        "full_fold_training_performed": False, "five_fold_cv_completed": False,
        "truth_candidate_injection": False}
    try:
        selected, selection = select_heavy_formula_keys(connection, pool, cfg.batch_size)
        report["selection"] = selection
        cfg = replace(cfg, smoke_seconds=args.gpu_budget_seconds,
            steps=math.ceil(len(selected) / cfg.batch_size) * cfg.epochs)
        portable = {key: value for key, value in cache.items()
                    if key not in ("sqlite_entity", "adopted_preparation_fields")}
        provenance = {**provenance, "stage4_formula_cache_binding": portable,
            "capacity_probe_only": True, "probe_key_list_sha256": selection["selected_key_list_sha256"]}
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        model = _model(cfg).cuda().train()
        initialization_manifest = cache["example_manifest_sha256"]
        if getattr(args, "shared_examples", False):
            from src.pipeline.stage4_shared_formula_cache import legacy_shared_warmstart_manifest
            initialization_manifest = legacy_shared_warmstart_manifest(cache, args.init_checkpoint)
        initialization = _initialize_from_formula(model, args.init_checkpoint, cfg, provenance, initialization_manifest)
        if getattr(args, "shared_examples", False):
            initialization = {**initialization, "scope": "identical_audited_fold_and_preparation_with_new_compact_shared_view",
                "legacy_example_manifest_sha256": initialization_manifest,
                "new_shared_view_manifest_sha256": cache["example_manifest_sha256"],
                "historical_examples_restored_byte_identically": False}
        provenance["formula_initialization"] = initialization
        report["initialization"] = initialization
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        padded_store = _CapacityPeakPadding(store)
        torch.cuda.reset_peak_memory_stats()
        engine = execute_formula_epochs(model, optimizer, connection, selected, molecules, padded_store,
            cfg, output, provenance, device="cuda", stop_after_steps=args.steps)
        actual_steps = engine["progress"]["optimizer_steps"]
        if engine["formal_training_completed"] or (output / "formula_weights.pt").exists():
            raise RuntimeError("A capacity probe cannot create formal weights or completion")
        if getattr(args, "shared_examples", False):
            from src.pipeline.stage4_shared_formula_cache import verify_shared_formula_entities
            verify_shared_formula_entities(cache)
        else:
            database = Path(args.examples_dir) / "formula_examples.sqlite"
            if _file_entity(database) != tuple(cache["sqlite_entity"]):
                raise ValueError("Existing frozen formula database changed during the probe")
            for suffix in ("-wal", "-journal"):
                sidecar = Path(str(database) + suffix)
                if sidecar.exists() and sidecar.stat().st_size:
                    raise ValueError("Existing formula cache acquired an active writer during the probe")
        report.update(status="STAGE4_CF_CAPACITY_SMOKE_PASSED" if actual_steps == args.steps else
            "STAGE4_CF_CAPACITY_SMOKE_PARTIAL_BUDGET", actual_optimizer_steps=actual_steps,
            all_requested_steps_executed=actual_steps == args.steps,
            optimizer_loop_seconds=engine["elapsed_seconds"],
            optimizer_loop_seconds_per_completed_step=(engine["elapsed_seconds"] / actual_steps if actual_steps else None),
            loop_timing_scope="actual input collation, cached feature decoding, CUDA forward/backward/step and smoke checkpoint writes",
            whole_probe_wall_seconds=time.monotonic() - started,
            cold_preparation_seconds=time.monotonic() - started - engine["elapsed_seconds"],
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            device_total_memory_bytes=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            cache_generation_or_mutation_performed=False, effective_smoke_config=asdict(cfg),
            existing_database_sha_verified_once=True, existing_database_entity_unchanged_after_probe=True,
            peak_padding={"target_peak_axis": store.manifest["top_peaks"],
                "masked_zero_padding_only": True, "padded_batches": padded_store.padded_batches,
                "last_unpadded_peak_axis": padded_store.last_observed_peak_axis},
            formal_training_started=False, current_old_weights_modified=False,
            formal_resume_from_probe_forbidden=True, epoch_probe_result=engine)
        write_json(output / "capacity_probe_report.json", report)
        return report
    except BaseException as error:
        report.update(status="STAGE4_CF_CAPACITY_SMOKE_FAILED", error_class=type(error).__name__,
            whole_probe_wall_seconds=time.monotonic() - started,
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(), formal_training_started=False)
        write_json(output / "capacity_probe_report.json", report)
        raise
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ("raw-train", "metadata", "fold-dir", "store-dir", "examples-dir", "config", "init-checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--identity-cache-path", type=Path)
    parser.add_argument("--shared-examples", action="store_true")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--gpu-budget-seconds", type=float, default=120.)
    args = parser.parse_args(argv)
    report = run_probe(args)
    keep = ("status", "smoke_only", "formal_training_completed", "release_eligible",
        "configured_batch_size", "actual_optimizer_steps", "optimizer_loop_seconds",
        "whole_probe_wall_seconds", "peak_cuda_memory_bytes", "gpu_name")
    print(json.dumps({key: report[key] for key in keep}, allow_nan=False), flush=True)
    return 0 if report["all_requested_steps_executed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
