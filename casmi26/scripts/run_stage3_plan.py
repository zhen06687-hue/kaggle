#!/usr/bin/env python3
"""Run formal retriever jobs sequentially in one process with a shared graph LRU.

The controller must launch this after any separately running trainer stops.
This driver never shuts down a computer or submits/pushes anything. Completion
is established from actual checkpoint, audit, report and data bindings, not
from a prior journal status or the existence of a weight filename.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import asdict, fields
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pipeline.stage3 import TrainingConfig, validate_training_resume, write_json
from src.pipeline.stage3_evaluation import validate_checkpoint_provenance, RetrieverPredictor
from src.utils.artifacts import sha256_file


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def job_context(job):
    argv = job.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or Path(argv[1]).resolve() != (PROJECT / "scripts/train_stage3.py").resolve():
        raise ValueError("Retriever plan must target this checkout's train_stage3.py")
    parser = argparse.ArgumentParser(add_help=False)
    for name in ("raw-train", "metadata", "cv-root", "output", "cache", "identity-cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--exclude-fold", type=int, choices=range(5), action="append", default=[])
    parser.add_argument("--graph-cache", type=Path)
    cli_fields = {"batch_size", "pretrain_steps", "finetune_steps", "learning_rate", "finetune_learning_rate",
                  "max_spectra", "checkpoint_interval", "progress_interval", "d_model", "spectrum_layers"}
    defaults = TrainingConfig()
    for field in fields(TrainingConfig):
        if field.name in cli_fields:
            parser.add_argument("--" + field.name.replace("_", "-"), type=type(getattr(defaults, field.name)), default=getattr(defaults, field.name))
    args = parser.parse_args(argv[2:])
    excluded = sorted({args.fold, *args.exclude_fold})
    if excluded != sorted(job.get("excluded_training_folds", [])):
        raise ValueError("Plan exclusions disagree with actual trainer arguments")
    output = args.output.resolve()
    checkpoint, report = Path(job["expected_checkpoint"]).resolve(), Path(job["training_report"]).resolve()
    if checkpoint != output / "retriever_weights.pt" or report != output / "training_report.json":
        raise ValueError("Plan artifact paths disagree with trainer output directory")
    config_options = {name: getattr(args, name) for name in cli_fields}
    if args.graph_cache is not None:
        if not hasattr(defaults, "graph_disk_cache"):
            raise ValueError("This trainer does not yet support the planned graph disk cache")
        config_options["graph_disk_cache"] = str(args.graph_cache.resolve())
    config = TrainingConfig(**config_options)
    return {"args": args, "excluded": excluded, "output": output, "checkpoint": checkpoint, "report": report,
            "audit": output / "fold_training_audit.json", "state": output / "training_state.pt", "config": config}


class RetrievalPlanRunner:
    def __init__(self, plan_path, journal_path, *, train_entrypoint=None,
                 include=None, exclude=None, shard_count=1, shard_index=0):
        self.plan_path, self.journal_path = Path(plan_path), Path(journal_path)
        plan = json.loads(self.plan_path.read_text())
        all_jobs = [job for job in plan["jobs"] if job.get("kind") == "retriever"]
        names = {job["name"] for job in all_jobs}
        if not all_jobs or len(names) != len(all_jobs):
            raise ValueError("Plan requires uniquely named retriever jobs")
        include, exclude = set(include or []), set(exclude or [])
        if (include | exclude) - names:
            raise ValueError("Requested include/exclude names are absent from the retriever plan")
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError("Require positive shard count and a valid zero-based shard index")
        selected = [job for job in all_jobs if (not include or job["name"] in include) and job["name"] not in exclude]
        self.jobs = [job for index, job in enumerate(selected) if index % shard_count == shard_index]
        if not self.jobs:
            raise ValueError("The selected retriever plan shard contains no jobs")
        # Formula-only changes need not invalidate an identical retriever plan.
        encoded = json.dumps(self.jobs, sort_keys=True, separators=(",", ":")).encode()
        self.job_signature = hashlib.sha256(encoded).hexdigest()
        if self.journal_path.exists():
            self.journal = json.loads(self.journal_path.read_text())
            if self.journal.get("retriever_plan_sha256") != self.job_signature:
                raise ValueError("Existing journal belongs to a different retriever plan")
        else:
            self.journal = {"version": 1, "status": "created", "retriever_plan_sha256": self.job_signature,
                            "plan_sha256": sha256_file(self.plan_path), "created_at_utc": _timestamp(), "jobs": {}}
        if train_entrypoint is None:
            from scripts.train_stage3 import main
            train_entrypoint = main
        self.train_entrypoint = train_entrypoint
        self._hash_cache = {}

    def known_hash(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns)
        if identity not in self._hash_cache:
            self._hash_cache[identity] = sha256_file(path)
        return self._hash_cache[identity]

    def provenance(self, context, path):
        args, excluded = context["args"], context["excluded"]
        indices = context["output"] / "training_manifest/train_indices.parquet" if len(excluded) > 1 else None
        return validate_checkpoint_provenance(path, context["audit"], cv_root=args.cv_root, excluded_folds=excluded,
            metadata_path=args.metadata, raw_train_path=args.raw_train, train_indices_path=indices,
            observed_cache_manifest_path=args.cache / "manifest.json",
            known_metadata_sha256=self.known_hash(args.metadata), known_raw_sha256=self.known_hash(args.raw_train))

    def validate_completed(self, context):
        import torch
        checkpoint, report_path = context["checkpoint"], context["report"]
        if not checkpoint.exists() or not report_path.exists():
            return None
        proof = self.provenance(context, checkpoint)
        report = json.loads(report_path.read_text())
        expected_config = asdict(context["config"])
        # A new optional immutable disk-cache location changes execution cost,
        # not the learned recipe. Old completed Fold0 reports lack that field.
        saved_recipe = asdict(TrainingConfig(**report.get("config", {})))
        expected_recipe = dict(expected_config)
        saved_recipe.pop("graph_disk_cache", None)
        expected_recipe.pop("graph_disk_cache", None)
        if (report.get("kind") != "retriever_training" or saved_recipe != expected_recipe
                or set(report.get("completed_phases", [])) != {"pretrain", "domain_finetune"}
                or report.get("checkpoint_sha256") != proof["checkpoint_sha256"]
                or report.get("optimizer_steps") != expected_config["pretrain_steps"] + expected_config["finetune_steps"]):
            raise ValueError("Completed training report conflicts with planned recipe or checkpoint")
        expected_binding = {key: proof[key] for key in ("training_audit_sha256", "train_indices_sha256",
            "metadata_sha256", "raw_train_sha256", "observed_cache_manifest_sha256", "excluded_training_folds")}
        if report.get("training_provenance") != expected_binding:
            raise ValueError("Training report provenance conflicts with actual checkpoint")
        from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION
        if report.get("graph_feature_schema") != GRAPH_FEATURE_SCHEMA_VERSION:
            raise ValueError("Training report graph schema conflicts with the runtime")
        # Strict state_dict loading catches corrupt/missing model tensors rather
        # than treating matching filenames or metadata as completed training.
        predictor = RetrieverPredictor.from_checkpoint(checkpoint, provenance=proof, device="cpu")
        if predictor.provenance != proof:
            raise ValueError("Validated predictor provenance changed unexpectedly")
        del predictor
        gc.collect()
        return proof

    def validate_resume(self, context):
        import torch
        from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION
        state = context["state"]
        if not state.exists():
            return None
        proof = self.provenance(context, state)
        payload = torch.load(state, map_location="cpu", weights_only=True)
        expected_binding = {key: proof[key] for key in ("training_audit_sha256", "train_indices_sha256",
            "metadata_sha256", "raw_train_sha256", "observed_cache_manifest_sha256", "excluded_training_folds")}
        progress = validate_training_resume(payload, context["config"], expected_binding, GRAPH_FEATURE_SCHEMA_VERSION)
        if any(key not in payload for key in ("optimizer", "python_rng_state", "torch_rng_state", "cuda_rng_states", "spectrum", "molecular")):
            raise ValueError("Partial training state lacks optimizer, RNG or model tensors")
        del payload
        gc.collect()
        return progress

    def event(self, name, status, **details):
        record = {"status": status, "updated_at_utc": _timestamp(), **details}
        self.journal["jobs"][name] = record
        self.journal["updated_at_utc"] = record["updated_at_utc"]
        write_json(self.journal_path, self.journal)
        print(json.dumps({"event": "retriever_plan", "job": name, **record}), flush=True)

    def cleanup(self):
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # The immutable CPU graph feature LRU intentionally remains alive.

    @contextmanager
    def job_lock(self, output):
        import fcntl
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".retriever_driver.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another driver is already processing this model output") from exc
            yield

    def run_one(self, job):
        name, context = job["name"], job_context(job)
        with self.job_lock(context["output"]):
            completed = self.validate_completed(context)
            if completed is not None:
                self.event(name, "skipped_validated_complete", checkpoint_sha256=completed["checkpoint_sha256"])
                return
            resume = self.validate_resume(context)
            if resume is None and (context["checkpoint"].exists() or context["report"].exists()
                    or (context["output"] / "training_progress.json").exists()):
                raise ValueError("Incomplete training artifacts have no valid resumable optimizer state")
            argv = list(job["argv"][2:])
            if resume is not None:
                argv += ["--resume", str(context["state"])]
            self.event(name, "resuming" if resume is not None else "starting", resume_progress=resume)
            result = self.train_entrypoint(argv)
            if result not in (None, 0):
                raise RuntimeError("Trainer returned a nonzero status")
            completed = self.validate_completed(context)
            if completed is None:
                raise RuntimeError("Trainer returned without validated completed artifacts")
            self.event(name, "completed", checkpoint_sha256=completed["checkpoint_sha256"])

    def run(self):
        import fcntl
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.journal_path.with_name(self.journal_path.name + ".lock")
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("This retriever plan journal is already running") from exc
            self.journal["status"] = "running"
            write_json(self.journal_path, self.journal)
            for job in self.jobs:
                name = job["name"]
                try:
                    self.run_one(job)
                except BaseException as exc:
                    self.journal["status"] = "failed"
                    self.event(name, "failed", error_class=type(exc).__name__)
                    raise
                finally:
                    self.cleanup()
            self.journal["status"] = "completed"
            self.journal["completed_at_utc"] = _timestamp()
            write_json(self.journal_path, self.journal)
            return self.journal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--include", nargs="+", help="Only these retriever job names")
    parser.add_argument("--exclude", nargs="+", help="Omit these retriever job names")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args(argv)
    runner = RetrievalPlanRunner(args.plan, args.journal, include=args.include, exclude=args.exclude,
                                 shard_count=args.shard_count, shard_index=args.shard_index)
    result = runner.run()
    print(json.dumps({"status": result["status"], "retriever_jobs": len(runner.jobs)}))


if __name__ == "__main__":
    main()
