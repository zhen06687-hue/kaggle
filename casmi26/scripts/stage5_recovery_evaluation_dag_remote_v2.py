#!/usr/bin/env python3
"""Root-reviewed Stage5 evaluation DAG; no remote/API/Git/power operations.

--make-plan is preparation only. --launch explicitly starts local supervisors
on the compute host. --run-phase executes one dependency-gated real phase.
This file never marks a planned job scientifically complete. Existing failures
require a new phase ID/output directory; no old job is signalled or resumed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
FORMAT = "stage5-r8-recovery-evaluation-dag-plan-v1"
STEPS = ("prepare", "smoke24", "full-contexts", "evaluate", "cohort-export")
DEPS = {"prepare": (), "smoke24": ("prepare",), "full-contexts": ("smoke24",),
    "evaluate": ("full-contexts",), "cohort-export": ("evaluate",)}
HEX = re.compile(r"[a-f0-9]{64}")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def evidence(path):
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def atomic_same(path, value):
    path = Path(path)
    body = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == body, "Different existing plan/spec/proof must be preserved")
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    pending = path.with_name(path.name + ".pending-" + str(os.getpid()))
    with pending.open("xb") as stream:
        os.chmod(pending, 0o600); stream.write(body); stream.flush(); os.fsync(stream.fileno())
    try:
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def command_digest(spec):
    return hashlib.sha256(json.dumps([spec["command"], str(Path(spec["cwd"]).resolve()),
        spec["smoke_only"], spec.get("deps", [])], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_plan(path, expected=None):
    if expected:
        require(sha(path) == expected, "Evaluation DAG plan SHA changed")
    plan = read(path)
    require(plan.get("format") == FORMAT and plan.get("steps") == list(STEPS), "Unsupported explicit DAG plan")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,55}", plan.get("phase_id", "")), "Safe fresh phase ID required")
    require(plan.get("gpu_lock") == str(Path(plan["root"]) / "stage5/runtime/gpu.lock"),
        "Evaluation must share the original NN GPU lock")
    require(plan.get("chemistry_workers") == 20 and plan.get("validation_molecules") == 1250
        and plan.get("np_molecules") == 250, "Fixed 20-worker original 1250/250 protocol required")
    require(plan.get("planned_only") is True and plan.get("scientific_completion_claimed") is False,
        "A plan must never pre-mark scientific completion")
    require(not Path(plan["work"]).resolve().is_relative_to(Path(plan["source"]).resolve()),
        "Evaluation outputs cannot modify the frozen scientific source tree")
    return plan


def make_plan(config, output):
    """Pure local plan preparation; remote path strings need not exist yet."""
    value = dict(config)
    root = Path(value["root"]); stage5 = root / "stage5"
    phase = value["phase_id"]
    value.update(format=FORMAT, steps=list(STEPS), planned_only=True, scientific_completion_claimed=False,
        chemistry_workers=20, validation_molecules=1250, np_molecules=250,
        gpu_lock=str(stage5 / "runtime/gpu.lock"))
    value.setdefault("python", str(root / "venv/bin/python"))
    value.setdefault("source", str(stage5 / "source/repo-r6/casmi26"))
    value.setdefault("source_inventory", str(stage5 / "source/stage5-source-r6.inventory.json"))
    value.setdefault("embedding_job_id", "stage5-r6-gpu-embed-v1")
    value.setdefault("embedding_job_spec", str(stage5 / "runtime/jobs" / (value["embedding_job_id"] + ".json")))
    value.setdefault("embedding_exit_path", str(Path(value["embedding_job_spec"]).with_suffix(".exit.json")))
    value.setdefault("embedding_handoff", str(stage5 / "preflight/catalogue_embeddings_actual_handoff.json"))
    value.setdefault("external_handoff", str(stage5 / "external/integration-r2/external_assets_actual_handoff.json"))
    value.setdefault("ancestry_probe", str(stage5 / "runtime/evaluation_inputs_probe_actual.json"))
    value.setdefault("old_spec", str(root / "stage4/configs/evaluation-manifest-v9.json"))
    value.setdefault("parent_source", str(root / "stage4/source/repo-compute-v5/casmi26"))
    value.setdefault("forward_config", str(stage5 / "forward/deployment_actual.json"))
    value.setdefault("integrity_config", str(stage5 / "configs/runtime_integrity_actual.json"))
    value.setdefault("work", str(stage5 / "evaluation" / phase))
    value.setdefault("jobs", str(stage5 / "runtime/jobs"))
    value.setdefault("reference_keys_prepare", True)
    for name in ("wrapper", "prepare_spec", "runtime_inputs", "cohort_module"):
        require(isinstance(value.get(name), dict) and value[name].get("path")
            and isinstance(value[name].get("sha256"), str) and HEX.fullmatch(value[name]["sha256"]),
            "Each private operator file needs its reviewed future path and actual content SHA")
    require(HEX.fullmatch(value.get("source_inventory_sha256", "")), "Pinned R6 source inventory SHA required")
    require(HEX.fullmatch(value.get("forward_config_sha256", "")), "Actual forward deployment config SHA required")
    atomic_same(output, value)
    load_plan(output)
    return {"status": "EVALUATION_DAG_PLAN_PREPARED_ONLY", "plan": evidence(output),
        "jobs_launched": False, "scientific_completion_claimed": False}


def phase_paths(plan, step):
    require(step in STEPS, "Unknown evaluation phase")
    work = Path(plan["work"])
    return {"work": work, "prepared_spec": work / "evaluation-spec.json",
        "smoke": work / "retrieval-smoke24", "contexts": work / "full-contexts",
        "cv": work / "cv", "private_index": work / "private-ownfold-cohort-index.json",
        "receipt": work / "phase-receipts" / (step + ".actual.json"),
        "failure": work / "phase-receipts" / (step + ".failed.json")}


def job_spec(plan, step, plan_path, plan_sha, binding_path, binding_sha):
    name = plan["phase_id"] + "-" + step
    jobs = Path(plan["jobs"])
    dependency_ids = [plan["phase_id"] + "-" + parent for parent in DEPS[step]]
    deps = ([{"exit_path": plan["embedding_exit_path"], "required_code": 0}]
        if step == "prepare" else [{"exit_path": str(jobs / (name + ".exit.json")), "required_code": 0} for name in dependency_ids])
    return {"job_id": name, "command": [plan["python"], plan["wrapper"]["path"], "--run-phase", step,
        "--plan", str(plan_path), "--plan-sha256", plan_sha,
        "--launch-binding", str(binding_path), "--launch-binding-sha256", binding_sha],
        "cwd": plan["source"], "smoke_only": step == "smoke24", "deps": deps,
        "log": str(jobs / (name + ".log")), "running": str(jobs / (name + ".running.json")),
        "exit": str(jobs / (name + ".exit.json")), "gpu_lock": plan["gpu_lock"], "poll_seconds": 2}


def validate_operator_files(plan):
    for name in ("wrapper", "prepare_spec", "runtime_inputs", "cohort_module"):
        item = plan[name]
        require(Path(item["path"]).is_file() and sha(item["path"]) == item["sha256"], "Reviewed private operator bytes changed: " + name)
    require(sha(plan["source_inventory"]) == plan["source_inventory_sha256"], "Frozen R6 inventory SHA changed")
    require(sha(plan["forward_config"]) == plan["forward_config_sha256"], "Actual reviewed forward descriptor changed")
    require(Path(plan["source"]).is_dir() and Path(plan["python"]).is_file(), "Actual frozen source/interpreter is missing")
    inventory = read(plan["source_inventory"])
    names = ("scripts/supervise_stage4_job.py", "scripts/evaluate_stage5.py", "scripts/collect_stage5_contexts.py",
        "src/pipeline/stage5_evaluation.py", "src/evaluation/stage5_cv.py", "src/reranker/stage5_ranker.py",
        "src/inference/stage5_runtime.py", "src/models/forward_sim_wrapper.py",
        "src/models/stage5_glacier_tensor.py", "src/models/stage5_iceberg_tensor.py")
    result = {}
    for name in names:
        item = inventory.get("casmi26/" + name, inventory.get(name))
        require(isinstance(item, dict) and sha(Path(plan["source"]) / name) == item["sha256"], "Frozen evaluation source changed: " + name)
        result[name] = item["sha256"]
    return result


def external_binding(plan):
    path = Path(plan["embedding_job_spec"])
    spec = read(path)
    require(spec["job_id"] == plan["embedding_job_id"] and spec["gpu_lock"] == plan["gpu_lock"],
        "Actual embedding dependency is not the expected same-lock job")
    require(spec["exit"] == plan["embedding_exit_path"], "Embedding dependency's actual exit path differs from the DAG")
    return {"job_id": spec["job_id"], "spec": evidence(path), "command_sha256": command_digest(spec),
        "exit_path": spec["exit"], "scientific_completion_claimed_at_binding": False}


def _alive_for_spec(path):
    matches = []
    for process in Path("/proc").iterdir():
        if process.name.isdigit():
            try:
                if str(path).encode() in (process / "cmdline").read_bytes().split(b"\0"):
                    matches.append(int(process.name))
            except OSError:
                pass
    return matches


def launch(plan_path, expected):
    plan = load_plan(plan_path, expected)
    source_hashes = validate_operator_files(plan)
    require(sha(__file__) == plan["wrapper"]["sha256"], "Launcher must execute the reviewed private wrapper itself")
    binding = {"format": "stage5-evaluation-dag-launch-binding-v1", "plan_sha256": expected,
        "wrapper_sha256": sha(__file__), "source_files": source_hashes, "embedding_dependency": external_binding(plan)}
    binding_path = Path(plan["work"]) / "launch-binding.json"
    atomic_same(binding_path, binding); bound = sha(binding_path)
    records = []
    jobs = Path(plan["jobs"]); jobs.mkdir(parents=True, exist_ok=True, mode=0o700)
    supervisor = Path(plan["source"]) / "scripts/supervise_stage4_job.py"
    with (Path(plan["root"]) / "stage5/runtime/launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for step in STEPS:
            spec = job_spec(plan, step, plan_path, expected, binding_path, bound)
            spec_path = jobs / (spec["job_id"] + ".json")
            atomic_same(spec_path, spec)
            terminal = Path(spec["exit"])
            if terminal.exists():
                prior = read(terminal)
                require(prior.get("command_sha256") == command_digest(spec), "Existing terminal job belongs to different commands")
                records.append({"job_id": spec["job_id"], "existing_terminal_status": prior.get("status"), "exit_code": prior.get("exit_code")})
                require(prior.get("status") == "SUCCEEDED" and prior.get("exit_code") == 0 and prior.get("child_returncode") == 0,
                    "An existing failed evaluation job requires a new phase ID; no automatic retry")
                continue
            intent = jobs / (spec["job_id"] + ".intent.json")
            if intent.exists():
                prior = read(intent)
                require(prior.get("command_sha256") == command_digest(spec), "Different existing launch intent")
                alive = _alive_for_spec(spec_path)
                require(len(alive) == 1, "Ambiguous old launch intent requires read-only reconciliation")
                records.append({"job_id": spec["job_id"], "supervisor_pid": alive[0], "reused_live": True})
                continue
            atomic_same(intent, {"state": "LAUNCH_INTENT", "job_id": spec["job_id"], "command_sha256": command_digest(spec)})
            with (jobs / (spec["job_id"] + ".supervisor.log")).open("ab") as stream:
                process = subprocess.Popen([plan["python"], str(supervisor), "--spec", str(spec_path)],
                    cwd=plan["source"], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
            records.append({"job_id": spec["job_id"], "supervisor_pid": process.pid, "launched": True,
                "scientific_completion_verified": False})
    receipt = {"status": "EVALUATION_DAG_SUPERVISORS_LAUNCHED_OR_RECONCILED", "observed_at_utc": utc(),
        "binding": evidence(binding_path), "jobs": records, "no_old_jobs_signalled": True,
        "no_shutdown_or_submission_performed": True, "scientific_completion_claimed": False}
    output = Path(plan["work"]) / ("launch-observation-" + str(os.getpid()) + ".json")
    atomic_same(output, receipt)
    return receipt


def verify_exit(path, *, job_id, expected_command):
    value = read(path)
    require(value.get("job_id") == job_id and value.get("command_sha256") == expected_command
        and value.get("status") == "SUCCEEDED" and value.get("exit_code") == 0 and value.get("child_returncode") == 0,
        "Dependency lacks actual matching SUCCEEDED/0/child0 proof")
    return evidence(path)


def verify_dependencies(plan, step, plan_path, plan_sha, binding_path, binding_sha):
    binding = read(binding_path)
    require(sha(binding_path) == binding_sha and binding.get("plan_sha256") == plan_sha
        and binding.get("wrapper_sha256") == sha(__file__), "Launch binding changed")
    if step == "prepare":
        dep = binding["embedding_dependency"]
        require(sha(dep["spec"]["path"]) == dep["spec"]["sha256"], "Embedding dependency spec changed after binding")
        return [verify_exit(dep["exit_path"], job_id=dep["job_id"], expected_command=dep["command_sha256"])]
    proofs = []
    for parent in DEPS[step]:
        spec = job_spec(plan, parent, plan_path, plan_sha, binding_path, binding_sha)
        proofs.append(verify_exit(spec["exit"], job_id=spec["job_id"], expected_command=command_digest(spec)))
        receipt = read(phase_paths(plan, parent)["receipt"])
        require(receipt.get("phase") == parent and receipt.get("phase_completed_by_actual_execution") is True
            and receipt.get("plan_sha256") == plan_sha, "Process exit alone is not the parent's scientific artifact proof")
        if parent == "smoke24":
            health_file = receipt["result"]["retrieval_smoke24_health"]
            require(sha(health_file["path"]) == health_file["sha256"], "Actual retrieval smoke health proof changed")
            health = read(health_file["path"])
            require(health.get("status") == "STAGE5_RETRIEVAL_SMOKE24_ACTUAL_HEALTH_VERIFIED"
                and health.get("unique_observed_molecules") == 24
                and health.get("nn_diagnostic_relabelled_as_retrieval_smoke") is False
                and health.get("full400_or_bundle_smoke_verified") is False,
                "A neural diagnostic or bundle/400 smoke cannot substitute for actual retrieval smoke24")
            verify_forward_health(health["cache_disabled_real_top40_health_replay"],
                supported_requests=health["health_replay_jointly_supported_requests"])
    return proofs


def run_command(command, *, cwd):
    completed = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    require(completed.returncode == 0, "Actual phase subprocess failed with code " + str(completed.returncode))
    return {"command": command, "actual_exit_code": completed.returncode}


def prepare_phase(plan, paths):
    handoff = read(plan["embedding_handoff"])
    require(handoff.get("status") == "STAGE5_CATALOGUE_AND_EMBEDDINGS_ACTUAL_COMPLETE"
        and all(handoff.get(key) is True for key in ("complete", "actual_cuda", "all_five_folds_verified")),
        "New indices have no actual completed five-fold CUDA handoff")
    catalog, embeddings = Path(handoff["catalog_root"]), Path(handoff["embedding_root"])
    require(sha(catalog / "manifest.json") == handoff["catalogue_manifest_sha256"]
        and sha(embeddings / "fold_embeddings_manifest.json") == handoff["embedding_manifest_sha256"],
        "Actual indices changed after their completed producer handoff")
    python, helper = plan["python"], plan["runtime_inputs"]["path"]
    commands = [run_command([python, helper, "integrity", "--root", plan["root"], "--source-root", plan["source"],
        "--old-spec", plan["old_spec"], "--catalog-root", str(catalog), "--embedding-root", str(embeddings),
        "--external-handoff", plan["external_handoff"]], cwd=plan["source"])]
    reference_proof = None
    if plan["reference_keys_prepare"]:
        commands.append(run_command([python, helper, "reference-keys", "--root", plan["root"],
            "--source-root", plan["source"], "--old-spec", plan["old_spec"]], cwd=plan["source"]))
        reference_receipt = Path(plan["root"]) / "stage5/configs/reference_official_keys.actual_receipt.json"
        reference = read(reference_receipt)
        require(reference.get("status") == "ACTUAL_BASE_REFERENCE_OFFICIAL_KEYS_EXPORTED"
            and reference.get("wrapper_sha256") == plan["runtime_inputs"]["sha256"]
            and reference.get("raw_row_to_index_alignment_verified") is True
            and reference.get("row_id_join_one_to_one_verified") is True
            and reference.get("source_serialized_smiles_equal_for_every_index_row") is True
            and reference.get("identity_cache_misses") == 0
            and reference.get("fresh_rdkit_canonicalization_loop_executed") is False
            and sha(reference["file"]) == reference["sha256"],
            "Actual reference key preparation lacks its row-order/identity-cache byte proof")
        reference_proof = evidence(reference_receipt)
    config_path = Path(plan["integrity_config"])
    integrity = read(config_path.with_suffix(".receipt.json"))
    require(integrity.get("status") == "ACTUAL_RUNTIME_INTEGRITY_INPUTS_AUDITED"
        and integrity.get("actual_full_sha256_of_each_declared_asset_verified") is True
        and integrity.get("runtime_fresh_full_bulk_sha_claimed") is False
        and integrity.get("wrapper_sha256") == plan["runtime_inputs"]["sha256"]
        and integrity.get("config") == read(config_path), "Only a real full-asset preparation audit can authorize tiered worker reads")
    forward_copy = Path(plan["root"]) / "stage5/forward" / (plan["phase_id"] + "-forward.json")
    command = [python, plan["prepare_spec"]["path"], "--root", plan["root"], "--source", plan["source"],
        "--source-inventory", plan["source_inventory"], "--source-inventory-sha256", plan["source_inventory_sha256"],
        "--old-spec", plan["old_spec"], "--parent-source", plan["parent_source"],
        "--catalog-root", str(catalog), "--embedding-root", str(embeddings),
        "--external-handoff", plan["external_handoff"], "--ancestor-index", plan["ancestry_probe"],
        "--forward-config", plan["forward_config"], "--forward-root", str(Path(plan["forward_config"]).parent),
        "--prepared-forward-config", str(forward_copy), "--tiered-audit", plan["integrity_config"],
        "--output", str(paths["prepared_spec"])]
    commands.append(run_command(command, cwd=plan["source"]))
    receipt_path = paths["prepared_spec"].with_suffix(".json.actual_receipt.json")
    actual = read(receipt_path)
    require(actual.get("status") == "ACTUAL_EVALUATION_SPEC_PREPARED"
        and actual["manifest"]["sha256"] == sha(paths["prepared_spec"])
        and actual.get("formal_cv_completed") is False, "Prepared spec has no matching actual preparation proof")
    return {"embedding_handoff": evidence(plan["embedding_handoff"]), "commands": commands,
        "prepared_spec": evidence(paths["prepared_spec"]), "preparation_receipt": evidence(receipt_path),
        "integrity_receipt": evidence(config_path.with_suffix(".receipt.json")),
        "reference_official_keys_receipt": reference_proof,
        "tiered_runtime_bulk_integrity_scope": "upload_full_sha_then_runtime_size_header_edges_not_fresh_full_runtime_sha"}


class TimedBackend:
    """Private instrumentation proxy; predictions and scientific source unchanged."""
    def __init__(self, backend, statistics):
        self.backend, self.statistics = backend, statistics
        self.runtime = backend.runtime
        statistics["backend_initializations"] += 1
        statistics["actual_runtime"] = dict(backend.runtime)

    def predict_batch(self, requests):
        import numpy as np
        import torch
        values = list(requests); started = time.monotonic()
        output = self.backend.predict_batch(values)
        device = str(self.runtime.get("device", ""))
        require(device.startswith("cuda") and self.runtime.get("cuda") and self.runtime.get("gpu_name")
            and torch.cuda.is_available(), "Forward backend did not actually run in the CUDA tensor environment")
        torch.cuda.synchronize(device)
        require(len(output) == len(values), "Forward backend output batch changed request alignment")
        nonempty = 0
        for value in output:
            array = np.asarray(value)
            require(array.ndim == 2 and array.shape[1] == 2 and np.isfinite(array).all()
                and (array[:, 1] >= 0).all(), "Actual forward backend returned invalid spectra")
            nonempty += bool(((array[:, 0] > 0) & (array[:, 1] > 0)).any())
        self.statistics["backend_predict_calls"] += 1
        self.statistics["computed_requests"] += len(values)
        self.statistics["nonempty_predictions"] += nonempty
        self.statistics["actual_cuda_predict_seconds"] += time.monotonic() - started
        return output


@contextmanager
def monitor_backends(statistics):
    import src.models.stage5_glacier_tensor as glacier
    import src.models.stage5_iceberg_tensor as iceberg
    originals = [(glacier, "GlacierTensorBackend", "glacier"), (iceberg, "IcebergTensorBackend", "iceberg")]
    restored = []
    for module, attribute, channel in originals:
        original = getattr(module, attribute); restored.append((module, attribute, original))
        def factory(*args, _original=original, _channel=channel, **kwargs):
            return TimedBackend(_original(*args, **kwargs), statistics[_channel])
        setattr(module, attribute, factory)
    try:
        yield
    finally:
        for module, attribute, original in restored:
            setattr(module, attribute, original)


def fresh_statistics():
    return {name: {"backend_initializations": 0, "backend_predict_calls": 0,
        "computed_requests": 0, "nonempty_predictions": 0, "actual_cuda_predict_seconds": 0.}
        for name in ("iceberg", "glacier")}


def verify_forward_health(statistics, *, supported_requests):
    require(supported_requests > 0, "Actual 24-query retrieval pools contain no jointly supported real forward request")
    for name in ("iceberg", "glacier"):
        item = statistics[name]
        require(item["backend_predict_calls"] > 0 and item["computed_requests"] >= supported_requests
            and item["nonempty_predictions"] > 0 and item.get("actual_runtime", {}).get("device", "").startswith("cuda"),
            "All-unavailable/cache-only/unexecuted forward channel cannot pass retrieval smoke: " + name)


def collect_checks(root, *, molecules, np_molecules, full):
    report = read(Path(root) / "collection_report.json")
    require(report.get("status") == "STAGE5_OUTER_CONTEXTS_COLLECTED" and report.get("query_molecules") == molecules
        and report.get("natural_product_molecules") == np_molecules
        and report.get("full_five_fold_contexts_collected") is full, "Actual collection report has incomplete/wrong population")
    manifest = read(Path(root) / "cv_input.json")
    require(manifest["expected_molecules"] == molecules and manifest["expected_np"] == np_molecules
        and len(manifest["contexts"]) == 5 and {c["fold"] for c in manifest["contexts"]} == set(range(5)),
        "Collected contexts do not preserve all five models and full query denominator")
    contexts = []
    for item in manifest["contexts"]:
        path = Path(root) / item["records"]
        receipt_path = Path(root) / item["execution_receipt"]
        require(sha(path) == item["sha256"] and sha(receipt_path) == item["execution_receipt_sha256"], "Actual context/receipt bytes changed")
        receipt = read(receipt_path)
        require(receipt.get("actual_cuda") is True and receipt.get("records_sha256") == item["sha256"]
            and receipt.get("query_views") == molecules + np_molecules * 3,
            "No actual matching CUDA producer receipt/full query views")
        contexts.append({"fold": item["fold"], "records": evidence(path), "receipt": evidence(receipt_path),
            "actual_cuda_in_original_bound_receipt": True})
    return manifest, {"collection_report": evidence(Path(root) / "collection_report.json"), "contexts": contexts}


def smoke_phase(plan, paths):
    from src.pipeline.stage5_evaluation import Stage5ManifestEvaluationRunner, collect_outer_contexts, select_smoke_cases
    from src.reranker.stage5_ranker import validate_query
    from src.inference.stage5_runtime import forward_observation_rows
    from src.models.forward_sim_wrapper import ForwardRequest, from_deployment_config, iceberg_root_unavailable_reason
    runner = Stage5ManifestEvaluationRunner(read(paths["prepared_spec"]), paths["prepared_spec"].parent,
        output=paths["smoke"], device="cuda", development=True)
    cases = runner.queries(); selected = select_smoke_cases(cases, 24)
    require(len(cases) == 1250 and sum(c.natural_product for c in cases) == 250 and len(selected) == 24,
        "Actual smoke must retain original population/global 250-NP masks")
    normal = fresh_statistics()
    with monitor_backends(normal):
        collect_outer_contexts(runner, smoke_molecules=24)
    manifest, proof = collect_checks(paths["smoke"], molecules=24,
        np_molecules=sum(c.natural_product for c in selected), full=False)
    required_forward = {name: 0 for name in ("iceberg", "glacier")}
    selected_ids = {case.query_id for case in selected}
    replay_records = None
    for item in manifest["contexts"]:
        records = read(paths["smoke"] / item["records"])
        require({row["query_id"] for row in records} == selected_ids, "Retrieval smoke selected an unexpected actual query")
        for row in records:
            validate_query(row)
            require(row["features"].get("forward_selection", {}).get("simulators_loaded") == 2,
                "Actual retrieval smoke did not load both approved forward models")
            for name in required_forward:
                required_forward[name] += sum(c["features"][name + "_available"] > 0 for c in row["features"]["candidates"])
        if replay_records is None:
            replay_records = records
    require(all(value > 0 for value in required_forward.values()), "All-unavailable forward channels cannot pass retrieval smoke")
    spec = read(paths["prepared_spec"])
    forward_path = Path(spec["forward_config"]); config = read(forward_path)
    config["cache_dir"] = None  # Health replay leaves the shared cache untouched.
    simulators = from_deployment_config(config, forward_path.parent)
    by_query = {case.query_id: case for case in selected}
    conditions = {name: {} for name in simulators}
    for case in selected:
        for observation in forward_observation_rows(case.spectra):
            for name, sim in simulators.items():
                reason = ("unsupported_adduct" if observation["adduct"] not in sim.spec["adducts"] else
                    "unsupported_instrument" if observation["instrument"] not in sim.spec["instruments"] else
                    "missing_collision_energy_ev" if observation["collision_energy_ev"] is None else "declared_supported")
                conditions[name][reason] = conditions[name].get(reason, 0) + 1
    requests, unique = [], set()
    author_root_health_replay_exclusions = {}
    # Replay real requests from this smoke's actual initial Top40, never public
    # demonstration molecules or labelled query structures.
    for record in replay_records:
        observations = forward_observation_rows(by_query[record["query_id"]].spectra)
        for candidate in record["features"]["candidates"][:40]:
            for observation in observations:
                request = ForwardRequest(candidate["key"], candidate["smiles"], observation["adduct"],
                    observation["collision_energy_ev"], observation["precursor_mz"], observation["instrument"])
                if not all(request.adduct in sim.spec["adducts"] and request.instrument in sim.spec["instruments"]
                    and request.collision_energy_ev is not None for sim in simulators.values()):
                    continue
                root_reason = iceberg_root_unavailable_reason(request.smiles, simulators["iceberg"]._backend_args[2])
                if root_reason:
                    author_root_health_replay_exclusions[root_reason] = author_root_health_replay_exclusions.get(root_reason, 0) + 1
                    continue
                identity = tuple(request.__dict__.values())
                if identity not in unique:
                    unique.add(identity); requests.append(request)
                if len(requests) >= 64:
                    break
            if len(requests) >= 64:
                break
        if len(requests) >= 64:
            break
    fresh = fresh_statistics()
    with monitor_backends(fresh):
        for name, simulator in simulators.items():
            simulator.memory_cache_size = 0
            predictions = simulator.predict_batch(requests)
            require(len(predictions) == len(requests) and all(p.available for p in predictions),
                "A declared-supported real smoke request was not actually predicted")
    verify_forward_health(fresh, supported_requests=len(requests))
    health = {"status": "STAGE5_RETRIEVAL_SMOKE24_ACTUAL_HEALTH_VERIFIED", "unique_observed_molecules": 24,
        "original_global_np_mask_population": 250, "all_five_outer_models_used": True,
        "actual_forward_candidate_availability_by_channel": required_forward,
        "actual_release_bindings": {name: {"release": sim.model_name, "fingerprint": sim.fingerprint}
            for name, sim in simulators.items()},
        "observed_smoke24_condition_support_inventory_not_execution_counts": conditions,
        "normal_shared_cache_pipeline_backend_statistics": normal, "cache_disabled_real_top40_health_replay": fresh,
        "health_replay_author_root_exclusions_not_retrieval_skips": author_root_health_replay_exclusions,
        "health_replay_jointly_supported_requests": len(requests), "health_replay_source": "actual_smoke24_top40_candidates_and_observed_conditions",
        "shared_prediction_cache_deleted_or_overwritten_by_health_replay": False,
        "nn_diagnostic_relabelled_as_retrieval_smoke": False, "full400_or_bundle_smoke_verified": False,
        "full_cv_completed": False, "kaggle_latency_claimed": False, **proof}
    health_path = paths["smoke"] / "retrieval_smoke24_health_actual.json"
    atomic_same(health_path, health)
    return {"retrieval_smoke24_health": evidence(health_path), "supported_forward_channels_health_verified": True,
        "full400_or_bundle_smoke_verified": False, "full_cv_completed": False}


def full_contexts_phase(plan, paths):
    command = [plan["python"], str(Path(plan["source"]) / "scripts/collect_stage5_contexts.py"),
        "--manifest", str(paths["prepared_spec"]), "--output", str(paths["contexts"])]
    execution = run_command(command, cwd=plan["source"])
    _, proof = collect_checks(paths["contexts"], molecules=1250, np_molecules=250, full=True)
    return {"command": execution, **proof, "full_five_contexts_collected": True, "rankers_fitted": False}


def evaluate_phase(plan, paths):
    from src.reranker.stage5_ranker import load_ranker
    execution = run_command([plan["python"], str(Path(plan["source"]) / "scripts/evaluate_stage5.py"),
        "--manifest", str(paths["contexts"] / "cv_input.json"), "--output", str(paths["cv"])], cwd=plan["source"])
    report_path = paths["cv"] / "stage5_cv_report.json"; report = read(report_path)
    require(report.get("status") == "STAGE5_OUTER_FOLD_RANKERS_EVALUATED" and report.get("development") is False
        and report.get("full_five_fold_scored") is True and report.get("validation_molecules") == 1250
        and report.get("natural_product_molecules") == 250 and report.get("production_rankers_fitted") is True
        and report.get("five_fold_ensemble_used_in_cv") is False and report.get("unbiased_estimate_claimed") is False,
        "Full CV/production tree report is incomplete or overclaims protocol")
    oof = paths["cv"] / "anonymous_oof.csv"
    require(sha(oof) == report["anonymous_oof_sha256"], "Actual anonymous OOF SHA differs from full CV report")
    models = {}
    for kind in ("lgbm", "catboost"):
        root = paths["cv"] / "production_rankers" / kind
        model = load_ranker(root)
        require(model.metadata["kind"] == kind and model.metadata["reporting_fold"] is None
            and model.metadata["training"]["queries"] > 0, "Actual own-fold OOF production tree is missing")
        models[kind] = evidence(root / "manifest.json")
    return {"command": execution, "cv_report": evidence(report_path), "anonymous_oof": evidence(oof),
        "actual_production_tree_manifests": models, "all_validation_molecules_retained": True,
        "quality_target_achievement_not_assumed": True, "full400_or_kaggle_evaluation_completed": False}


def cohort_export_phase(plan, paths):
    module_path = plan["cohort_module"]["path"]
    module_spec = importlib.util.spec_from_file_location("private_stage5_post_evaluation_audit", module_path)
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    actual = module.export_private_ownfold_index(cv_input=paths["contexts"] / "cv_input.json",
        cv_report=paths["cv"] / "stage5_cv_report.json", anonymous_oof=paths["cv"] / "anonymous_oof.csv",
        output=paths["private_index"])
    records, proof = module.load_ownfold_queries(paths["contexts"] / "cv_input.json",
        ownfold_index=paths["private_index"], ownfold_index_sha256=actual["output"]["sha256"])
    _, oof = module.load_verified_oof(paths["cv"] / "anonymous_oof.csv", paths["cv"] / "stage5_cv_report.json",
        paths["cv"] / "private/oof_hmac_key", records)
    require(oof["verified_rows"] == 28000 and proof["molecules"] == 1250 and proof["np_molecules"] == 250,
        "Private export/OOF alignment is incomplete")
    return {"private_export": actual, "verified_anonymous_oof_alignment": oof,
        "private_truth_identity_export_do_not_publish": True, "cohort_metrics_computed_here": False,
        "public_reference_intersections_are_not_exact_historical_exposure": True}


def run_phase(step, plan_path, plan_sha, binding_path, binding_sha):
    plan = load_plan(plan_path, plan_sha)
    validate_operator_files(plan)
    require(sha(__file__) == plan["wrapper"]["sha256"], "Phase must run the reviewed wrapper")
    supervision = verify_recovery_supervision(plan, step, plan_path, plan_sha, binding_path, binding_sha)
    deps = verify_dependencies(plan, step, plan_path, plan_sha, binding_path, binding_sha)
    paths = phase_paths(plan, step)
    require(not paths["receipt"].exists() and not paths["failure"].exists(), "Preserve prior actual or failed phase; choose a new phase after failure")
    sys.path.insert(0, plan["source"])
    started = time.monotonic()
    try:
        result = {"prepare": prepare_phase, "smoke24": smoke_phase, "full-contexts": full_contexts_phase,
            "evaluate": evaluate_phase, "cohort-export": cohort_export_phase}[step](plan, paths)
        receipt = {"phase": step, "status": "ACTUAL_PHASE_COMPLETED", "completed_at_utc": utc(),
            "phase_completed_by_actual_execution": True, "plan_sha256": plan_sha,
            "wrapper_sha256": sha(__file__), "actual_supervision": supervision, "actual_dependency_exits": deps, "elapsed_seconds": time.monotonic() - started,
            "no_old_jobs_signalled": True, "no_shutdown_or_submission_performed": True, "result": result}
        atomic_same(paths["receipt"], receipt)
        return {"phase": step, "status": receipt["status"], "actual_receipt": evidence(paths["receipt"])}
    except Exception as error:
        atomic_same(paths["failure"], {"phase": step, "status": "ACTUAL_PHASE_FAILED", "observed_at_utc": utc(),
            "plan_sha256": plan_sha, "error_type": type(error).__name__, "reason": str(error),
            "scientific_completion_claimed": False, "partial_artifacts_preserved": True})
        raise



# Explicit R8 recovery overlay. These functions replace orchestration only;
# scientific driver/tensor/weights/cache bytes remain independently pinned.
_legacy_make_plan = make_plan
_legacy_load_plan = load_plan
_legacy_validate_operator_files = validate_operator_files
_legacy_full_contexts_phase = full_contexts_phase

RECOVERY_FORMAT = "stage5-r8-exact-context-adoption-v1"
OLD_EVAL_WRAPPER_SHA = "a80d359866637bb4889226e907debdf9cc9f1b996282d856a8402579c2c1b20a"
OLD_EVAL_PLAN_SHA = "a951a0f5ea7ad6ebe3fba6f96d5ba51ae9b430ffe54a7b755d3975f8f03cf95f"
OLD_R7_INVENTORY_SHA = "926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265"
OLD_FORWARD_WRAPPER_SHA = "c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037"
NEW_FORWARD_WRAPPER_SHA = "79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1"
ORIGINAL_SPEC_SHA = "490acd6f4efdeb0bf42839e70d74ff9b1666e8e7d025d331b7ead38231fcd7fe"

def recovery_pin(plan, name):
    row=plan["recovery"][name]
    require(isinstance(row,dict) and Path(row.get("path","")).is_absolute()
        and HEX.fullmatch(row.get("sha256","")), "Exact actual recovery pin required: "+name)
    return row

def verified_recovery_pin(plan, name):
    row=recovery_pin(plan,name); p=Path(row["path"])
    require(p.is_file() and not p.is_symlink() and sha(p)==row["sha256"], "Actual recovery input changed: "+name)
    return row

def load_plan(path, expected=None):
    plan=_legacy_load_plan(path,expected); root=Path(plan["root"]); s=root/"stage5"
    require(plan["phase_id"]=="stage5-r8-eval-v3" and plan["work"]==str(s/"evaluation"/plan["phase_id"]),
        "Dedicated NEW R8 evaluation work/phase required")
    require(plan["source"]==str(s/"source/repo-r8/casmi26")
        and plan["source_inventory"]==str(s/"source/stage5-source-r8.inventory.json"), "Exact new sealed R8 source required")
    recovery=plan.get("recovery",{})
    require(recovery.get("format")==RECOVERY_FORMAT and recovery.get("historical_folds")==[0,1,2,3]
        and recovery.get("recompute_folds")==[4], "Only exact historical F0-3 plus actual F4 restoration allowed")
    require(recovery.get("old_work")==str(s/"evaluation/stage5-r6-eval-v2"), "Exact original context producer scope required")
    for name in ("compatibility","historical_plan","historical_wrapper","r7_inventory"):
        recovery_pin(plan,name)
    require(recovery["historical_plan"]["sha256"]==OLD_EVAL_PLAN_SHA
        and recovery["historical_wrapper"]["sha256"]==OLD_EVAL_WRAPPER_SHA
        and recovery["r7_inventory"]["sha256"]==OLD_R7_INVENTORY_SHA, "Historical producer pin changed")
    additions=recovery.get("allowed_r8_source_additions")
    require(isinstance(additions,list) and len(additions)==len(set(additions))
        and all(isinstance(x,str) and x.startswith("casmi26/") and ".." not in Path(x).parts for x in additions),
        "Explicit exact R8 added source roster required")
    return plan

def make_plan(config, output):
    require(config.get("recovery",{}).get("format")==RECOVERY_FORMAT,
        "Actual compatibility/historical pins must be supplied before preparing recovery plan")
    return _legacy_make_plan(config,output)

def validate_compatibility(plan):
    row=verified_recovery_pin(plan,"compatibility"); value=read(row["path"])
    require(value.get("format")=="stage5-r8-wrapper-compatibility-actual-v1"
        and value.get("old_wrapper_sha256")==OLD_FORWARD_WRAPPER_SHA
        and value.get("new_wrapper_sha256")==NEW_FORWARD_WRAPPER_SHA
        and value.get("source_r7_inventory_sha256")==OLD_R7_INVENTORY_SHA
        and value.get("source_r8_inventory_sha256")==plan["source_inventory_sha256"], "Actual old/new wrapper and inventories must be disclosed")
    require(all(value.get(x) is True for x in ("actual_probe_completed","supported_numeric_path_unchanged",
        "empty_author_root_is_unavailable","genuine_backend_errors_propagate","binding_omits_wrapper_sha256_disclosed"))
        and value.get("old_contexts_executed_under_new_wrapper") is False,
        "Actual compatibility scope cannot claim historical contexts executed under R8")
    probe=value.get("actual_probe",{}); p=Path(probe.get("path",""))
    require(p.is_absolute() and p.is_file() and not p.is_symlink()
        and sha(p)==probe.get("sha256"), "Real separately pinned compatibility probe missing")
    return value

def validate_operator_files(plan):
    result=_legacy_validate_operator_files(plan)
    for name in ("historical_plan","historical_wrapper","r7_inventory"):
        verified_recovery_pin(plan,name)
    validate_compatibility(plan)
    old=read(plan["recovery"]["r7_inventory"]["path"]); new=read(plan["source_inventory"])
    additions=set(new)-set(old)
    require(additions==set(plan["recovery"]["allowed_r8_source_additions"])
        and not set(old)-set(new), "R8 inventory added/removed unreviewed source members")
    changed=[k for k in old if old[k]["sha256"]!=new[k]["sha256"]]
    require(changed==["casmi26/src/models/forward_sim_wrapper.py"]
        and old[changed[0]]["sha256"]==OLD_FORWARD_WRAPPER_SHA
        and new[changed[0]]["sha256"]==NEW_FORWARD_WRAPPER_SHA, "Only reviewed wrapper delta may change sealed R7 source")
    for name,item in new.items():
        require(name.startswith("casmi26/") and ".." not in Path(name).parts, "Unsafe source inventory member")
        p=Path(plan["source"])/name.removeprefix("casmi26/")
        require(p.is_file() and not p.is_symlink() and sha(p)==item["sha256"], "New R8 actual source bytes differ: "+name)
    return result

def verify_recovery_supervision(plan,step,pp,ph,bp,bh):
    spec=job_spec(plan,step,pp,ph,bp,bh); sp=Path(plan["jobs"])/(spec["job_id"]+".json")
    require(read(sp)==spec and not Path(spec["exit"]).exists(), "Actual unique unfinished supervisor spec required")
    parent=Path("/proc",str(os.getppid()),"cmdline").read_bytes().split(b"\0")
    require(str(Path(plan["source"])/"scripts/supervise_stage4_job.py").encode() in parent
        and str(sp).encode() in parent, "Actual unchanged supervisor child required")
    lock=Path(plan["gpu_lock"]); require(lock.is_file() and not lock.is_symlink(), "Actual regular shared GPU lock required")
    held=False
    for item in Path("/proc/self/fd").iterdir():
        try:
            fd=int(item.name)
            if os.path.samestat(os.fstat(fd),lock.stat()):
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); held=True; break
        except (OSError,ValueError): pass
    require(held,"Actual inherited shared GPU lock required")
    deadline=time.monotonic()+10
    while True:
        heartbeat=read(spec["running"]) if Path(spec["running"]).is_file() else {}
        if heartbeat.get("child_pid")==os.getpid() and heartbeat.get("supervisor_pid")==os.getppid(): break
        require(time.monotonic()<deadline,"Actual running heartbeat must bind supervisor child")
        time.sleep(.05)
    require(heartbeat.get("status")=="RUNNING" and heartbeat.get("command_sha256")==command_digest(spec),
        "Actual running command binding required")
    return {"job_id":spec["job_id"],"command_sha256":command_digest(spec),
        "actual_unchanged_supervisor_child_verified":True,"inherited_shared_GPU_lock_verified":True}

def hardlink_original(source,target):
    source,target=Path(source),Path(target)
    require(source.is_file() and not source.is_symlink() and not target.exists()
        and not target.is_symlink(), "Preserve original/existing adoption input; no copy/overwrite")
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    os.link(source,target)
    fd=os.open(target.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    require(os.path.samestat(source.stat(),target.stat()), "Exact original byte-preserving hardlink adoption failed")
    return {"historical":evidence(source),"adopted":evidence(target),
        "same_device_inode":True,"historical_producer_receipt_not_modified":True}

def prepare_phase(plan,paths):
    compatibility=validate_compatibility(plan); old=Path(plan["recovery"]["old_work"])
    original_spec=old/"evaluation-spec.json"; original_preparation=original_spec.with_suffix(".json.actual_receipt.json")
    require(sha(original_spec)==ORIGINAL_SPEC_SHA, "Original prepared spec bytes must remain unchanged")
    prepared=read(original_preparation)
    require(prepared.get("status")=="ACTUAL_EVALUATION_SPEC_PREPARED"
        and prepared["manifest"]["sha256"]==ORIGINAL_SPEC_SHA, "Actual original prepared-spec proof missing")
    old_prepare=read(old/"phase-receipts/prepare.actual.json")
    require(old_prepare.get("phase")=="prepare" and old_prepare.get("phase_completed_by_actual_execution") is True
        and old_prepare.get("plan_sha256")==OLD_EVAL_PLAN_SHA
        and old_prepare.get("wrapper_sha256")==OLD_EVAL_WRAPPER_SHA
        and old_prepare["result"]["prepared_spec"]["sha256"]==ORIGINAL_SPEC_SHA, "Actual successful historical preparation scope missing")
    jobs=Path(plan["jobs"]); failed_job="stage5-r6-eval-v2-full-contexts"
    failed_spec=read(jobs/(failed_job+".json")); failed_exit=read(jobs/(failed_job+".exit.json"))
    require(failed_spec.get("job_id")==failed_job and failed_exit.get("job_id")==failed_job
        and failed_exit.get("command_sha256")==command_digest(failed_spec)
        and failed_exit.get("status")=="FAILED" and failed_exit.get("exit_code")==1
        and failed_exit.get("child_returncode")==1, "Preserve actual original FAILED/1/child1 history")
    require(not (old/"full-contexts/features/outer_4.json").exists()
        and not (old/"full-contexts/features/outer_4.receipt.json").exists(), "Historical F4 unexpectedly exists; reconcile before recovery")
    links=[]
    # The original spec includes absolute cache paths and its digest is a core
    # binding. Never rewrite its source/output/cache fields for the new phase.
    links.append(hardlink_original(original_spec,paths["prepared_spec"]))
    links.append(hardlink_original(original_preparation,paths["prepared_spec"].with_suffix(".json.actual_receipt.json")))
    historical=[]
    for fold in (0,1,2,3):
        record=old/"full-contexts/features"/f"outer_{fold}.json"
        receipt=record.with_suffix(".receipt.json"); r=read(receipt)
        require(r.get("actual_cuda") is True and r.get("query_views")==2000
            and r.get("records_sha256")==sha(record) and r.get("producer",{}).get("outer_fold")==fold,
            "Actual original CUDA/full2000-view receipt invalid")
        adopted=paths["contexts"]/"features"/record.name
        historical.append({"fold":fold,"record":hardlink_original(record,adopted),
            "receipt":hardlink_original(receipt,adopted.with_suffix(".receipt.json")),
            "historical_binding_sha256":r["binding_sha256"],
            "historical_forward_wrapper_sha256":OLD_FORWARD_WRAPPER_SHA,
            "executed_under_new_wrapper":False})
    adoption={"format":RECOVERY_FORMAT,"status":"ORIGINAL_F0_F3_EXACT_BYTES_ADOPTED_PENDING_NEW_COLLECTOR_BINDING_CHECK",
        "original_spec":links[0],"original_preparation_receipt":links[1],"historical_contexts":historical,
        "historical_failed_exit_preserved":evidence(jobs/(failed_job+".exit.json")),
        "compatibility":evidence(plan["recovery"]["compatibility"]["path"]),
        "new_wrapper_sha256":NEW_FORWARD_WRAPPER_SHA,"original_context_producer_not_rewritten":True,
        "original_binding_omits_wrapper_sha256_disclosed":True,"new_collector_exact_binding_verified":False,
        "full_contexts_or_cv_completed":False}
    path=paths["work"]/"context-adoption.actual.json"; atomic_same(path,adoption)
    return {"prepared_spec":evidence(paths["prepared_spec"]),
        "preparation_receipt":evidence(paths["prepared_spec"].with_suffix(".json.actual_receipt.json")),
        "historical_context_adoption":evidence(path),"recomputed_fold_yet":False,
        "historical_contexts_executed_under_new_wrapper":False,"original_preparation_adopted_not_rerun":True}

def full_contexts_phase(plan,paths):
    adoption_path=paths["work"]/"context-adoption.actual.json"; adoption=read(adoption_path)
    require(not (paths["contexts"]/"features/outer_4.json").exists(), "F4 must be produced by this new collection execution")
    result=_legacy_full_contexts_phase(plan,paths)
    for item in adoption["historical_contexts"]:
        for key in ("record","receipt"):
            pair=item[key]; old=Path(pair["historical"]["path"]); adopted=Path(pair["adopted"]["path"])
            require(os.path.samestat(old.stat(),adopted.stat())
                and sha(old)==pair["historical"]["sha256"]==sha(adopted),
                "Historical context/receipt bytes or inode changed during actual binding reuse")
    # Unchanged collector compares each whole binding before accepting a cached
    # context. Reaching a real full report after this subprocess is the check,
    # not the preparation-time compatibility assertion by itself.
    result.update(historical_context_adoption=evidence(adoption_path),
        exact_historical_folds_binding_checked_by_unchanged_driver=[0,1,2,3],
        actually_restored_fold=4,historical_contexts_executed_under_new_wrapper=False,
        old_failed_job_changed_or_relabelled=False,
        new_fold4_record=evidence(paths["contexts"]/"features/outer_4.json"),
        new_fold4_receipt=evidence(paths["contexts"]/"features/outer_4.receipt.json"))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--make-plan", type=Path, help="Local reviewed parameter JSON; prepares only")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--run-phase", choices=STEPS)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256")
    p.add_argument("--launch-binding", type=Path)
    p.add_argument("--launch-binding-sha256")
    args = p.parse_args(argv); os.umask(0o077)
    if args.make_plan:
        result = make_plan(read(args.make_plan), args.plan)
    else:
        require(args.plan_sha256 and HEX.fullmatch(args.plan_sha256), "Reviewed actual plan SHA required")
        if args.launch:
            result = launch(args.plan, args.plan_sha256)
        else:
            require(args.launch_binding and args.launch_binding_sha256, "Actual launch binding proof required")
            result = run_phase(args.run_phase, args.plan, args.plan_sha256, args.launch_binding, args.launch_binding_sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
