"""Sequential plan execution, exact artifact completion and bounded resume."""
from dataclasses import asdict
import json
from pathlib import Path

import polars as pl
import pytest
import torch

from scripts.plan_stage3_training import build_plan
from scripts.run_stage3_plan import RetrievalPlanRunner, job_context
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.models.jestr_mist_retriever import (
    GRAPH_FEATURE_SCHEMA_VERSION, HierarchicalSpectrumEncoder, MolecularGraphEncoder,
)
from src.pipeline.stage3 import audit_fold_training, write_json
from src.utils.artifacts import sha256_file


def _plan(tmp_path):
    arguments = {name: tmp_path / name for name in ("raw_train", "metadata", "cv_root", "cache", "identity_cache",
        "models_root", "candidate_db", "stage2_index", "stage2_fold_configs", "formula_config")}
    plan, _ = build_plan(**arguments, pretrain_steps=2, finetune_steps=2, batch_size=2)
    path = tmp_path / "plan.json"
    write_json(path, plan)
    return path, plan


def test_plan_driver_runs_sequentially_skips_validated_complete_and_resumes_actual_state(tmp_path, monkeypatch):
    path, _ = _plan(tmp_path)
    calls, cleaned, complete = [], [], {"fold_0_retriever"}
    runner = RetrievalPlanRunner(path, tmp_path / "journal.json", train_entrypoint=lambda argv: calls.append(argv),
                                 include=["fold_0_retriever", "fold_1_retriever", "fold_2_retriever"])
    def completed(context):
        name = context["output"].parent.name + "_retriever"
        return {"checkpoint_sha256": "a" * 64} if name in complete else None
    def train(argv):
        calls.append(list(argv))
        output = Path(argv[argv.index("--output") + 1])
        complete.add(output.parent.name + "_retriever")
    runner.train_entrypoint = train
    monkeypatch.setattr(runner, "validate_completed", completed)
    monkeypatch.setattr(runner, "validate_resume", lambda context: {"phase_index": 0, "next_step": 1} if context["output"].parent.name == "fold_1" else None)
    monkeypatch.setattr(runner, "cleanup", lambda: cleaned.append(1))
    result = runner.run()
    assert [argv[argv.index("--fold") + 1] for argv in calls] == ["1", "2"]
    assert "--resume" in calls[0] and calls[0][-1].endswith("fold_1/retriever/training_state.pt")
    assert "--resume" not in calls[1] and len(cleaned) == 3
    assert result["status"] == "completed"
    assert result["jobs"]["fold_0_retriever"]["status"] == "skipped_validated_complete"
    assert result["jobs"]["fold_1_retriever"]["status"] == "completed"


def test_plan_driver_fails_conflicting_incomplete_artifacts_and_journals_error(tmp_path, monkeypatch):
    path, plan = _plan(tmp_path)
    runner = RetrievalPlanRunner(path, tmp_path / "journal.json", train_entrypoint=lambda argv: pytest.fail("must not restart"),
                                 include=["fold_0_retriever"])
    job = runner.jobs[0]
    output = job_context(job)["output"]
    output.mkdir(parents=True)
    write_json(output / "training_progress.json", {"optimizer_steps": 1})
    monkeypatch.setattr(runner, "validate_completed", lambda context: None)
    monkeypatch.setattr(runner, "validate_resume", lambda context: None)
    with pytest.raises(ValueError, match="no valid resumable"):
        runner.run()
    journal = json.loads((tmp_path / "journal.json").read_text())
    assert journal["status"] == "failed" and journal["jobs"][job["name"]]["error_class"] == "ValueError"
    changed = tmp_path / "changed.json"
    plan["jobs"][0]["argv"][-1] = "3"
    write_json(changed, plan)
    with pytest.raises(ValueError, match="different retriever plan"):
        RetrievalPlanRunner(changed, tmp_path / "journal.json", include=["fold_0_retriever"])


def test_three_shards_partition_all_retrievers_and_explicit_include_exclude(tmp_path):
    path, _ = _plan(tmp_path)
    shards = [RetrievalPlanRunner(path, tmp_path / f"journal_{i}.json", shard_count=3, shard_index=i) for i in range(3)]
    names = [{job["name"] for job in runner.jobs} for runner in shards]
    assert list(map(len, names)) == [5, 5, 5]
    assert not names[0] & names[1] and not names[1] & names[2] and len(set.union(*names)) == 15
    selected = RetrievalPlanRunner(path, tmp_path / "selected.json", include=["fold_0_retriever", "fold_1_retriever"],
                                    exclude=["fold_0_retriever"])
    assert [job["name"] for job in selected.jobs] == ["fold_1_retriever"]
    with pytest.raises(ValueError, match="absent"):
        RetrievalPlanRunner(path, tmp_path / "bad.json", include=["missing"])


def test_all_formula_jobs_share_one_universe_cache_and_warmstart_is_explicit(tmp_path):
    arguments = {name: tmp_path / name for name in ("raw_train", "metadata", "cv_root", "cache", "identity_cache",
        "models_root", "candidate_db", "stage2_index", "stage2_fold_configs", "formula_config")}
    plain, _ = build_plan(**arguments)
    formulas = [job for job in plain["jobs"] if job["kind"] == "formula"]
    expected = str((tmp_path / "formula_universe_cache").resolve())
    assert len(formulas) == 15
    assert {j["argv"][j["argv"].index("--universe-cache") + 1] for j in formulas} == {expected}
    assert all("--init-spectrum-checkpoint" not in job["argv"] for job in formulas)
    warm, _ = build_plan(**arguments, formula_init_from_retriever=True)
    for job in (j for j in warm["jobs"] if j["kind"] == "formula"):
        source = job["argv"][job["argv"].index("--init-spectrum-checkpoint") + 1]
        assert str(Path(job["expected_checkpoint"]).parent.parent / "retriever/retriever_weights.pt") == source
        assert "--smoke-test" not in job["argv"]


def _actual_artifacts(tmp_path, job):
    context = job_context(job)
    args, output = context["args"], context["output"]
    output.mkdir(parents=True)
    smiles = ["c1ccccc1", "CCO", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"]
    pl.DataFrame({"row_id": [0, 1, 2], "normalized_smiles": smiles,
        "tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in smiles], "is_clean": [True] * 3,
        "spectrum_fingerprint": ["a", "b", "c"], "ingest_lib": ["enveda-180", "gnps", "gnps"],
        "instrument_type": ["timsTOF", "qtof", "qtof"]}).write_parquet(args.metadata)
    fold = args.cv_root / "fold_0"
    fold.mkdir(parents=True)
    pl.DataFrame({"row_id": [1, 2]}).write_parquet(fold / "train_indices.parquet")
    pl.DataFrame({"row_id": [0], "molecule_id": ["q"]}).write_parquet(fold / "query_indices.parquet")
    pl.DataFrame({"normalized_smiles": [smiles[0]], "tautomer_inchikey14": [canonicalize_smiles_to_ik14(smiles[0])],
                  "molecule_id": ["q"], "novelty_class": [2]}).write_parquet(fold / "ground_truth.parquet")
    args.raw_train.write_bytes(b"test fixture raw")
    args.cache.mkdir()
    write_json(args.cache / "manifest.json", {"raw_sha256": sha256_file(args.raw_train)})
    _, audit = audit_fold_training(args.metadata, fold)
    write_json(context["audit"], audit)
    binding = {"training_audit_sha256": sha256_file(context["audit"]), "train_indices_sha256": audit["train_indices_sha256"],
               "metadata_sha256": sha256_file(args.metadata), "raw_train_sha256": sha256_file(args.raw_train),
               "observed_cache_manifest_sha256": sha256_file(args.cache / "manifest.json"), "excluded_training_folds": [0]}
    cfg = asdict(context["config"])
    spec = HierarchicalSpectrumEncoder(d_model=cfg["d_model"], num_layers=cfg["spectrum_layers"])
    molecule = MolecularGraphEncoder()
    payload = {"spectrum": spec.state_dict(), "molecular": molecule.state_dict(), "config": cfg,
               "completed_phases": ["pretrain", "domain_finetune"], "training_provenance": binding,
               "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION}
    torch.save(payload, context["checkpoint"])
    report = {"kind": "retriever_training", "config": cfg, "completed_phases": payload["completed_phases"],
              "training_provenance": binding, "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
              "optimizer_steps": cfg["pretrain_steps"] + cfg["finetune_steps"],
              "checkpoint_sha256": sha256_file(context["checkpoint"])}
    write_json(context["report"], report)
    return context, payload, report


def test_completed_skip_requires_actual_bound_weights_recipe_and_report(tmp_path):
    path, plan = _plan(tmp_path)
    job = plan["jobs"][0]
    job["argv"] += ["--d-model", "32", "--spectrum-layers", "1"]
    write_json(path, plan)
    context, payload, report = _actual_artifacts(tmp_path, job)
    runner = RetrievalPlanRunner(path, tmp_path / "journal.json", include=[job["name"]])
    assert runner.validate_completed(context)["training_rows"] == 2
    report["optimizer_steps"] -= 1
    write_json(context["report"], report)
    with pytest.raises(ValueError, match="conflicts"):
        runner.validate_completed(context)
