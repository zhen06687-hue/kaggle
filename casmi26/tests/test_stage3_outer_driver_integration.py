"""Actual small chemistry/model pipeline persists and resumes real batches."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path

import polars as pl
import torch

from scripts import evaluate_stage3 as script
from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder
from src.pipeline.stage3_evaluation import RetrieverPredictor
from src.pipeline.stage3_feature_artifacts import load_partial_context


def test_real_first_batch_persists_and_resume_does_not_repeat_cpu_prefix(tmp_path, monkeypatch):
    module_spec = importlib.util.spec_from_file_location("authored_preparation_fixture",
        Path(__file__).with_name("test_stage3_cpu_preparation.py"))
    fixture_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(fixture_module)
    spec, retriever_proof, queries, _ = fixture_module.preparation_fixture.__wrapped__(tmp_path)
    torch.manual_seed(42)
    predictor = RetrieverPredictor(HierarchicalSpectrumEncoder(d_model=32, num_layers=1,
        aggregation_layers=1, heads=4), MolecularGraphEncoder(hidden=32, layers=1),
        provenance=retriever_proof, device="cpu")
    monkeypatch.setattr(script.RetrieverPredictor, "from_checkpoint", lambda *a, **k: predictor)
    output = tmp_path / "actual_output"
    runner = script.EvaluationRunner(spec, tmp_path, output=output, device="cpu")
    truth = pl.read_parquet(Path(spec["cv_root"]) / "fold_0/ground_truth.parquet").to_dicts()
    natural = {row["molecule_id"]: False for row in truth}
    observed = dict(queries)
    monkeypatch.setattr(runner, "queries", lambda fold: (observed, truth, natural))
    provenance = {"retriever": retriever_proof, "formula": None}
    snapshot, sources = {"fingerprint_sha256": "f" * 64}, {"test_numerical_source": "a" * 64}
    task = {"scope": "fold_0", "query_fold": 0, "outer_fold": None, "excluded_folds": [0], "entry": spec["folds"][0]}
    args = Namespace(device="cpu", output=output, query_batch_size=2, candidate_batch_size=4,
        formula_batch_size=2, formula_workers=1, parity_queries=2, preflight_only=True,
        preparation_workers=2, verified_snapshot=snapshot, verified_execution_sources=sources)
    first = script.collect_outer_batched(runner, task, provenance, args)
    assert first["persisted_prefix_molecules"] == 2
    assert first["normal_scoring_parent_rdkit"] is False
    assert not (output / "private_features/fold_0_original.json").exists()
    annotated = [{**row, "is_natural_product_example": False} for row in truth]
    records, prefix, partial = load_partial_context(output, task, snapshot, provenance, annotated, sources)
    assert prefix == 2 and partial["complete_context"] is False
    assert not (output / "private_features/fold_0.receipt.json").exists()
    import src.pipeline.stage3_cpu_preparation as cpu
    actual_iterator, dispatched = cpu.iter_prepared_queries, []
    def recorded(*arguments, **keywords):
        dispatched.extend(identifier for identifier, _ in arguments[5])
        return actual_iterator(*arguments, **keywords)
    monkeypatch.setattr(cpu, "iter_prepared_queries", recorded)
    args.partial_records, args.partial_proof = records, partial
    args.query_batch_size, args.preflight_only = 3, False
    script.collect_outer_batched(runner, task, provenance, args)
    assert dispatched == [truth[2]["molecule_id"]]
    final, count, proof = load_partial_context(output, task, snapshot, provenance, annotated, sources)
    assert count == 3 and proof["complete_context"] is False
    assert [batch["execution_recipe"]["query_batch_size"] for batch in proof["batches"]] == [2, 3]
    for contrast in ("original", "expanded"):
        saved = json.loads((output / f"private_features/fold_0_{contrast}.json").read_text())
        assert saved == final[contrast]
        assert [row["molecule_id"] for row in saved] == [row["molecule_id"] for row in truth]
    # Complete-context receipt is the worker's separate250-row gate, never
    # inferred from the partial head or merely from two final filenames.
    assert not (output / "private_features/fold_0.receipt.json").exists()
