"""Test source composition and honest gates, never execute baseline/model code."""
from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import lzma
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("_stage6b_exploratory_builder_test", ROOT / "build_exploratory_validation.py")
m = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)


def unpack_source(source):
    tree = ast.parse(source)
    payload = next(node.value.value for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_s6b_unpack_payload" for target in node.targets))
    return lzma.decompress(base64.b85decode(payload)).decode()


def test_packed_sources_are_exact_hash_bound_and_bounded():
    original = "answer = 7\n# reviewed source\n"
    packed = m._pack_source(original, "boundary.py")
    assert unpack_source(packed) == original
    assert hashlib.sha256(original.encode()).hexdigest() in packed
    assert "max_length=5000001" in packed and "unused_data" in packed
    compile(packed, "test_builder_wrapper", "exec")


def test_preparation_does_not_change_platform_rerun_flag_and_requires_exact_sources():
    ast.parse(m.PREPARATION_PREFIX); ast.parse(m.PREPARATION_RUNTIME)
    source = m.PREPARATION_PREFIX + m.PREPARATION_RUNTIME
    assert "os.getenv('KAGGLE_IS_COMPETITION_RERUN')" in source
    assert "os.environ['KAGGLE_IS_COMPETITION_RERUN']=" not in source
    assert "S6B_REFERENCE_MASK_MODULE" in source and "S6B_REFERENCE_MASK_SOURCE_SHA256" in source
    assert "prepare_validation_view(" in source
    assert "no silent alternate-source fallback" in source
    assert "torch.cuda.device_count()!=2" in source
    assert "RuntimeError('Expected actual Tesla T4 allocation')" in source


def test_analysis_requires_actual_mask_closure_and_parity_before_model_scoring():
    ast.parse(m.ANALYSIS_RUNTIME)
    body = m.ANALYSIS_RUNTIME
    assert body.index("verify_event_closure(") < body.index("_S6B_SCORED=_S6B_BRIDGE.score_cache_by_heldout_fold")
    assert body.index("_S6B_PARITY=_S6B_COUNTERFACTUAL.replay_experiment") < body.index("_S6B_SCORED=_S6B_BRIDGE.score_cache_by_heldout_fold")
    assert "if _S6B_MASK_CLOSURE.get('verified') is not True:" in body
    assert "set(_S6B_TRUTH)!=set(_S6B_CACHE['query_order'])" in body
    assert "original_molecular_folds_and_query_rowsets_recovered" in body
    assert "private_truth.parquet" in body and "private_adapter_requests.json" in body
    assert body.count("orthogonal_reranker=_S6B_HOOKS.rerank_with_orthogonal") == 2


def test_policy_is_predeclared_exploratory_and_cannot_manufacture_nonzero_gain():
    body = m.ANALYSIS_RUNTIME
    assert "negative_weight=.15,positive_weight=.08,c2_veto_margin=1.0,c2_priority_weight=0.0" in body
    assert "_S6B_SELECTED=None" in body
    assert "metric['ranking_change_fraction']>0" in body
    assert "metric['non_destructive_checks']['mean_rr_not_declined']" in body
    assert "metric['non_destructive_checks']['rank1_recall_not_declined']" in body
    assert "'stable_positive_validation_gain':False" in body
    assert "'base_checkpoint_exclusion_verified':False" in body
    assert "'change_fraction_target_forced':False" in body
    assert "'all_three_np_classes_evaluated':False" in body
    assert "known_and_unknown_baseline_training_exposure" in body
    assert "competition_submission_performed':False" in body


def test_public_report_does_not_embed_private_c2_candidate_selections():
    body = m.ANALYSIS_RUNTIME
    assert "if key not in ('baseline_c2','fusion_c2','guarded_c2')" in body
    assert "private_raw_scores_sha256" in body
    assert "private_counterfactual_predictions_sha256" in body
    assert "raw_scores_and_truth_stay_in_private_work_directory" in body


def test_build_preserves_original_notebook_and_mounts_when_mask_source_ready(tmp_path):
    if not (ROOT / "reference_masking.py").is_file():
        pytest.skip("reference masking source is being produced by its assigned owner")
    before = (ROOT / "baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb").read_bytes()
    output = tmp_path / "generated"
    receipt = m.build(output_dir=output)
    assert receipt["status"] == "SOURCE_BUILT_NOT_EXECUTED"
    assert receipt["notebook_bytes"] < m.MAX_NOTEBOOK_BYTES
    assert receipt["sdk_normalized_source_utf8_bytes"] < m.MAX_SDK_SOURCE_BYTES
    assert not receipt["reference_mask_runtime_verified_by_build"]
    assert not receipt["actual_model_or_label_evaluation_executed_by_build"]
    notebook = json.loads((output / "stage6b_validation.ipynb").read_text())
    assert len(m.sdk_normalized_source(notebook)) == receipt["sdk_normalized_source_utf8_bytes"]
    metadata = json.loads((output / "kernel-metadata.json").read_text())
    original_metadata = json.loads((ROOT / "baseline/kernel-metadata.json").read_text())
    assert metadata["id"] == "zgs6666/casmi26-slot1-0531-development-validation"
    assert metadata["id"] != original_metadata["id"]
    assert metadata["is_private"] and metadata["enable_gpu"] and not metadata["enable_internet"]
    assert set(metadata["dataset_sources"]) == set(original_metadata["dataset_sources"]) | {
        "zgs6666/casmi26-stage5-clean-gpu-assets/2"}
    assert metadata["competition_sources"] == original_metadata["competition_sources"]
    assert metadata["kernel_sources"] == original_metadata["kernel_sources"]
    preparation = unpack_source(notebook["cells"][0]["source"])
    analysis = unpack_source(notebook["cells"][-1]["source"])
    ast.parse(preparation); ast.parse(analysis)
    assert "# Source/wheels first; no large catalogue scan or copy here." in preparation
    assert "Path('/kaggle/temp/casmi26-stage6b-validation')" in preparation
    assert m.MANIFEST_SHA256 in preparation and m.CV_CONTRACT_SHA256 in preparation
    assert (ROOT / "baseline/casmi26-lb-0-531-neural-rank-1-swap.ipynb").read_bytes() == before
    assert all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")
    markdown = "\n".join(cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    assert "### Upstream Acknowledgements" in markdown
    assert "José Pedro Solano" in markdown and "dennis6886" in markdown
    assert "josepedrosolano/casmi26-v66ag?scriptVersionId=376615142" in markdown
    with pytest.raises(FileExistsError, match="Preserve previous generated"):
        m.build(output_dir=output)
