"""Tests of replay input boundaries and paired arithmetic, not score evidence."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


PATH = Path(__file__).resolve().parents[1] / "evaluation.py"
SPEC = importlib.util.spec_from_file_location("_stage6b_evaluation_test", PATH)
m = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)


def test_spectrum_resampling_is_reproducible_exact_budget_subset():
    cases = [{"molecule_id": f"case_{i}", "row_ids": list(range(i * 10, i * 10 + 5))} for i in range(100)]
    result, receipt = m.subsample_query_rows(cases)
    assert receipt["actual_spectra"] == 303
    assert receipt["actual_count_histogram"] == {"3": 97, "4": 3}
    assert all(set(new["row_ids"]) <= set(old["row_ids"]) for new, old in zip(result, cases))
    assert m.subsample_query_rows(cases) == (result, receipt)
    assert all(len(c["row_ids"]) == 5 for c in cases), "caller cache must remain intact"


def test_resampling_never_duplicates_spectra_when_population_has_less_than_target():
    cases = [{"molecule_id": "short", "row_ids": [1]}, {"molecule_id": "short2", "row_ids": [2, 3]}]
    result, receipt = m.subsample_query_rows(cases)
    assert receipt["actual_mean_spectra"] == 1.5
    assert result == cases
    assert not receipt["replacement_sampling_used"]


def test_selection_does_not_consult_truth_or_np_annotation():
    original = [{"molecule_id": f"q{i}", "row_ids": list(range(i * 20, i * 20 + 8))} for i in range(20)]
    changed = [{**r, "truth_key": "Z" * 14, "is_np": True, "formula": "C99"} for r in original]
    left, _ = m.subsample_query_rows(original)
    right, _ = m.subsample_query_rows(changed)
    assert [r["row_ids"] for r in left] == [r["row_ids"] for r in right]


def test_resampling_population_cannot_duplicate_a_molecule():
    with pytest.raises(ValueError, match="duplicate a query"):
        m.subsample_query_rows([{"molecule_id": "same", "row_ids": [1]}, {"molecule_id": "same", "row_ids": [2]}])


def test_reference_mask_removes_all_replicates_and_checks_unmapped_literal_alias(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, output = tmp_path / "original.parquet", tmp_path / "masked.parquet"
    original = pa.Table.from_pylist([
        {"normalized_smiles": "known", "ingest_lib": "gnps", "ms2_mzs": [1.0]},
        {"normalized_smiles": "known", "ingest_lib": "enveda-np-examples", "ms2_mzs": [2.0]},
        {"normalized_smiles": "unmapped_alias", "ingest_lib": "massbank", "ms2_mzs": [3.0]},
        {"normalized_smiles": "allowed", "ingest_lib": "gnps", "ms2_mzs": [4.0]},
    ])
    pq.write_table(original, source)
    actual = m.write_masked_reference_train(source, output, denied_keys={"A" * 14},
        witness=SimpleNamespace(row_keys={0: "A" * 14, 1: "A" * 14, 3: "B" * 14}),
        identity=lambda value: "A" * 14 if value == "unmapped_alias" else "B" * 14)
    assert actual["removed_rows"] == 3 and actual["unmapped_rows_literal_identity_checked"] == 1
    assert pq.read_table(output).to_pylist() == original.slice(3, 1).to_pylist()
    assert pq.read_schema(output) == original.schema
    assert not actual["external_reference_inputs_also_masked_here"]
    assert actual["precomputed_baseline_library_caches_must_be_rebuilt_or_identity_filtered"]


def test_observed_query_projection_retains_original_rowids_but_omits_truth(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"normalized_smiles": "LABEL", "molecular_formula": "TRUTH", "ingest_lib": "enveda-np-examples",
         "instrument_type": "timsTOF", "adduct": "[M+H]+", "precursor_mz": 150.0,
         "ms2_mzs": [30.0], "ms2_normalized_intensities": [1.0]},
        {"normalized_smiles": "LABEL2", "molecular_formula": "TRUTH2", "ingest_lib": "enveda-180",
         "instrument_type": "timsTOF", "adduct": "[M-H]-", "precursor_mz": 180.0,
         "ms2_mzs": [40.0], "ms2_normalized_intensities": [1.0]},
    ]), source)
    actual = m.read_original_query_observations(source, {1})
    assert set(actual) == {1} and actual[1]["precursor_mz"] == 180
    assert not {"normalized_smiles", "molecular_formula", "truth_key"}.intersection(actual[1])


def comparison_fixture():
    truth = {"q0": {"truth_key": "A", "fold": 0, "has_negative": False},
             "q1": {"truth_key": "B", "fold": 1, "has_negative": True}}
    base = {"q0": ["Z", "A"], "q1": ["B", "Y"]}
    new = {"q0": ["A", "Z"], "q1": ["B", "Y"]}
    return truth, base, new


def test_real_paired_metric_arithmetic_misses_and_measured_change_fraction():
    truth, base, new = comparison_fixture()
    actual = m.paired_metrics(base, new, truth, identity=lambda x: x, bootstrap=200)
    assert actual["baseline"]["mrr_at_25"] == .75
    assert actual["proposed"]["mrr_at_25"] == 1
    assert actual["mean_paired_rr_delta"] == .25
    assert actual["ranking_change_fraction"] == actual["rank1_change_fraction"] == .5
    assert not actual["change_fraction_target_enforced"]
    assert not actual["unbiased_or_strict_nested_estimate_claimed"]
    assert actual["known_and_unknown_baseline_training_exposure"]
    assert actual["by_negative_observation"]["True"]["mean_paired_rr_delta"] == 0
    assert actual["bootstrap"]["mean_delta_percentile_95_interval"] == [0.0, 0.5]


def test_no_change_is_reported_as_no_change_instead_of_manufactured_target():
    truth, base, _ = comparison_fixture()
    actual = m.paired_metrics(base, base, truth, identity=lambda x: x, bootstrap=50)
    assert actual["ranking_change_fraction"] == actual["mean_paired_rr_delta"] == 0
    assert actual["bootstrap"]["mean_delta_percentile_95_interval"] == [0.0, 0.0]


def test_negative_outcome_is_retained_not_silently_promoted_to_success():
    truth, base, new = comparison_fixture()
    actual = m.paired_metrics(new, base, truth, identity=lambda x: x, bootstrap=50)
    assert actual["mean_paired_rr_delta"] < 0
    assert not actual["non_destructive_checks"]["mean_rr_not_declined"]


def test_truth_missing_from_both_candidate_pools_stays_in_denominator():
    truth, base, new = comparison_fixture()
    base["q1"] = new["q1"] = ["Y"]
    truth["q1"]["forward_available"] = False
    actual = m.paired_metrics(base, new, truth, identity=lambda x: x, bootstrap=50)
    assert actual["molecules"] == 2
    assert actual["baseline"]["mrr_at_25"] == .25
    assert actual["proposed"]["mrr_at_25"] == .5
    assert actual["proposed"]["recall_at_25"] == .5
    assert actual["by_actual_forward_coverage"]["False"]["molecules"] == 1
    assert actual["by_actual_forward_coverage"]["False"]["mean_paired_rr_delta"] == 0


def test_bootstrap_uses_paired_molecules_reproducibly():
    truth, base, new = comparison_fixture()
    assert m.paired_metrics(base, new, truth, identity=lambda x: x, bootstrap=100) == m.paired_metrics(
        base, new, truth, identity=lambda x: x, bootstrap=100)


@pytest.mark.parametrize("bad", [{"q0": ["A"]}, {"q0": ["A"], "q1": []}, {"q0": ["A", "A"], "q1": ["B"]}])
def test_incomplete_or_invalid_prediction_rows_cannot_get_positive_gate(bad):
    truth, base, _ = comparison_fixture()
    with pytest.raises(ValueError):
        m.paired_metrics(base, bad, truth, identity=lambda x: x, bootstrap=5)
