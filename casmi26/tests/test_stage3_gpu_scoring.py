"""Real query batching, exact CPU preparation, and measured FP32 parity."""
from copy import deepcopy

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder, molecular_graph_batch
from src.pipeline.stage3_evaluation import (
    Candidate, FoldCandidatePolicy, OriginalCandidateCatalogue, RetrieverPredictor,
    candidate_from_smiles, collect_query_features, collate_observed, rank_feature_rows,
)
from src.pipeline.stage3_gpu_scoring import (
    collate_retriever_groups, compare_neural_batches, finalize_query_features,
    prepare_query_features, score_retriever_many, score_reference_prepared, refine_near_tie_scores,
    compare_neural_reference_ties,
)


def _mass(smiles):
    return float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))


def _observed(index=0, *, mass=90.):
    return [{"precursor_mz": mass + 1.007276452, "adduct": "[M+H]+", "ionization_mode": "positive",
             "ms2_mzs": [10. + i for i in range(1 + (index + s) % 19)],
             "ms2_normalized_intensities": [1. / (i + 1) for i in range(1 + (index + s) % 19)],
             "collision_energy_ev": [float(index % 30)]} for s in range(1 + index % 4)]


def _predictor():
    torch.manual_seed(5521)
    torch.set_num_threads(2)
    spectrum = HierarchicalSpectrumEncoder(d_model=32, num_layers=2, aggregation_layers=2,
        embedding_dim=16, heads=4, n_frequencies=8, dropout=0.).eval().float()
    molecular = MolecularGraphEncoder(hidden=32, layers=2, embedding_dim=16).eval().float()
    return RetrieverPredictor(spectrum, molecular, provenance={"checkpoint_sha256": "a" * 64,
                                                               "excluded_training_folds": [0]}, batch_size=2)


def test_real_batch32_forward_matches_single_queries_and_records_numeric_error():
    predictor = _predictor()
    groups = [_observed(i) for i in range(32)]
    structures = [candidate_from_smiles(s) for s in ["CCO", "CCN", "c1ccccc1", "CCO.O", "[Na+].[Cl-]"]]
    candidates = [structures[:1 + i % len(structures)] for i in range(32)]
    candidates[11] = []
    calls = []
    hook = predictor.spectrum.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs["mz"].shape[0]), with_kwargs=True)
    try:
        reference = [predictor.score(group, rows) for group, rows in zip(groups, candidates)]
        calls.clear()
        batched = score_retriever_many(predictor, groups, candidates, query_batch_size=32, candidate_batch_size=3)
        assert calls == [31], "All nonempty queries must share a real spectrum forward"
    finally:
        hook.remove()
    parity = compare_neural_batches(reference, batched, candidates)
    assert parity["fp32_within_1e_5"]
    assert parity["rank_mismatch_queries"] == {"cosine_top25": 0, "fingerprint_top25": 0}
    assert batched[11].shape == (0, 2)
    assert all(result.dtype == np.float64 for result in batched)
    for before, after in zip(reference, batched):
        assert np.allclose(before, after, atol=1e-5, rtol=0.)


def test_collation_preserves_empty_valid_spectrum_and_all_single_query_features():
    groups = [_observed(0), _observed(19)]
    groups[0].append({"precursor_mz": 100., "adduct": "[M+H]+", "ms2_mzs": [],
                      "ms2_normalized_intensities": []})
    together = collate_retriever_groups(groups)
    for i, group in enumerate(groups):
        original = collate_observed(group)
        s, p = original["mz"].shape[1:]
        for name in ("mz", "intensity", "peak_mask"):
            assert torch.equal(together[name][i, :s, :p], original[name][0])
        for name in ("precursor_mz", "metadata", "spectrum_mask"):
            assert torch.equal(together[name][i, :s], original[name][0])
    assert together["spectrum_mask"][0, 1] and not together["peak_mask"][0, 1].any()
    with pytest.raises(ValueError):
        collate_retriever_groups([])


def _fold(path):
    path.mkdir()
    structures = ["CCO", "CCO.O", "c1ccccc1", "[Na+].[Cl-]"]
    pl.DataFrame({"normalized_smiles": structures,
                  "exact_neutral_mass": [_mass(s) for s in structures]}).write_parquet(path / "candidate_structures.parquet")
    forbidden = candidate_from_smiles("c1ccccc1").key
    pl.DataFrame({"tautomer_inchikey14": [forbidden]}).write_parquet(path / "forbidden_candidate_keys.parquet")
    pl.DataFrame({"normalized_smiles": ["c1ccccc1"], "novelty_class": [3]}).write_parquet(path / "ground_truth.parquet")
    return OriginalCandidateCatalogue(path / "candidate_structures.parquet"), FoldCandidatePolicy(path)


@pytest.mark.parametrize("include_formula", [False, True])
def test_prepare_finalize_exact_original_features_and_tie_order_without_repeating_chemistry(tmp_path, include_formula):
    originals, policy = _fold(tmp_path / "fold")
    calls = []
    def stage2(observed):
        calls.append(1)
        return [{"smiles": s, "fused_score": .5, "candidate_origin": "generated_from_allowed_reference_parent"}
                for s in ["CCO", "c1ccccc1", "CCO.O", "[Na+].[Cl-]"]]
    class Retriever:
        provenance = {"excluded_training_folds": [0], "checkpoint_sha256": "a" * 64}
        def score(self, observed, candidates): return np.tile([.2, .3], (len(candidates), 1))
    class Formula:
        provenance = {"excluded_training_folds": [0], "checkpoint_sha256": "b" * 64}
        def predict(self, observed): return {"status": "ok", "probabilities": {"C2H6O": .6, "C6H6": .4}, "diagnostics": {"x": 1}}
    observed = _observed(mass=_mass("CCO"))
    formula = Formula() if include_formula else None
    reference = collect_query_features(observed, originals, policy, Retriever(), stage2_predictor=stage2, formula_predictor=formula)
    calls.clear()
    prepared = prepare_query_features(observed, originals, policy, retriever_provenance=Retriever.provenance, stage2_predictor=stage2)
    assert len(calls) == 1
    baseline = deepcopy(prepared.features)
    result = finalize_query_features(prepared, Retriever().score(observed, prepared.candidates),
        formula_prediction=formula.predict(observed) if formula else None,
        formula_provenance=formula.provenance if formula else None)
    assert len(calls) == 1 and prepared.features == baseline and result == reference
    assert list(result["candidates"][0]["features"]) == ["stage2", "cosine", "fingerprint", "formula", "np_prior"]
    for weights in ({"cosine": 1.}, {"fingerprint": 1.}, {"stage2": .3, "cosine": .2, "fingerprint": .5}):
        assert rank_feature_rows(result, weights) == rank_feature_rows(reference, weights)
    with pytest.raises(ValueError, match="candidate-aligned"):
        finalize_query_features(prepared, np.zeros((1, 2)))


def test_provider_is_bound_to_model_and_missing_candidates_use_current_tower():
    predictor = _predictor()
    candidates = [candidate_from_smiles(s) for s in ["CCO", "CCN", "c1ccccc1"]]
    groups = [_observed(1), _observed(4)]
    class Provider:
        checkpoint_sha256 = "a" * 64
        def lookup_many(self, candidates, *, device):
            found = torch.tensor([row.smiles == "CCO" for row in candidates], device=device)
            graph = molecular_graph_batch([row.smiles for row in candidates], device=device)
            return {"embeddings": predictor.molecular(**graph).float() * 1.001, "fingerprints": graph["fingerprints"], "found": found}
    expected = score_retriever_many(predictor, groups, [candidates] * 2)
    actual = score_retriever_many(predictor, groups, [candidates] * 2, molecular_provider=Provider())
    assert all(np.allclose(x, y, atol=1e-5, rtol=0.) for x, y in zip(expected, actual))
    provider = Provider()
    provider.checkpoint_sha256 = "wrong fold"
    with pytest.raises(ValueError, match="another checkpoint"):
        score_retriever_many(predictor, groups, [candidates] * 2, molecular_provider=provider)


def test_batch_contract_rejects_changed_precision_training_mode_and_bad_alignment():
    predictor = _predictor()
    candidate = candidate_from_smiles("CCO")
    with pytest.raises(ValueError, match="must align"):
        score_retriever_many(predictor, [_observed()], [])
    predictor.spectrum.train()
    with pytest.raises(ValueError, match="eval mode"):
        score_retriever_many(predictor, [_observed()], [[candidate]])
    predictor.spectrum.eval().half()
    with pytest.raises(ValueError, match="FP32"):
        score_retriever_many(predictor, [_observed()], [[candidate]])


def test_ambient_autocast_does_not_silently_change_fp32_batch_precision():
    predictor = _predictor()
    groups = [_observed(1), _observed(7)]
    candidates = [[candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]] * 2
    baseline = score_retriever_many(predictor, groups, candidates)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = score_retriever_many(predictor, groups, candidates)
    assert all(np.array_equal(x, y) for x, y in zip(baseline, actual))


def test_verified_prepared_graph_scoring_and_reference_never_recompute_chemistry(monkeypatch):
    from src.data.stage3_prepared_graphs import prepare_molecular_graph_features
    from src.models import jestr_mist_retriever as graph_model
    from rdkit.Chem.MolStandardize import rdMolStandardize
    predictor = _predictor()
    predictor.batch_size = 128
    candidates = [candidate_from_smiles(s) for s in ("CCO", "CCN", "CCO.O", "[Na+].[Cl-]")]
    groups = [_observed(i) for i in range(8)]
    candidate_groups = [candidates[:1 + i % len(candidates)] for i in range(8)]
    prepared = prepare_molecular_graph_features(candidates)
    old = [predictor.score(group, rows) for group, rows in zip(groups, candidate_groups)]
    def forbidden(*args, **kwargs):
        pytest.fail("Verified graph scoring/reference must never rerun parent RDKit")
    monkeypatch.setattr(rdMolStandardize, "TautomerEnumerator", forbidden)
    monkeypatch.setattr(Chem, "MolFromSmiles", forbidden)
    monkeypatch.setattr(graph_model, "molecular_graph_batch", forbidden)
    reference = [score_reference_prepared(predictor, group, rows, prepared) for group, rows in zip(groups, candidate_groups)]
    assert all(np.array_equal(a, b) for a, b in zip(old, reference))
    actual = score_retriever_many(predictor, groups, candidate_groups, prepared_graphs=[prepared] * len(groups),
                                  query_batch_size=8, candidate_batch_size=3)
    assert compare_neural_batches(old, actual, candidate_groups)["fp32_within_1e_5"]


def test_missing_prepared_input_cannot_fall_back_to_serial_rdkit(monkeypatch):
    from src.data.stage3_prepared_graphs import prepare_molecular_graph_features
    from src.models import jestr_mist_retriever as graph_model
    predictor = _predictor()
    candidates = [candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]
    prepared = prepare_molecular_graph_features(candidates[:1])
    def forbidden(*args, **kwargs):
        pytest.fail("Missing verified graph inputs must fail, never fall back to parent RDKit")
    monkeypatch.setattr(graph_model, "molecular_graph_batch", forbidden)
    with pytest.raises(ValueError, match="not covered"):
        score_retriever_many(predictor, [_observed()], [candidates], prepared_graphs=prepared)
    with pytest.raises(ValueError, match="not covered"):
        score_reference_prepared(predictor, _observed(), candidates, prepared)


def test_near_tie_refines_only_ambiguous_complete_groups_using_verified_reference(monkeypatch):
    from src.data.stage3_prepared_graphs import prepare_molecular_graph_features
    from src.models import jestr_mist_retriever as graph_model
    predictor = _predictor()
    predictor.batch_size = 128
    candidates = [candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]
    groups = [_observed(0), _observed(4), _observed(9)]
    candidate_groups = [candidates[:1], candidates, candidates]
    prepared = prepare_molecular_graph_features(candidates)
    original = [score_reference_prepared(predictor, group, rows, prepared).astype(np.float64)
                for group, rows in zip(groups, candidate_groups)]
    raw = [values.copy() for values in original]
    raw[0][0, 0] += 1e-7
    raw[1][0, 0] += 1e-7
    assert min(abs(raw[2][0] - raw[2][1])) > 1e-6
    def forbidden(*args, **kwargs):
        pytest.fail("Near-tie fallback must never call serial parent chemistry")
    monkeypatch.setattr(graph_model, "molecular_graph_batch", forbidden)
    refined, report = refine_near_tie_scores(predictor, groups, candidate_groups, raw,
        prepared_graphs=[prepared] * 3, band=1e-6,
        ranking_scores={"fixed_prior": [np.array([.5]), np.array([.5, .5 + 1e-8]), np.array([.2, .8])]})
    assert report["refined_group_indices"] == [1] and report["reference_candidate_rows"] == 2
    assert report["trigger_channels"] == {"1": ["fixed_prior"]}
    assert np.array_equal(refined[0], raw[0]) and np.array_equal(refined[1], original[1])
    assert np.array_equal(refined[2], raw[2]) and not report["raw_to_refined"]["bit_exact"]
    assert report["raw_to_refined"]["max_abs_cosine_difference"] > 0


def test_secondary_comparator_keeps_exact_rank_change_but_accepts_only_small_inversions():
    candidates = [[candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]]
    reference = [np.array([[.5, .2], [.5 + 1e-7, .3]])]
    actual = [np.array([[.5 + 1e-7, .2], [.5, .3]])]
    report = compare_neural_reference_ties(reference, actual, candidates)
    assert report["passed"] and report["score_bound_passed"] and report["inversion_band_passed"]
    assert report["exact_rank_mismatch_queries"] == {"cosine_top25": 1, "fingerprint_top25": 0}
    assert report["raw_exact_comparison"]["rank_mismatch_queries"]["cosine_top25"] == 1
    assert 0 < report["maximum_reference_inversion_gap"] < 1e-5
    assert report["all_candidate_inversions_checked"] and not report["outside_band_witnesses"]
    assert np.array_equal(actual[0], np.array([[.5 + 1e-7, .2], [.5, .3]])), "Diagnostic must not change scores"


def test_secondary_comparator_rejects_inversion_outside_band_even_when_score_bound_passes():
    candidates = [[candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]]
    # Each individual perturbation is8e-6 (<1e-5), but their1.5e-5 rank reversal
    # exceeds the independently declared1e-5 near-tie band and must be rejected.
    reference = [np.array([[.5, .2], [.500015, .3]])]
    actual = [np.array([[.500008, .2], [.500007, .3]])]
    report = compare_neural_reference_ties(reference, actual, candidates)
    assert report["score_bound_passed"] and not report["inversion_band_passed"] and not report["passed"]
    assert report["outside_band_witnesses"] and report["maximum_reference_inversion_gap"] > report["rank_band"]


def test_secondary_comparator_checks_actual_gaps_score_limit_and_below_top25_inversions():
    rows = [candidate_from_smiles("CCO"), candidate_from_smiles("CCN")]
    # Reference is tied; the actual gap, rather than reference gap, violates band.
    report = compare_neural_reference_ties([np.array([[.5, .2], [.5, .3]])],
        [np.array([[.499992, .2], [.500008, .3]])], [rows])
    assert report["score_bound_passed"] and not report["inversion_band_passed"]
    large_error = compare_neural_reference_ties([np.array([[.5, .2], [.6, .3]])],
        [np.array([[.50002, .2], [.6, .3]])], [rows])
    assert not large_error["score_bound_passed"] and not large_error["passed"]
    candidates = [Candidate(f"C{i}", f"K{i:013d}", 100., "C") for i in range(28)]
    before = np.column_stack((np.r_[np.linspace(.9, .6, 26), .5, .500015], np.linspace(.9, .1, 28)))
    after = before.copy()
    after[26, 0], after[27, 0] = .500008, .500007
    report = compare_neural_reference_ties([before], [after], [candidates])
    assert report["exact_rank_mismatch_queries"]["cosine_top25"] == 0
    assert not report["passed"], "A below-Top25 inversion outside the band is still forbidden"


def test_inversion_extrema_match_exhaustive_pairwise_oracle():
    from src.pipeline.stage3_gpu_scoring import _maximum_inverted_score_gap
    rng = np.random.default_rng(893)
    for n in range(2, 25):
        a = rng.integers(-5, 6, size=n).astype(np.float64)
        b = rng.integers(-5, 6, size=n).astype(np.float64)
        first = sorted(range(n), key=lambda i: (-a[i], i))
        second = sorted(range(n), key=lambda i: (-b[i], i))
        positions = {index: rank for rank, index in enumerate(second)}
        gaps = [float(a[left] - a[right]) for rank, left in enumerate(first)
                for right in first[rank + 1:] if positions[left] > positions[right]]
        maximum, witness, rows = _maximum_inverted_score_gap(first, second, a)
        assert maximum == max(gaps, default=0.)
        assert bool(rows) == bool(gaps) and (witness is not None) == bool(gaps)
