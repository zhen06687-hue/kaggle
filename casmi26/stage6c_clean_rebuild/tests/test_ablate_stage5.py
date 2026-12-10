"""Real tiny own networks/RDKit chemistry plus fold/pool/selection safeguards."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ablate_stage5", BASE / "src/ablate_stage5.py")
ablation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ablation
spec.loader.exec_module(ablation)


def real_models():
    model_path = BASE.parent / "src/models/jestr_mist_retriever.py"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != ablation.SOURCES["src/models/jestr_mist_retriever.py"]:
        raise AssertionError("test must use the actual reviewed own model source")
    prefix = "_stage5_ablation_test"
    for name in (prefix, prefix + ".models", prefix + ".chemistry"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    # Only the version guard dependency is provided here; actual chemistry,
    # transformers, graph construction and fingerprinting remain real.
    guard = types.ModuleType(prefix + ".chemistry.official_identity")
    def assert_rdkit_version():
        from rdkit import rdBase
        if rdBase.rdkitVersion != "2026.03.3":
            raise RuntimeError("pinned RDKit required")
    guard.assert_rdkit_version = assert_rdkit_version
    sys.modules[guard.__name__] = guard
    return ablation.load_source_module(prefix + ".models.jestr_mist_retriever", model_path)


class Stage5AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.models = real_models()

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="ablate-stage5-", dir=BASE / "work")).resolve()
        self.loads = []
        self.runtime = types.SimpleNamespace(models=self.models)
        receipt = {"status": "GREEN", "green": True, "folds": [
            {"fold": fold, "status": "GREEN", "child_checkpoint_sha256": "a"*64}
            for fold in range(5)], "verified_files": []}
        self.receipt = self.root / "reuse.json"
        self.receipt.write_text(json.dumps(receipt))
        def loader(fold):
            self.loads.append(fold)
            torch.manual_seed(10 + fold)
            spectrum = self.models.HierarchicalSpectrumEncoder(
                d_model=16, num_layers=1, aggregation_layers=1, embedding_dim=8,
                heads=4, dropout=0., n_frequencies=2).eval()
            molecular = self.models.MolecularGraphEncoder(
                hidden=16, embedding_dim=8, layers=1).eval()
            return spectrum, molecular, {"d_model": 16, "spectrum_layers": 1}
        self.scorer = ablation.OwnStage5Scorer(
            self.root, self.root, self.receipt, runtime=self.runtime, _loader=loader,
            expected_reuse_sha256=hashlib.sha256(self.receipt.read_bytes()).hexdigest(), device="cpu")

    def tearDown(self):
        self.root.relative_to((BASE / "work").resolve())
        self.assertTrue(self.root.name.startswith("ablate-stage5-"))
        shutil.rmtree(self.root)

    def view(self, size=2, positive=True):
        return {"mz": np.asarray([40., 50., 70.][:size], np.float32),
                "intensity": np.asarray([1., .4, .1][:size], np.float32),
                "precursor_mz": 100.,
                "metadata": np.asarray([positive, not positive, .2, .2, .2, 1., 0., 1.], np.float32)}

    def request(self, key="q0", fold=2, count=2):
        return {"molecule_id": key, "fold": fold, "spectra": [self.view(count)],
                "candidates": [{"candidate_id": "ethanol", "smiles": "CCO"},
                               {"candidate_id": "acid", "smiles": "CC(=O)O"}]}

    def test_bounded_model_cache_is_numerically_identical_and_clearable(self):
        uncached, _ = self.scorer.score_fold(2, [self.request()])
        self.scorer.cache_models = True
        first, _ = self.scorer.score_fold(2, [self.request()])
        second, report = self.scorer.score_fold(2, [self.request()])
        np.testing.assert_array_equal(uncached[0]["scores"], first[0]["scores"])
        np.testing.assert_array_equal(first[0]["scores"], second[0]["scores"])
        self.assertEqual(self.loads, [2, 2])
        self.assertEqual(report["model_cache_entries"], 1)
        self.assertEqual(report["model_cache_hits"], 1)
        self.scorer.clear_model_cache()
        self.assertFalse(self.scorer._model_cache)
        self.scorer.score_fold(2, [self.request()])
        self.assertEqual(self.loads, [2, 2, 2])

    def test_real_network_scores_only_requested_fold_and_keeps_native_width(self):
        output, report = self.scorer.score_fold(2, [self.request(), self.request("q1", count=3)])
        self.assertEqual(self.loads, [2])
        self.assertEqual(self.scorer.loaded_folds, [2])
        self.assertEqual(report["fingerprint_bits"], 4263)
        self.assertEqual(output[0]["scores"].shape, (2, 3))
        self.assertTrue(np.isfinite(output[0]["scores"]).all())

    def test_wrong_fold_is_rejected_before_any_weight_loader(self):
        with self.assertRaisesRegex(ValueError, "exact excluded fold"):
            self.scorer.score_fold(1, [self.request(fold=2)])
        self.assertEqual(self.loads, [])

    def test_real_graph_fingerprint_matches_full_morgan_plus_maccs_contract(self):
        from rdkit import Chem, DataStructs
        from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
        graph = self.models.molecular_graph_batch(["CCO"])
        molecule = Chem.MolFromSmiles("CCO")
        morgan = np.zeros(4096, np.uint8)
        maccs = np.zeros(167, np.uint8)
        DataStructs.ConvertToNumpyArray(rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=4096, includeChirality=False).GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        np.testing.assert_array_equal(graph["fingerprints"][0].numpy(), np.concatenate([morgan, maccs]))
        self.assertEqual(graph["fingerprints"].shape, (1, 4263))
        self.assertEqual(graph["node_features"].shape[1], 32)

    def test_final_real_fingerprint_bit_is_scored_but_padding_bit_is_rejected(self):
        logits = torch.full((1, 4263), -20.)
        logits[0, -1] = 20.
        targets = torch.zeros(2, 4263)
        targets[0, -1], targets[1, 0] = 1., 1.
        z = torch.tensor([[1., 0.]])
        vectors = torch.tensor([[1., 0.], [1., 0.]])
        scores = ablation.native_scores(z, logits, vectors, targets)
        self.assertGreater(scores[0, 0, 1].item(), scores[0, 1, 1].item())
        self.assertGreater(scores[0, 0, 2].item(), scores[0, 1, 2].item())
        with self.assertRaisesRegex(ValueError, "width mismatch"):
            ablation.native_scores(z, torch.zeros(1, 4264), vectors, torch.zeros(2, 4264))

    def test_real_transformer_ignores_adversarial_padding(self):
        spectrum, _, _ = self.scorer.load_fold(0)
        tensors = ablation.collate_views([[self.view(2)], [self.view(3), self.view(1)]])
        changed = {key: value.clone() for key, value in tensors.items()}
        changed["mz"][~changed["peak_mask"]] = float("nan")
        changed["intensity"][~changed["peak_mask"]] = 9999.
        changed["metadata"][~changed["spectrum_mask"]] = float("nan")
        with torch.inference_mode():
            a, b = spectrum(**tensors), spectrum(**changed)
        torch.testing.assert_close(a["embedding"], b["embedding"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(a["fingerprint_logits"], b["fingerprint_logits"], atol=1e-6, rtol=1e-6)

    def test_three_view_sampling_preserves_available_polarities(self):
        bank = {0: self.view(2, False), 1: self.view(2, False),
                2: self.view(2, False), 3: self.view(2, True)}
        store = types.SimpleNamespace(spectrum=lambda row_id: bank[row_id])
        selected = ablation.choose_views(list(bank), store, maximum=2)
        self.assertTrue(any(bank[row]["metadata"][0] for row in selected))
        self.assertTrue(any(bank[row]["metadata"][1] for row in selected))

    def test_missing_instrument_is_not_silently_guessed(self):
        with self.assertRaisesRegex(ValueError, "instrument_type"):
            self.scorer.observed_views([{"ms2_mzs": [10.], "ms2_normalized_intensities": [1.],
                                         "precursor_mz": 50.}])

    def test_fold_map_uses_canonical_aliases_not_unverified_old_key(self):
        def canonical(smiles):
            from rdkit import Chem
            from rdkit.Chem.MolStandardize import rdMolStandardize
            molecule = Chem.MolFromSmiles(smiles)
            Chem.RemoveStereochemistry(molecule)
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
            return Chem.MolToInchiKey(molecule).split("-")[0]
        truth = {0: [{"molecule_id": "legacy0", "normalized_smiles": "CCO"}],
                 1: [{"molecule_id": "legacy1", "normalized_smiles": "CC(=O)O"}]}
        mapping, aliases = ablation.map_query_folds(truth, canonical)
        self.assertEqual(mapping[canonical("OCC")], 0)
        self.assertEqual(aliases[(0, "legacy0")], canonical("CCO"))
        truth[1].append({"molecule_id": "alias", "normalized_smiles": "OCC"})
        with self.assertRaisesRegex(ValueError, "multiple held-out folds"):
            ablation.map_query_folds(truth, canonical)

    def test_mass_union_has_no_truth_injection_and_uses_both_polarities(self):
        proton = 1.0072764666
        neutral = lambda mz, adduct: mz-proton if adduct == "[M+H]+" else mz+proton
        masses = np.asarray([100., 100.0005, 150.])
        rows = [{"precursor_mz": 100.+proton, "adduct": "[M+H]+"},
                {"precursor_mz": 100.-proton, "adduct": "[M-H]-"}]
        pool, report = ablation.mass_pool(masses, rows, neutral, ppm=10.)
        self.assertEqual(pool.tolist(), [0, 1])
        self.assertEqual(report["max_candidate_view_support"], 2)
        self.assertFalse(report["truth_forced_into_pool"])
        with self.assertRaisesRegex(ValueError, "at least 10"):
            ablation.mass_pool(masses, rows, neutral, ppm=3.)

    def test_random_expected_mrr_uses_identical_covered_candidate_set(self):
        row = {"candidate_ids": ["a", "b"], "scores": np.asarray([[1., 0., 0.], [0., 1., 1.]]),
               "truth_key": "b", "fold": 0, "polarity": "negative_only"}
        report = ablation.summarize([row], 0.)
        self.assertEqual(report["mrr_at_25"]["random_same_candidates"], .75)
        row["truth_key"] = "not-in-gallery"
        self.assertEqual(ablation.summarize([row], 0.)["mrr_at_25"]["random_same_candidates"], 0.)

    def test_assessment_labels_are_rejected_by_tuning_entry(self):
        row = {"partition": "assessment", "candidate_ids": ["a", "b"],
               "scores": np.asarray([[1., 0., 0.], [0., 1., 1.]]), "truth_key": "b"}
        with self.assertRaisesRegex(ValueError, "tuning rows only"):
            ablation.tune_fusion([row])
        row["partition"] = "tuning"
        weight, _ = ablation.tune_fusion([row])
        self.assertGreater(weight, 0.)

    def test_uninformative_fingerprint_tie_prefers_cosine(self):
        row = {"partition": "tuning", "candidate_ids": ["a", "b"],
               "scores": np.asarray([[1., 0., 0.], [0., 0., 0.]]), "truth_key": "a"}
        self.assertEqual(ablation.tune_fusion([row])[0], 0.)


if __name__ == "__main__":
    unittest.main()

