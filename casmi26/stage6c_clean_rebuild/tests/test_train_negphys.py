"""Synthetic-only CPU tests for original trainer, cache integrity and heldout scoring."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import torch

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_DIR))
import negphys
import prepare_isomers as prep
import train_negphys as trainer


def temporary_root():
    directory = Path(__file__).resolve().parents[4] / "work" / "negphys_driver_synthetic_tests"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class RankingTests(unittest.TestCase):
    def test_random_baseline_and_missing_truth(self):
        result = trainer.rank_statistics(["a", "b"], [0.0, 1.0], "a")
        self.assertEqual(result["rank"], 2)
        self.assertAlmostEqual(result["reciprocal_rank_at_25"], 0.5)
        self.assertAlmostEqual(result["random_mrr_at_25"], 0.75)
        absent = trainer.rank_statistics(["a", "b"], [0.0, 1.0], "z")
        self.assertEqual(absent["random_mrr_at_25"], 0.0)
        self.assertFalse(absent["candidate_covered"])
        self.assertEqual(trainer.rank_statistics(list(map(str, range(30))), list(range(30)), "0")["reciprocal_rank_at_25"], 0)

    def test_training_shortlist_real_members_and_deterministic(self):
        members = [f"real_{index}" for index in range(30)]
        first = trainer.choose_candidates(members, "real_4", 8, random.Random(9))
        second = trainer.choose_candidates(members, "real_4", 8, random.Random(9))
        self.assertEqual(first, second)
        self.assertIn("real_4", first)
        self.assertEqual(len(first), 8)
        self.assertTrue(set(first) <= set(members))
        with self.assertRaises(ValueError):
            trainer.choose_candidates(members, "external_pool_negative", 8, random.Random(1))

    def test_explicit_deadline_and_default_unlimited_training(self):
        deadline = trainer.Deadline(1)
        deadline.started -= 2
        unlimited = trainer.Deadline(None)
        unlimited.started -= 10_000
        unlimited.check()
        self.assertTrue(math.isinf(unlimited.remaining()))
        with self.assertRaises(trainer.DeadlineExceeded):
            deadline.check()
        with self.assertRaises(ValueError):
            trainer.Deadline(-1)

    def test_np_weighting_never_inferred_from_enveda_name(self):
        keys, report = trainer.read_np_keys(None, None, {"A" * 14})
        self.assertFalse(keys)
        self.assertEqual(report["weighted_training_np_identities"], 0)

    def test_cache_no_pickle_binding_and_tamper_fail_closed(self):
        with tempfile.TemporaryDirectory(dir=temporary_root()) as temporary:
            root = Path(temporary) / "cache"
            cache = trainer.FeatureCache(root, {"source_sha256": "verified-synthetic"}, memory_items=1)
            data = {"matrix": np.arange(6, dtype=np.float32).reshape(2, 3), "schema": "synthetic_v1"}
            cache.get("graph", "ABC", lambda: data)
            cache.flush()
            reloaded = trainer.FeatureCache(root, {"source_sha256": "verified-synthetic"})
            np.testing.assert_array_equal(reloaded.get("graph", "ABC", lambda: None)["matrix"], data["matrix"])
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                trainer.FeatureCache(root, {"source_sha256": "wrong"})
            path = root / "graph_ABC.npz"
            with path.open("ab") as stream:
                stream.write(b"tamper")
            fresh = trainer.FeatureCache(root, {"source_sha256": "verified-synthetic"})
            with self.assertRaisesRegex(ValueError, "hash-mismatched"):
                fresh.get("graph", "ABC", lambda: None)
            with self.assertRaisesRegex(ValueError, "object array"):
                cache.get("graph", "OBJECT", lambda: {"bad": {"nested": 1}})


class SyntheticDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rdkit
            import pyarrow
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        prep.require_rdkit()
        torch.set_num_threads(1)

    def fixture(self, directory):
        import pyarrow as pa
        import pyarrow.parquet as pq
        rows = []
        for index, smiles in enumerate(("CCO", "COC", "CCC=O", "CC(=O)C", "C=CCO", "C1COC1")):
            library = "synthetic-official-other" if index < 2 else prep.NP_LIBRARY
            for polarity, adduct in ((1, "[M+H]+"), (-1, "[M-H]-")):
                rows.append({"normalized_smiles": smiles, "ingest_lib": library,
                             "ms2_mzs": [15.0, 25.0, 35.0],
                             "ms2_normalized_intensities": [0.3 + index * 0.01, 1.0, 0.7],
                             "precursor_mz": 60.0 + index, "adduct": adduct,
                             "ionization_mode": "positive" if polarity == 1 else "negative",
                             "collision_energy_ev": [20.0]})
        # An unsupported adduct must appear in the filtering log, never coerce it to H+.
        rows.append({**rows[0], "adduct": "[M+Na]+"})
        source = directory / "synthetic.parquet"
        pq.write_table(pa.Table.from_pylist(rows), source)
        prepared = directory / "prepared"
        arguments = argparse.Namespace(train_parquet=source, output_dir=prepared, holdout_key_file=None,
            max_spectra_per_molecule=3, max_peaks=256, seed=20261210,
            allow_smaller_holdout=True, verify_sha256=prep.sha256_file(source))
        with redirect_stdout(io.StringIO()):
            prep.prepare(arguments)
        return source, prepared

    def test_two_cpu_steps_real_graphs_checkpoint_and_assessment_once(self):
        with tempfile.TemporaryDirectory(dir=temporary_root()) as temporary:
            directory = Path(temporary)
            source, prepared = self.fixture(directory)
            output = directory / "trained"
            calls = []
            original_evaluate = trainer.evaluate
            def counted_evaluate(models, features, split_name, device, chunk_pairs):
                calls.append(split_name)
                return original_evaluate(models, features, split_name, device, chunk_pairs)
            arguments = ["--prepared-dir", str(prepared), "--output-dir", str(output),
                         "--expected-train-sha256", prep.sha256_file(source),
                         "--device", "cpu", "--cpu-threads", "1", "--seeds", "20261210",
                         "--steps-per-seed", "2", "--eval-every", "2", "--hidden-dim", "16",
                         "--chunk-pairs", "4", "--max-train-groups", "1", "--max-seconds", "90"]
            with redirect_stdout(io.StringIO()), mock.patch.object(trainer, "evaluate", counted_evaluate):
                self.assertEqual(trainer.main(arguments), 0)
            report = json.loads((output / "training_report.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["seeds"][0]["steps"], 2)
            self.assertEqual(calls.count("assessment"), 1)
            self.assertEqual(report["assessment_evaluations"], 1)
            self.assertFalse(report["score_gain_claimed"])
            self.assertEqual(report["np_weighting"]["weighted_training_np_identities"], 0)
            self.assertEqual(report["negative_polarity_loss_weight"], 2.0)
            self.assertTrue(any("UnsupportedAdduct" in reason for reason in report["filtered_capability_counts"]))
            self.assertEqual(report["assessment"]["overall"]["queries"], 2)
            checkpoint = output / report["selected_checkpoints"][0]["file"]
            loaded = trainer.load_checkpoint(checkpoint, negphys, torch.device("cpu"))
            self.assertIsInstance(loaded, negphys.NegPhysCrossScorer)
            self.assertTrue(np.isfinite([row["loss"] for row in report["seeds"][0]["losses"]]).all())
            self.assertLess(report["elapsed_seconds"], 90)

    def test_full_training_rows_audited_for_cross_source_leak_even_under_group_cap(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=temporary_root()) as temporary:
            directory = Path(temporary)
            source, prepared = self.fixture(directory)
            training_path = prepared / "train_records.parquet"
            training_rows = pq.read_table(training_path).to_pylist()
            heldout_row = pq.read_table(prepared / "tuning_records.parquet").to_pylist()[0]
            pq.write_table(pa.Table.from_pylist(training_rows + [heldout_row]), training_path)
            metadata_path = prepared / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["files"]["train_records.parquet"]["sha256"] = trainer.digest_file(training_path)
            trainer.dump_json(metadata_path, metadata)
            with self.assertRaisesRegex(ValueError, "held-out identity leaked"):
                trainer.load_prepared(prepared, 1, 20261210, prep.sha256_file(source), trainer.Deadline(60))


if __name__ == "__main__":
    unittest.main()
