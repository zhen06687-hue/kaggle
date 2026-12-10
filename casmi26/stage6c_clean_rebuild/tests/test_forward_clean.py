"""Focused policy/provenance tests. No real checkpoint is deserialized."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import verify_forward_assets as gate
import forward_clean as forward


class GateTests(unittest.TestCase):
    def test_independently_pinned_commit_tree(self):
        self.assertEqual(len(gate.AUTHOR_BLOBS), 118)
        self.assertEqual(gate.COMMIT, "e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6")
        self.assertIn("src/ms_pred/glacier/train_joint.py", gate.AUTHOR_BLOBS)
        self.assertIn("src/ms_pred/iceberg/train_gen.py", gate.AUTHOR_BLOBS)
        self.assertEqual(gate.OWN_SOURCES["src/models/forward_sim_wrapper.py"],
                         "c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037")

    def test_dropbox_optional_tracking_is_not_a_different_release(self):
        url = gate.RELEASES["iceberg"]["url"]
        readme = url.replace("dl=1", "st=abc&dl=0") + "\n" + gate.RELEASES["glacier"]["url"]
        self.assertEqual(set(gate.readme_binding(readme)), {"iceberg", "glacier"})
        with self.assertRaises(ValueError):
            gate.readme_binding(readme.replace("kwm35", "different"))
        with self.assertRaises(ValueError):
            gate.canonical_dropbox(url + "&unknown=yes")

    def test_source_blob_and_exact_file_set(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            relative = "src/ms_pred/example.py"
            path = root / relative
            path.parent.mkdir(parents=True)
            data = b"VALUE = 'source only'\n"
            path.write_bytes(data)
            blobs = {relative: gate.git_blob(data)}
            digest = hashlib.sha256(relative.encode() + b"\0" + hashlib.sha256(data).digest()).hexdigest()
            self.assertEqual(len(gate.verify_author_tree(root, blobs, digest)), 1)
            path.write_bytes(data + b"# changed\n")
            with self.assertRaisesRegex(ValueError, "blob"):
                gate.verify_author_tree(root, blobs, digest)
            path.write_bytes(data)
            (path.parent / "extra.py").write_text("pass\n")
            with self.assertRaisesRegex(ValueError, "file set"):
                gate.verify_author_tree(root, blobs, digest)

    def test_source_symlink_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "bundle"
            root.mkdir()
            outside = Path(folder) / "outside.py"
            outside.write_text("pass\n")
            with self.assertRaises(ValueError):
                gate.inside(root, "../outside.py")

    def test_zip_member_binding_without_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "author.zip"
            data = b"not a pickle; bytes may only be hashed"
            expected = hashlib.sha256(data).hexdigest()
            specs = {"gen": ("irrelevant", expected, "gen/best.ckpt")}
            with zipfile.ZipFile(path, "w") as output:
                output.writestr("release/gen/best.ckpt", data)
            self.assertEqual(gate.verify_archive_members(path, specs)["gen"]["sha256"], expected)
            with zipfile.ZipFile(path, "w") as output:
                output.writestr("release/gen/best.ckpt", data + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA"):
                gate.verify_archive_members(path, specs)

    def test_zip_ambiguous_member_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "author.zip"
            specs = {"gen": ("x", hashlib.sha256(b"a").hexdigest(), "gen/best.ckpt")}
            with zipfile.ZipFile(path, "w") as output:
                output.writestr("a/gen/best.ckpt", b"a")
                output.writestr("b/gen/best.ckpt", b"a")
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                gate.verify_archive_members(path, specs)

    def test_green_boolean_cannot_override_current_byte_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gate.json"
            report = {"schema": gate.SCHEMA, "status": "GREEN", "green": True,
                      "root": str(Path(folder).resolve()), "own_source_root": str(Path(folder).resolve()),
                      "source_root": "unused", "author_readme": "unused", "spectral_source": "unused"}
            path.write_text(json.dumps(report))
            with mock.patch.object(gate, "verify_assets", side_effect=ValueError("current bytes changed")):
                with self.assertRaisesRegex(ValueError, "current bytes"):
                    forward.checked_gate(folder, folder, path, gate.sha256(path))
            with self.assertRaisesRegex(ValueError, "SHA"):
                forward.checked_gate(folder, folder, path, "0" * 64)


def view(**changes):
    result = {"mzs": [50., 80.], "intensities": [.3, .7], "precursor_mz": 150.,
              "adduct": "[M+H]+", "polarity": "positive",
              "instrument_type": "timsTOF Pro", "collision_energy_ev": [20.]}
    result.update(changes)
    return result


class FakeWrapper:
    FEATURE_NAMES = forward.FEATURE_NAMES

    class ObservedSpectrum:
        def __init__(self, **fields):
            vars(self).update(fields)

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def score_candidates_many(self, groups, observed, simulators, *, top_k):
        self.calls.append((groups, observed, top_k))
        if self.fail:
            raise RuntimeError("actual backend failure")
        output = {}
        for query, candidates in groups.items():
            assert len(observed[query]) == 1
            assert observed[query][0].adduct == "[M+H]+"
            output[query] = {}
            for i, candidate in enumerate(candidates):
                row = dict.fromkeys(self.FEATURE_NAMES, 0.)
                if i < top_k:
                    row.update(iceberg_entropy=.7, iceberg_cosine=.8, iceberg_available=1.,
                               glacier_entropy=.6, glacier_cosine=.9, glacier_available=1.,
                               forward_any_available=1.)
                output[query][candidate["key"]] = row
        return output


def fake_scorer(top_k=2, fail=False):
    scorer = object.__new__(forward.ForwardScorer)
    scorer.assets = {}
    scorer.gate_sha256 = "a" * 64
    scorer.adapter_sha256 = "b" * 64
    scorer.device, scorer.top_k, scorer.batch_size = "cpu", top_k, 2
    scorer.wrapper = FakeWrapper(fail)
    scorer.simulators = {name: types.SimpleNamespace(provenance={"checkpoint": "test-only"})
                         for name in ("iceberg", "glacier")}
    return scorer


class PolicyTests(unittest.TestCase):
    def test_explicit_instrument_family_no_missing_default(self):
        self.assertEqual(forward.instrument_family("tims_TOF Pro2"), "QTOF")
        self.assertEqual(forward.instrument_family("Q-TOF"), "QTOF")
        self.assertEqual(forward.instrument_family("Orbitrap Exploris"), "Orbitrap")
        self.assertIsNone(forward.instrument_family(None))
        self.assertIsNone(forward.instrument_family("unknown"))
        self.assertIsNone(forward.instrument_family("TOF"))

    def test_energy_never_imputes_mean_or_nce(self):
        self.assertEqual(forward.scalar_observed_energy([10., 10.]), 10.)
        self.assertIsNone(forward.scalar_observed_energy([10., 30.]))
        self.assertIsNone(forward.scalar_observed_energy("20 NCE"))
        self.assertIsNone(forward.scalar_observed_energy([20., np.nan]))
        self.assertIsNone(forward.scalar_observed_energy(True))
        parsed, reason = forward.parse_observed_view(view(collision_energy_ev=None, collision_energy_orig=20.))
        self.assertIsNone(parsed)
        self.assertEqual(reason, "missing_or_non_scalar_observed_ev")

    def test_h1n1_blocks_na_negative_missing_metadata_before_backend(self):
        scorer = fake_scorer()
        cases = [view(adduct="[M+Na]+"), view(polarity="negative"),
                 view(instrument_type=None), view(collision_energy_ev=[10., 20.])]
        rows, report = scorer.score(cases, [{"key": "A", "smiles": "CCO"}])
        self.assertEqual(rows["A"]["forward_any_available"], 0.)
        self.assertFalse(scorer.wrapper.calls)
        self.assertEqual(report["queries"][0]["supported_view_count"], 0)
        self.assertEqual(sum(report["queries"][0]["skipped_view_reasons"].values()), 4)

    def test_one_view_ranked_budget_alignment_and_observed_hash(self):
        scorer = fake_scorer()
        candidates = [{"candidate_id": c, "smiles": "CCO"} for c in ("A", "B", "C")]
        rows, report = scorer.score([view(adduct="[M+Na]+"), view(), view(collision_energy_ev=40.)], candidates)
        self.assertEqual(list(rows), ["A", "B", "C"])
        self.assertEqual(rows["B"]["forward_any_available"], 1.)
        self.assertEqual(rows["C"]["forward_any_available"], 0.)
        self.assertEqual(report["queries"][0]["selected_view_index"], 1)
        self.assertEqual(len(report["queries"][0]["observed_sha256"]), 64)
        self.assertEqual(report["queries"][0]["skipped_view_reasons"]["additional_supported_view_budget"], 1)
        args = scorer.wrapper.calls[0]
        self.assertEqual(len(args[1]["query"]), 1)
        self.assertEqual(args[1]["query"][0].collision_energy_ev, 20.)
        self.assertEqual(args[1]["query"][0].instrument, "QTOF")
        self.assertFalse(report["policy"]["old_prediction_cache_opened"])

    def test_observed_hash_changes_when_measured_peaks_change(self):
        scorer = fake_scorer()
        _, a = scorer.score([view()], [{"key": "A", "smiles": "CCO"}])
        _, b = scorer.score([view(intensities=[.5, .5])], [{"key": "A", "smiles": "CCO"}])
        self.assertNotEqual(a["queries"][0]["observed_sha256"], b["queries"][0]["observed_sha256"])

    def test_supported_backend_failure_is_never_zero_fallback(self):
        scorer = fake_scorer(fail=True)
        with self.assertRaisesRegex(RuntimeError, "actual backend"):
            scorer.score([view()], [{"key": "A", "smiles": "CCO"}])

    def test_duplicate_query_and_candidate_identity_rejected(self):
        scorer = fake_scorer()
        with self.assertRaisesRegex(ValueError, "duplicate forward candidate"):
            scorer.score([view()], [{"key": "A", "smiles": "CCO"}, {"key": "A", "smiles": "CCC"}])
        with self.assertRaisesRegex(ValueError, "duplicate forward molecule"):
            scorer.score_groups([{"molecule_id": "A"}, {"molecule_id": "A"}])

    def test_gate_is_checked_before_model_or_source_imports(self):
        with mock.patch.object(forward, "checked_gate", side_effect=ValueError("NOT_GREEN")):
            with mock.patch.object(forward, "_source_module") as loader:
                with self.assertRaisesRegex(ValueError, "NOT_GREEN"):
                    forward.ForwardScorer("root", "own", "receipt", "a" * 64)
                loader.assert_not_called()
        with self.assertRaises(ValueError):
            forward.ForwardScorer("root", "own", "receipt", "a" * 64, top_k=41)


class ExactSimilarityTests(unittest.TestCase):
    def test_exact_pinned_body_subset_real_spectra(self):
        # This optional source fixture is already part of the read-only evidence
        # in this work session; generic CI can run the policy tests without it.
        source = Path("D:/gpt/work/evidence/forward_r8_spectral_library.py")
        if not source.is_file():
            self.skipTest("reviewed source text fixture is not present")
        self.assertEqual(gate.sha256(source), gate.SPECTRAL_SHA)
        prefix = "_clean_forward_test"
        forward._package(prefix, source.parent)
        try:
            module = forward._similarity_module(prefix + ".spectral", source)
            mz, p = [50., 80., 100.], [.2, .3, .5]
            self.assertAlmostEqual(module.entropy_similarity(mz, p, mz, p), 1., places=12)
            self.assertAlmostEqual(module.sqrt_cosine_similarity(mz, p, mz, p), 1., places=12)
            self.assertEqual(module.entropy_similarity([50.], [1.], [100.], [1.]), 0.)
            self.assertEqual(module.sqrt_cosine_similarity([50.], [1.], [100.], [1.]), 0.)
            self.assertAlmostEqual(module.sqrt_cosine_similarity([80., 50.], [.5, .5],
                                                                 [50., 80.], [.5, .5]), 1.)
        finally:
            for name in list(sys.modules):
                if name.startswith(prefix):
                    sys.modules.pop(name)


if __name__ == "__main__":
    unittest.main()
