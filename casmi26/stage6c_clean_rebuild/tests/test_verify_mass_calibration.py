"""Synthetic official-format calibration audit plus real chemistry references."""
from __future__ import annotations
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import library_core as core
spec = importlib.util.spec_from_file_location("verify_mass_calibration",
                                             BASE / "scripts/verify_mass_calibration.py")
cal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cal
spec.loader.exec_module(cal)


class DiagnosticTests(unittest.TestCase):
    def test_fixed_minus_1p5ppm_has_explicit_sign_and_no_fitting(self):
        row = {"precursor_mz": 100., "precursor_error_ppm": 1.5}
        reference = cal.reported_reference(row)
        before = cal.ppm_residual(100., reference)
        after = cal.ppm_residual(100. * (1-1.5e-6), reference)
        self.assertAlmostEqual(before, 1.5, places=8)
        self.assertAlmostEqual(after, -2.25e-6, places=8)

    def test_peak_identity_survives_uniform_Da_shift_and_ties(self):
        old = cal.select_peak_ids([2., 1., 3.], [1., 1., 2.], 2)
        new = cal.select_peak_ids([2., 1., 3.], [1., 1., 2.], 2, .000548)
        self.assertEqual(old.tolist(), [1, 2])
        np.testing.assert_array_equal(old, new)

    def test_bit_identity_includes_signed_zero(self):
        positive, negative = np.array([0.], "<f4"), np.array([-0.], "<f4")
        self.assertTrue(np.array_equal(positive, negative))
        self.assertFalse(cal.bitwise_equal(positive, negative))
        self.assertGreater(cal.changed_bytes(positive, negative), 0)

    def test_scope_is_exact_source_positive_and_tims_not_generic_tof(self):
        self.assertTrue(cal.is_target({"ingest_lib": "enveda-180", "ionization_mode": "positive"}))
        self.assertFalse(cal.is_target({"ingest_lib": "enveda-np-examples", "ionization_mode": "positive"}))
        self.assertFalse(cal.is_target({"ingest_lib": "enveda-180", "ionization_mode": "negative"}))
        self.assertTrue(cal.is_tims({"instrument_type": "tims_TOF Pro"}))
        self.assertFalse(cal.is_tims({"instrument_type": "QTOF"}))

    def test_Hplus_Hminus_pairing_does_not_cross_sources_or_instruments(self):
        d = cal.Diagnostics()
        for source, mode, mass, instrument in [
            ("A", 1, 101.007276466621, "timsTOF Pro"),
            ("B", -1, 98.992723533379, "timsTOF Pro"),
        ]:
            d.add({"ingest_lib": source, "ionization_mode": mode, "precursor_mz": mass,
                   "precursor_error_ppm": 0., "instrument_type": instrument,
                   "adduct": "[M+H]+" if mode == 1 else "[M-H]-", "inchikey14": "AAAAAAAAAAAAAA"})
        self.assertEqual(d.result()["tims_Hplus_Hminus_concordance"]["paired_identities"], 0)
        d.add({"ingest_lib": "A", "ionization_mode": -1, "precursor_mz": 98.992723533379,
               "precursor_error_ppm": 0., "instrument_type": "timsTOF Pro",
               "adduct": "[M-H]-", "inchikey14": "AAAAAAAAAAAAAA"})
        result = d.result()
        self.assertEqual(result["tims_Hplus_Hminus_concordance"]["paired_identities"], 1)
        text = json.dumps(result)
        self.assertNotIn("AAAAAAAAAAAAAA", text)
        stats = result["tims_Hplus_Hminus_concordance"]["by_source"][0]["statistics"]
        self.assertAlmostEqual(stats["original_Hplus_minus_Hminus_ppm"]["median"], 0., places=8)
        self.assertIn("not identifiable", result["tims_Hplus_Hminus_concordance"]["limitation"])

    def test_chemistry_reference_refuses_charge_isotopes_and_mixtures(self):
        self.assertGreater(cal.neutral_exact_mass("CCO"), 46.)
        self.assertIsNone(cal.neutral_exact_mass("[NH4+]"))
        self.assertIsNone(cal.neutral_exact_mass("[13CH4]"))
        self.assertIsNone(cal.neutral_exact_mass("CCO.O"))

    def test_real_pinned_organizer_scope_snapshot(self):
        path = Path("D:/gpt/work/evidence/live_topic_748882.json")
        if not path.is_file():
            self.skipTest("public organizer snapshot fixture unavailable")
        result = cal.verify_organizer(path)
        self.assertEqual(result["comment_id"], 3538202)
        self.assertIn("without separately resolving", result["field_scope_limit"])


class FullAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw = self.root / "train.parquet"
        self.base = self.root / "baseline"
        self.corrected = self.root / "corrected"
        self.organizer = self.root / "organizer.json"
        structure = core.Canonicalizer()("CCO")
        self.identity = structure.candidate_id
        rows = []
        for source, mode, ppm, instrument in [
            ("enveda-180", "positive", 1.5, "timsTOF Pro"),
            ("enveda-180", "negative", -1., "timsTOF Pro"),
            ("gnps", "positive", 3., "timsTOF Pro"),
            ("enveda-np-examples", "positive", 2., "QTOF"),
        ]:
            adduct = "[M+H]+" if mode == "positive" else "[M-H]-"
            precursor = structure.exact_mass + (core.PROTON if mode == "positive" else -core.PROTON)
            rows.append({"ingest_lib": source, "normalized_smiles": "CCO",
                         "inchikey14": self.identity, "instrument_type": instrument,
                         "adduct": adduct, "ionization_mode": mode,
                         "precursor_mz": precursor, "precursor_error_ppm": ppm,
                         "ms2_mzs": [10., 20., 30., 40.],
                         "ms2_normalized_intensities": [100., 50., 0., 25.]})
        schema = pa.schema([
            ("ingest_lib", pa.string()), ("normalized_smiles", pa.string()),
            ("inchikey14", pa.string()), ("instrument_type", pa.string()),
            ("adduct", pa.string()), ("ionization_mode", pa.string()),
            ("precursor_mz", pa.float64()), ("precursor_error_ppm", pa.float64()),
            ("ms2_mzs", pa.list_(pa.float64())),
            ("ms2_normalized_intensities", pa.list_(pa.float64()))])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), self.raw)
        sha = core.sha256_file(self.raw)
        for obj, key, value in [(cal, "RAW_SHA", sha), (core, "OFFICIAL_TRAIN_SHA256", sha)]:
            patcher = mock.patch.object(obj, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        document = {"topic": {"id": 748882}, "comments": [
            {"id": 3538202, "authorName": "Marie Killian",
             "content": "Correction applied only to the hidden test set, not the Enveda-180 data. Subtract 0.000548 Da."}]}
        self.organizer.write_text(json.dumps(document))
        patcher = mock.patch.object(cal, "ORGANIZER_SNAPSHOT_SHA", core.sha256_file(self.organizer))
        patcher.start()
        self.addCleanup(patcher.stop)
        cfg = core.BuildConfig(workers=1, min_free_bytes=0, max_artifact_bytes=300 * 1024**2)
        core.build_library(self.raw, self.base, verify_sha256=sha, config=cfg)
        corrected = replace(cfg, correct_enveda_positive_ms2=True,
                            correct_enveda_positive_precursor=True,
                            correction_sources=("enveda-180",))
        core.build_library(self.raw, self.corrected, verify_sha256=sha, config=corrected)

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_same_row_and_peak_audit_with_no_private_values_in_report(self):
        report = cal.audit(self.raw, self.base, self.corrected, self.organizer, with_chemistry=True)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["counts"]["raw_rows_checked"], 4)
        self.assertEqual(report["counts"]["target_valid_in_both"], 1)
        self.assertEqual(report["counts"]["target_same_observed_peak_ids"], 1)
        self.assertEqual(report["counts"]["target_peaks_checked"], 3)
        self.assertFalse(report["violations"])
        self.assertEqual(report["target_delta_summaries"]["stored_MS2_delta_Da"]["count"], 3)
        self.assertAlmostEqual(report["target_delta_summaries"]["reconstructed_precursor_delta_Da"]["median"],
                               -.000548, places=12)
        text = json.dumps(report)
        self.assertNotIn(self.identity, text)
        self.assertNotIn('"ms2_mzs"', text)
        self.assertFalse(report["scope"]["retrieval_gain_or_calibration_optimality_claimed"])

    def _rebind_manifest(self, name):
        path = self.corrected / "manifest.json"
        manifest = json.loads(path.read_text())
        artifact = self.corrected / name
        manifest["files"][name] = {"bytes": artifact.stat().st_size, "sha256": core.sha256_file(artifact)}
        manifest["manifest_payload_sha256"] = core._manifest_digest(manifest)
        core._json_write(path, manifest)

    def test_non_target_alteration_is_detected_even_with_new_file_hash(self):
        array = np.load(self.corrected / "mzs.npy", mmap_mode="r+", allow_pickle=False)
        array[2, 0] += .01  # GNPS, explicitly outside Enveda-180 scope.
        array.flush()
        del array
        self._rebind_manifest("mzs.npy")
        report = cal.audit(self.raw, self.base, self.corrected, self.organizer)
        self.assertEqual(report["status"], "FAIL")
        self.assertGreater(report["violations"]["non_target_changed:mzs"], 0)

    def test_wrong_target_sign_is_detected_against_same_raw_peak_ids(self):
        array = np.load(self.corrected / "mzs.npy", mmap_mode="r+", allow_pickle=False)
        base = np.load(self.base / "mzs.npy", allow_pickle=False)
        array[0, :3] = base[0, :3] + .000548
        array.flush()
        del array
        self._rebind_manifest("mzs.npy")
        report = cal.audit(self.raw, self.base, self.corrected, self.organizer)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["violations"]["corrected_peaks_differ_from_same_raw_ids_recipe"], 1)
        self.assertGreater(report["target_delta_summaries"]["stored_MS2_delta_Da"]["median"], 0.)

    def test_broad_enveda_scope_is_rejected_before_array_comparison(self):
        baseline = core.SpectralLibrary(self.base)
        corrected = core.SpectralLibrary(self.corrected)
        corrected.config = replace(corrected.config, correction_sources=core.ENVEDA_SOURCES)
        with self.assertRaisesRegex(ValueError, "ONLY positive enveda-180"):
            cal.validate_pair(baseline, corrected)

    def test_raw_or_organizer_change_fails_integrity(self):
        with mock.patch.object(cal, "RAW_SHA", "0" * 64):
            with self.assertRaisesRegex(ValueError, "raw train"):
                cal.audit(self.raw, self.base, self.corrected, self.organizer)
        self.organizer.write_text("{}")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            cal.audit(self.raw, self.base, self.corrected, self.organizer)


if __name__ == "__main__":
    unittest.main()
