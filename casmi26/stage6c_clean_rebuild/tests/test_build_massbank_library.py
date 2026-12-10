"""Raw-record licensing, chemistry, safe archive and combined-search tests."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import build_massbank_library as mb
import library_core as core


def raw_record(accession="MSBNK-SMB_Measured-T0001", **changes):
    fields = {
        "ACCESSION": accession, "RECORD_TITLE": "synthetic test record; LC-ESI-QTOF; MS2",
        "DATE": "2026.11.01", "AUTHORS": "Test Author; Independent Laboratory",
        "LICENSE": "CC BY 4.0", "CH$SMILES": "CCO",
        "AC$INSTRUMENT": "test QTOF", "AC$INSTRUMENT_TYPE": "LC-ESI-QTOF",
        "AC$MASS_SPECTROMETRY: MS_TYPE": "MS2",
        "AC$MASS_SPECTROMETRY: ION_MODE": "POSITIVE",
        "AC$MASS_SPECTROMETRY: IONIZATION": "ESI",
        "AC$MASS_SPECTROMETRY: COLLISION_ENERGY": "20 eV",
        "MS$FOCUSED_ION: PRECURSOR_M/Z": "47.0491412786",
        "MS$FOCUSED_ION: PRECURSOR_TYPE": "[M+H]+",
        "PK$NUM_PEAK": "2",
    }
    fields.update(changes)
    lines = []
    for key, value in fields.items():
        if value is None:
            continue
        # Compound keys already contain a colon before the subfield.
        if ": " in key:
            tag, subtag = key.split(": ", 1)
            lines.append(tag + ": " + subtag + " " + value)
        else:
            lines.append(key + ": " + value)
    return ("\n".join(lines) + "\nPK$PEAK: m/z int. rel.int.\n"
            "  20.0000 30 300\n  30.0000 100 999\n//\n").encode()


def parsed(data=None):
    fields, peaks, sha = next(mb.parse_records(data or raw_record()))
    return "archive-root/SMB_Measured/T0001.txt", fields, peaks, sha


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonicalizer = core.Canonicalizer()

    def prepare(self, data=None):
        return mb.prepare_record(*parsed(data), self.canonicalizer, 64)

    def test_valid_ccby4_record_recomputes_real_chemistry_and_same_cleaning(self):
        row = self.prepare()
        self.assertEqual(row["structure"].candidate_id, self.canonicalizer("OCC").candidate_id)
        self.assertEqual(row["attribution"]["license_id"], "CC-BY-4.0")
        self.assertIn(mb.SOURCE_REF, row["attribution"]["source_url"])
        mz, weight = core.clean_peaks([20., 30.], [30., 100.], 64)
        np.testing.assert_array_equal(row["mz"], mz)
        np.testing.assert_array_equal(row["weights"], weight)
        self.assertAlmostEqual(row["mass"], core.neutral_mass(47.0491412786, "[M+H]+", 1))
        self.assertEqual(row["energy"]["scalar_ev"], 20.)
        self.assertEqual(row["attribution"]["accession"], "MSBNK-SMB_Measured-T0001")

    def test_record_licence_is_not_inferred_from_archive_or_bare_ccby(self):
        for value in ("CC BY", "CC BY 3.0", "CC BY-SA 4.0", "CC BY-NC", "MIT", None):
            with self.subTest(value=value), self.assertRaises(mb.RecordRejected):
                self.prepare(raw_record(LICENSE=value))
        self.assertEqual(self.prepare(raw_record(LICENSE="CC0"))["attribution"]["license_id"], "CC0-1.0")
        member, fields, peaks, sha = parsed()
        fields["LICENSE"].append("CC0")
        with self.assertRaises(mb.RecordRejected):
            mb.prepare_record(member, fields, peaks, sha, self.canonicalizer, 64)

    def test_licence_gate_runs_before_numeric_peak_parsing(self):
        member, fields, peaks, sha = parsed(raw_record(LICENSE="CC BY-NC"))
        peaks[0] = "this is not a numerical spectrum"
        with self.assertRaisesRegex(mb.RecordRejected, "license"):
            mb.prepare_record(member, fields, peaks, sha, self.canonicalizer, 64)

    def test_restricted_nonexperimental_and_non_lc_sources_are_rejected(self):
        cases = [
            {"COMMENT": "Imported from NIST20"}, {"COMMENT": "METLIN reference"},
            {"COMMENT": "simulated spectrum"}, {"AC$INSTRUMENT_TYPE": "GC-EI-QTOF"},
            {"AC$MASS_SPECTROMETRY: MS_TYPE": "MS3"},
            {"AC$MASS_SPECTROMETRY: IONIZATION": "APCI"}, {"AUTHORS": None},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(mb.RecordRejected):
                self.prepare(raw_record(**changes))

    def test_unknown_adduct_polarity_mismatch_and_peak_count_are_rejected(self):
        for changes in [
            {"MS$FOCUSED_ION: PRECURSOR_TYPE": "[M+unknown]+"},
            {"AC$MASS_SPECTROMETRY: ION_MODE": "NEGATIVE"},
            {"PK$NUM_PEAK": "3"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepare(raw_record(**changes))

    def test_energy_units_are_preserved_without_mean_or_voltage_conversion(self):
        self.assertEqual(mb.parse_energy("Ramp 10-50 eV")["values"], [10., 50.])
        self.assertIsNone(mb.parse_energy("Ramp 10-50 eV")["scalar_ev"])
        for value in ("35% (nominal)", "20 V", "15 NCE", "0.5 kV"):
            self.assertIsNone(mb.parse_energy(value)["scalar_ev"])
        for value in (None, "unknown", "20", "20 eV estimated"):
            with self.subTest(value=value), self.assertRaises(mb.RecordRejected):
                mb.parse_energy(value)

    def test_duplicate_subfield_and_truncated_record_fail_closed(self):
        member, fields, peaks, sha = parsed()
        fields["AC$MASS_SPECTROMETRY"].append("MS_TYPE MS2")
        with self.assertRaises(mb.RecordRejected):
            mb.prepare_record(member, fields, peaks, sha, self.canonicalizer, 64)
        with self.assertRaisesRegex(mb.RecordRejected, "truncated"):
            list(mb.parse_records(raw_record().replace(b"//\n", b"")))


def make_archive(path, members):
    with tarfile.open(path, "w:gz") as output:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            output.addfile(info, io.BytesIO(data))


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = self.root / "raw.tar.gz"
        self.output = self.root / "library"
        self.receipt = self.root / "receipt.json"

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self):
        make_archive(self.archive, [
            ("archive-root/Test/one.txt", raw_record()),
            ("archive-root/Test/two.txt", raw_record("MSBNK-Test-T0002", LICENSE="CC0")),
            ("archive-root/Test/restricted.txt", raw_record("MSBNK-Test-T0003", LICENSE="CC BY-NC")),
        ])
        sha = core.sha256_file(self.archive)
        self.receipt.write_text(json.dumps({"status": "DOWNLOADED_INTEGRITY_VERIFIED",
                                           "sha256": sha, "source_url": mb.SOURCE_URL,
                                           "bytes": self.archive.stat().st_size}))
        return sha

    def build_fixture(self):
        sha = self.fixture()
        patcher = mock.patch.object(mb, "ARCHIVE_SHA256", sha)
        patcher.start()
        self.addCleanup(patcher.stop)
        config = core.BuildConfig(workers=1, min_free_bytes=0, max_artifact_bytes=32 * 1024**2)
        manifest = mb.build_massbank_library(self.archive, self.receipt, self.output,
                                             verify_sha256=sha, config=config)
        return manifest

    def test_real_build_readonly_load_attribution_and_global_exclusion(self):
        manifest = self.build_fixture()
        self.assertEqual(manifest["valid_rows"], 2)
        self.assertEqual(manifest["license_counts"], {"CC-BY-4.0": 1, "CC0-1.0": 1})
        library = mb.MassBankSpectralLibrary(self.output, require_exclusions=True)
        key = core.Canonicalizer()("CCO").candidate_id
        hits = library.search([20., 30.], [30., 100.], 47.0491412786, "[M+H]+", 1, exclude_keys=set())
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["key"], key)
        self.assertAlmostEqual(hits[0]["library_max"], 1., places=6)
        self.assertEqual(len(hits[0]["reference_ids"]), 2)
        self.assertEqual(hits[0]["source_library"], "massbank")
        with self.assertRaises(ValueError):
            library.search([20.], [1.], 47.0491412786, "[M+H]+", 1)
        with mock.patch.object(core, "peak_cosine", side_effect=AssertionError("payload should stay excluded")):
            self.assertEqual(library.search([20.], [1.], 47.0491412786, "[M+H]+", 1,
                                             exclude_keys={key}), [])
        self.assertFalse(library.arrays["mzs"].flags.writeable)
        credits = [json.loads(line) for line in (self.output / "attribution.jsonl").read_text().splitlines()]
        self.assertEqual([r["reference_id"] for r in credits], [0, 1])
        self.assertTrue(all(r["authors"] and r["source_url"] and r["record_sha256"] for r in credits))

    def test_current_original_archive_receipt_tamper_rejected_before_build(self):
        sha = self.fixture()
        with mock.patch.object(mb, "ARCHIVE_SHA256", sha):
            with self.assertRaises(ValueError):
                mb.verify_receipt(self.archive, self.receipt, "0" * 64)
            self.archive.write_bytes(self.archive.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                mb.verify_receipt(self.archive, self.receipt, sha)
        self.assertFalse(self.output.exists())

    def test_artifact_tamper_and_generating_code_binding_fail(self):
        self.build_fixture()
        with (self.output / "mzs.npy").open("ab") as output:
            output.write(b"changed")
        with self.assertRaisesRegex(ValueError, "size"):
            mb.MassBankSpectralLibrary(self.output)

    def test_generating_code_receipt_cannot_be_relabelled_green(self):
        self.build_fixture()
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["source_code_sha256"]["library_core.py"] = "0" * 64
        manifest["manifest_payload_sha256"] = core._manifest_digest(manifest)
        core._json_write(path, manifest)
        with self.assertRaisesRegex(ValueError, "source changed"):
            mb.MassBankSpectralLibrary(self.output)

    def test_enveda_correction_is_never_applied_to_external_records(self):
        sha = self.fixture()
        with mock.patch.object(mb, "ARCHIVE_SHA256", sha):
            with self.assertRaisesRegex(ValueError, "Enveda-only"):
                mb.build_massbank_library(self.archive, self.receipt, self.output,
                    verify_sha256=sha,
                    config=core.BuildConfig(workers=1, min_free_bytes=0,
                                            correct_enveda_positive_ms2=True))
        self.assertFalse(self.output.exists())

    def test_archive_traversal_is_never_extracted(self):
        make_archive(self.archive, [("../escaped.txt", raw_record())])
        with self.assertRaisesRegex(ValueError, "unsafe"):
            list(mb.iter_archive(self.archive, {}))
        self.assertFalse((self.root.parent / "escaped.txt").exists())


class StubLibrary:
    def __init__(self, rows, require_exclusions=True):
        self.rows, self.require_exclusions, self.calls = rows, require_exclusions, []

    def search(self, *args, exclude_keys=None, limit=50):
        self.calls.append(exclude_keys)
        return [row for row in self.rows if row["key"] not in exclude_keys][:limit]


def hit(key, score, ref=0):
    return {"key": key, "candidate_id": key, "smiles": "CCO", "library_max": score,
            "reference_ids": [ref], "best_reference_id": ref, "best_source": "test",
            "neutral_mass_error_ppm": 0.}


class CombinedTests(unittest.TestCase):
    def test_max_same_identity_scoped_references_and_global_generator_exclusion(self):
        official = StubLibrary([hit("A", .5), hit("B", .9)])
        external = StubLibrary([hit("A", .8), hit("C", .4)])
        combined = mb.CombinedSpectralLibraries(official, external)
        rows = combined.search([20.], [1.], 47., "[M+H]+", 1,
                               exclude_keys=(x for x in ["B"]), limit=5)
        self.assertEqual([r["key"] for r in rows], ["A", "C"])
        self.assertEqual(rows[0]["library_max"], .8)
        self.assertEqual(rows[0]["best_reference_id"], "massbank:0")
        self.assertEqual(set(rows[0]["reference_ids"]), {"official:0", "massbank:0"})
        self.assertEqual(official.calls, [{"B"}])
        self.assertEqual(external.calls, [{"B"}])
        with self.assertRaises(ValueError):
            combined.search([20.], [1.], 47., "[M+H]+", 1)
        self.assertEqual(len(official.calls), 1)

    def test_ties_are_deterministic_and_reference_count_bounded(self):
        a = hit("A", .8); a["reference_ids"] = [0, 1, 2]
        b = hit("A", .8); b["reference_ids"] = [0, 1, 2]
        combined = mb.CombinedSpectralLibraries(StubLibrary([a]), StubLibrary([b]))
        row = combined.search([20.], [1.], 47., "[M+H]+", 1, exclude_keys=set())[0]
        self.assertEqual(len(row["reference_ids"]), 3)
        self.assertEqual(row["source_library"], "massbank")  # lexical stable tie
        self.assertTrue(all(r.startswith("massbank:") for r in row["reference_ids"]))


if __name__ == "__main__":
    unittest.main()
