"""Meaningful split/chemistry tests; generated examples are synthetic, never competition rows."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "prepare_isomers.py"
specification = importlib.util.spec_from_file_location("prepare_isomers", MODULE_PATH)
prep = importlib.util.module_from_spec(specification)
sys.modules[specification.name] = prep
specification.loader.exec_module(prep)


def fake_structure(key, formula):
    return prep.Structure(key, "C", formula, 12.0, 1, 1)


class SplitTests(unittest.TestCase):
    def test_disjoint_and_stable_holdout_without_formula_selection_bias(self):
        catalogue = {chr(65 + index) * 14: fake_structure(chr(65 + index) * 14, f"C{index + 1}")
                     for index in range(8)}
        forward = prep.select_holdout(catalogue, catalogue, seed=73, target=6)
        reverse = prep.select_holdout(catalogue, reversed(list(catalogue)), seed=73, target=6)
        self.assertEqual(forward, reverse)
        self.assertEqual(len(forward["tuning"]), 3)
        self.assertEqual(len(forward["assessment"]), 3)
        self.assertFalse(set(forward["tuning"]) & set(forward["assessment"]))

    def test_smaller_np_holdout_requires_explicit_flag(self):
        catalogue = {value * 14: fake_structure(value * 14, "CH4") for value in "ABC"}
        with self.assertRaisesRegex(ValueError, "only 3"):
            prep.select_holdout(catalogue, catalogue, seed=1)
        result = prep.select_holdout(catalogue, catalogue, seed=1, allow_smaller=True)
        self.assertEqual(result["selected"], 3)
        self.assertEqual(result["target"], 250)

    def test_explicit_keys_never_silently_truncated(self):
        catalogue = {value * 14: fake_structure(value * 14, "CH4") for value in "ABCD"}
        result = prep.select_holdout(catalogue, [], seed=1, target=2, supplied_keys=catalogue)
        self.assertEqual(result["selected"], 4)

    def test_different_formula_and_cross_partition_negatives_forbidden(self):
        catalogue = {"A" * 14: fake_structure("A" * 14, "CH4"),
                     "B" * 14: fake_structure("B" * 14, "C2H6"),
                     "C" * 14: fake_structure("C" * 14, "CH4")}
        groups = prep.build_isomer_groups(catalogue, catalogue)
        self.assertEqual(groups, {"CH4": ["A" * 14, "C" * 14]})
        prep.assert_isomer_groups(groups, catalogue, set(catalogue))
        with self.assertRaisesRegex(ValueError, "different-formula"):
            prep.assert_isomer_groups({"CH4": ["A" * 14, "B" * 14]}, catalogue, set(catalogue))
        with self.assertRaisesRegex(ValueError, "crosses training"):
            prep.assert_isomer_groups(groups, catalogue, {"A" * 14})

    def test_bounded_order_independent_spectrum_selection_and_duplicate_provenance(self):
        rows = [{"record_id": str(index), "molecule_id": "A" * 14, "ingest_lib": "z"}
                for index in range(20)]
        first, second = prep.SpectrumReservoir(3, 71), prep.SpectrumReservoir(3, 71)
        for row in rows:
            first.add(row)
        for row in reversed(rows):
            second.add(row)
        self.assertEqual(first.records("A" * 14), second.records("A" * 14))
        self.assertEqual(len(first.records("A" * 14)), 3)
        retained = first.records("A" * 14)[0]
        first.add({**retained, "ingest_lib": "a"})
        self.assertEqual(first.records("A" * 14)[0]["ingest_lib"], "a")
        with self.assertRaises(ValueError):
            prep.SpectrumReservoir(4)


class ChemistryAndParquetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rdkit
            import pyarrow
            import numpy
        except ImportError as error:
            raise unittest.SkipTest(f"chemistry/parquet dependency unavailable: {error}")
        cls.canonicalize = prep.Canonicalizer()  # Incorrect installed RDKit version is a failure.

    def test_tautomer_and_stereoisomer_identity_dedup(self):
        acetone = self.canonicalize("CC(=O)C")
        enol = self.canonicalize("C=C(O)C")
        self.assertEqual(acetone.candidate_id, enol.candidate_id)
        left = self.canonicalize("C[C@H](O)C(=O)O")
        right = self.canonicalize("C[C@@H](O)C(=O)O")
        self.assertEqual(left.candidate_id, right.candidate_id)
        self.assertEqual(left.smiles, right.smiles)
        self.assertEqual(left.formula, "C3H6O3")

    def test_protonation_and_isotope_aliases_preserve_exact_metric_identity(self):
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        fresh = prep.Canonicalizer()
        cases = [("CC(=O)O", "CC(=O)[O-]", "C2H4O2"),
                 ("CCN", "CC[NH3+]", "C2H7N"),
                 ("CCO", "[13CH3]CO", "C2H6O"),
                 ("CCO", "[2H]OCC", "C2H6O")]
        for neutral, alias, expected_formula in cases:
            raw = Chem.MolFromSmiles(alias)
            Chem.RemoveStereochemistry(raw)
            raw = rdMolStandardize.TautomerEnumerator().Canonicalize(raw)
            exact_metric_identity = Chem.MolToInchiKey(raw)[:14]
            normal = fresh(neutral)
            result = fresh(alias)
            self.assertEqual(result.candidate_id, exact_metric_identity)
            self.assertEqual(result, normal)
            self.assertEqual(result.formula, expected_formula)
            self.assertEqual(prep.representative_rank(result)[:2], (0, 0))
        self.assertGreaterEqual(fresh.normalization_counts["charged_unique_input_labels_normalized"], 2)
        self.assertGreaterEqual(fresh.normalization_counts["isotopic_unique_input_labels_normalized"], 2)
        self.assertTrue(all(row["identity_preserved"] for row in fresh.normalization_examples))

    def test_representative_merge_is_order_independent_and_keeps_formulas_separate(self):
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        def raw_structure(text):
            molecule = Chem.MolFromSmiles(text)
            Chem.RemoveStereochemistry(molecule)
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
            return prep.Structure(Chem.MolToInchiKey(molecule)[:14],
                                  Chem.MolToSmiles(molecule, isomericSmiles=True),
                                  rdMolDescriptors.CalcMolFormula(molecule),
                                  rdMolDescriptors.CalcExactMolWt(molecule),
                                  molecule.GetNumAtoms(), len(Chem.GetMolFrags(molecule)))
        variants = [raw_structure(text) for text in ("CC(=O)[O-]", "CC(=O)O", "[13CH3]C(=O)O")]
        import itertools
        selected = []
        for ordering in itertools.permutations(variants):
            current = ordering[0]
            for incoming in ordering[1:]:
                current = prep.choose_representative(current, incoming)
            selected.append(current)
        self.assertTrue(all(value == selected[0] for value in selected))
        self.assertEqual(selected[0].formula, "C2H4O2")
        self.assertEqual(selected[0].smiles, "CC(=O)O")
        different = self.canonicalize("COC=O")
        catalogue = {selected[0].candidate_id: selected[0], different.candidate_id: different}
        groups = prep.build_isomer_groups(catalogue, catalogue)
        self.assertEqual(list(groups), ["C2H4O2"])
        prep.assert_isomer_groups(groups, catalogue, set(catalogue))
        with self.assertRaisesRegex(ValueError, "different metric identities"):
            prep.choose_representative(selected[0], different)

    def test_clean_spectrum_bounded_finite_and_no_zero_peak_views(self):
        import numpy as np
        row = {"ms2_mzs": list(range(1, 301)), "ms2_normalized_intensities": list(range(1, 301)),
               "precursor_mz": 400.0, "ionization_mode": "negative", "adduct": "[M-H]-",
               "collision_energy_ev": [20, 40], "ingest_lib": "synthetic"}
        cleaned = prep.clean_spectrum(row, "A" * 14)
        self.assertEqual(len(cleaned["mzs"]), 256)
        self.assertEqual(cleaned["polarity"], -1)
        self.assertAlmostEqual(max(cleaned["intensities"]), 1.0)
        self.assertTrue(np.isfinite(cleaned["mzs"]).all())
        with self.assertRaisesRegex(ValueError, "invalid_peak_arrays"):
            prep.clean_spectrum({**row, "ms2_normalized_intensities": [0] * 300}, "A" * 14)

    def test_streamed_parquet_cross_source_exclusion_and_fixed_catalogue(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        work = Path(__file__).resolve().parents[1] / "work" / "synthetic_prep_tests"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            directory = Path(temporary)
            rows = []
            def add(smiles, library, ordinal):
                rows.append({"normalized_smiles": smiles, "ingest_lib": library,
                             "molecular_formula": "INTENTIONALLY_WRONG_RAW_LABEL",
                             "ms2_mzs": [20.0, 35.0, 42.0],
                             "ms2_normalized_intensities": [0.3, 1.0, 0.7],
                             "precursor_mz": 100.0 + ordinal,
                             "adduct": "[M+H]+", "ionization_mode": "positive",
                             "collision_energy_ev": [20.0]})
            add("CCO", "official-other", 1)
            add("COC", "official-other", 2)
            for index, smiles in enumerate(("CCC", "CC=O", "CC(=O)O", "CC#N"), 10):
                add(smiles, prep.NP_LIBRARY, index)
            add("CCC", "another-source", 25)
            add("CC(=O)[O-]", "charged-alias-another-source", 26)
            source = directory / "synthetic.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source, row_group_size=2)
            arguments = argparse.Namespace(train_parquet=source, output_dir=directory / "derived",
                                           holdout_key_file=None, max_spectra_per_molecule=3,
                                           max_peaks=256, seed=20261210,
                                           allow_smaller_holdout=True,
                                           verify_sha256=prep.sha256_file(source))
            with redirect_stdout(io.StringIO()):
                report = prep.prepare(arguments)
            generated = arguments.output_dir
            split = json.loads((generated / "holdout_manifest.json").read_text())
            heldout = set(split["tuning"]) | set(split["assessment"])
            train = pq.read_table(generated / "train_records.parquet").to_pylist()
            catalogue = pq.read_table(generated / "candidate_catalogue.parquet").to_pylist()
            self.assertEqual(len(heldout), 4)
            self.assertEqual(len(split["tuning"]), 2)
            self.assertEqual(len(split["assessment"]), 2)
            self.assertNotIn(self.canonicalize("CCC").candidate_id,
                             {record["molecule_id"] for record in train})
            self.assertFalse(heldout & {record["molecule_id"] for record in train})
            self.assertEqual(len(catalogue), 6)  # Fixed universe, no per-query truth insertion.
            self.assertEqual({record["formula"] for record in train}, {"C2H6O"})
            self.assertEqual(len(train), 2)
            self.assertEqual(report["records_written"]["assessment_records.parquet"],
                             sum(len(pq.read_table(generated / "assessment_records.parquet")["molecule_id"].to_pylist())
                                 for _ in [0]))
            self.assertEqual(sum(split["singleton_formula_holdout"].values()), 4)
            self.assertTrue(report["source"]["sha256_verified"])
            self.assertTrue(report["competition_data_do_not_commit"])
            self.assertTrue(report["representative_alias_audit"]["metric_identity_is_unchanged"])
            self.assertGreaterEqual(report["representative_alias_audit"]["normalization_unique_label_counts"].get(
                "charged_unique_input_labels_normalized", 0), 1)
            self.assertFalse(any("source_count" in key or "is_pool" in key for key in train[0]))
            with self.assertRaises(FileExistsError):
                prep.prepare(arguments)


if __name__ == "__main__":
    unittest.main()
