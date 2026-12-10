import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
import run_kaggle_resilient_pipeline as runner


def observed(**overrides):
    return {**{"precursor_mz": 250., "adduct": "[M+H]+", "ionization_mode": "positive",
               "instrument_type": "timsTOF", "collision_energy_ev": 20.,
               "ms2_mzs": [23., 67.], "ms2_normalized_intensities": [1., .5]}, **overrides}


class ProductionInputTests(unittest.TestCase):
    def test_invalid_views_are_never_injected_into_the_scoring_channel(self):
        valid = observed()
        unknown = observed(adduct="[experimental]+")
        malformed = observed(ms2_mzs=[None], ms2_normalized_intensities=[1.])
        ready, mass_only, excluded = runner.classify_groups({"mixed": [valid, unknown],
                                                              "bad": [malformed]})
        self.assertEqual(ready, {"mixed": [valid]})
        self.assertIs(ready["mixed"][0], valid)
        self.assertEqual(mass_only["bad"][1], "observed_neutral_mass")
        self.assertEqual(sum(excluded.values()), 2)

    def test_placeholder_and_no_measurement_do_not_create_predictions(self):
        placeholder = {"ms2_mzs": [], "ms2_normalized_intensities": []}
        invalid = observed(precursor_mz=float("nan"), ms2_mzs=[float("nan")],
                           ms2_normalized_intensities=[1.])
        ready, mass_only, excluded = runner.classify_groups({"stub": [placeholder],
                                                             "never_measured": [invalid]})
        self.assertEqual(ready, {"stub": [placeholder]})
        self.assertEqual(mass_only, {})
        self.assertEqual(excluded["molecule_with_no_finite_mass_observation"], 1)

    def test_only_empty_production_pool_uses_verified_mass_fallback(self):
        table = pa.Table.from_pylist([
            {"candidate_id": "A", "smiles": "CCO", "exact_mass": 46.},
            {"candidate_id": "B", "smiles": "CCCO", "exact_mass": 60.},
        ])
        index = SimpleNamespace(bounds=[(46., 60.)],
                                file=SimpleNamespace(read_row_group=lambda _index, columns: table.select(columns)))
        def missing(*_args):
            raise ValueError(runner.EMPTY_POOL_ERROR)
        diagnostics = runner.Counter()
        pipeline = SimpleNamespace(predict=missing,stage5=None,candidates=SimpleNamespace(base=index))
        runner.install_production_guards(pipeline,diagnostics)
        rows = [runner.cp.standard_spectrum(observed(precursor_mz=100.))]
        result = pipeline.predict("x", rows)
        self.assertEqual([r["candidate_id"] for r in result["prediction"]], ["B", "A"])
        self.assertEqual(result["guard_reasons"], ["STRAT:empty_narrow_pool_mass_only"])
        self.assertEqual(diagnostics["empty_narrow_pool"], 1)
        with self.assertRaisesRegex(ValueError,"production query has no legal candidates"):
            pipeline.predict("x",rows,query_key="validation")
        def integrity_failure(*_args):
            raise ValueError("candidate asset SHA mismatch")
        other = SimpleNamespace(predict=integrity_failure,stage5=None,candidates=SimpleNamespace(base=index))
        runner.install_production_guards(other,runner.Counter())
        with self.assertRaisesRegex(ValueError,"asset SHA mismatch"):
            other.predict("x",rows)

    def test_stage5_renormalizes_only_observed_metadata_views(self):
        calls = []
        def native(query, spectra, candidates, weights, query_key):
            calls.append((query,spectra,weights.copy(),query_key))
            return {"report": {}, "available": np.ones(len(candidates), dtype=bool)}
        stage5 = SimpleNamespace(score=native,selected=("cosine",))
        pipeline = SimpleNamespace(predict=lambda *_args:None,stage5=stage5)
        diagnostics = runner.Counter()
        runner.install_production_guards(pipeline,diagnostics)
        first, missing, third = observed(),observed(collision_energy_ev=None),observed()
        with_support = stage5.score("a",[first,missing,third],[{}],np.array([.2,.3,.5]))
        self.assertEqual(calls[0][1],[first,third])
        np.testing.assert_allclose(calls[0][2],[2/7,5/7])
        self.assertEqual(with_support["report"]["metadata_excluded_views"],1)
        unsupported = stage5.score("b",[missing],[{}],np.array([1.]))
        self.assertFalse(unsupported["available"].any())
        self.assertEqual(len(calls),1)
        self.assertEqual(diagnostics["stage5_views_missing_metadata"],2)
