"""Pure local fixtures; no CV, model training, API or remote operations."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
spec = importlib.util.spec_from_file_location("return_metrics_private", PROJECT / "scripts/stage5_return_metrics.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def ik(index):
    letters = []
    for _ in range(14):
        letters.append(chr(65 + index % 26)); index //= 26
    return "".join(letters)


def rows_fixture():
    rows = []
    for i in range(1250):
        fold, within = divmod(i, 250)
        eligible = within < 50
        for view in (M.ALL_VIEWS if eligible else ("EXPANDED",)):
            # Missing truth and empty pools are intentionally present.
            count = 0 if within % 13 == 0 else 25
            truth = count > 0 and within % 7 != 0
            forward = 0 if within % 5 == 0 else min(10, count)
            pmid = 0 if within % 3 == 0 else min(3, count)
            for m, method in enumerate(M.METHODS):
                rank = 1 + (i + m) % 25 if truth else None
                if method == "forward_only" and forward == 0 or method == "pubchem_prior_only" and pmid == 0:
                    rank = None
                rows.append({"query_id_hash": h("fixture-query-" + str(i)), "fold": fold, "view": view,
                    "method": method, "rank": rank, "rr": 0. if rank is None else 1. / rank,
                    "np_eligible": eligible, "candidate_count": count, "truth_in_shortlist": truth,
                    "guard_applied": count > 0 and ("lib_guard" in method or method.startswith("lgbm_without_forward")
                        or method.startswith("lgbm_without_pubchem")) and within % 11 == 0,
                    "forward_candidates": forward, "pmid_candidates": pmid})
    return rows


def dump_oof(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=M.FIELDS); writer.writeheader(); writer.writerows(rows)


def report_fixture(rows, oof_sha):
    importance = [{"feature": name, "gain": float(100 - i), "split": 50 - i} for i, name in enumerate(M.FEATURES[:30])]
    folds = []
    for fold in range(5):
        folds.append({"fold": fold, "validation_query_views": 400, "frozen_base_models_sha256": {"fixture": h(str(fold))},
            "top30_gain_split": copy.deepcopy(importance), "training": {"reporting_fold_labels_used": 0,
                "training_folds": [f for f in range(5) if f != fold], "truth_candidate_injection": False,
                "in_sample_base_features_possible": True, "caveat": M.CAVEAT, "training_data_sha256": h("train" + str(fold)),
                "training_queries": 1400, "np_query_views": 600, "non_np_query_views": 800,
                "np_view_group_weight": 1. / 3., "non_np_molecule_weight": .05}})
    return {"status": "STAGE5_OUTER_FOLD_RANKERS_EVALUATED", "development": False, "full_five_fold_scored": True,
        "validation_molecules": 1250, "natural_product_molecules": 250, "production_rankers_fitted": True,
        "strict_nested": False, "unbiased_estimate_claimed": False, "five_fold_ensemble_used_in_cv": False,
        "truth_candidate_injection": False, "validation_labels_used_for_ranker_fit": False,
        "guard_thresholds_validation_tuned": False, "feature_receipts_verified_here": False, "caveat": M.CAVEAT,
        "production_rankers_feature_shift": M.SHIFT,
        "external_pretrained_forward_identity_overlap": "Requires a separate audit; local exclusions do not establish exclusion from public pretrained corpora",
        "folds": folds, "top30_gain_split": [{**r, "gain": r["gain"] * 5, "split": r["split"] * 5} for r in importance],
        "anonymous_oof_sha256": oof_sha, **M.aggregate(rows)}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.rows = rows_fixture(); self.csv = self.root / "anonymous_oof.csv"; self.report = self.root / "stage5_cv_report.json"
        dump_oof(self.csv, self.rows); self.value = report_fixture(self.rows, M.sha(self.csv)); self.save_report()

    def tearDown(self):
        self.temp.cleanup()

    def save_report(self):
        self.report.write_text(json.dumps(self.value, allow_nan=False))

    def save_rows(self):
        dump_oof(self.csv, self.rows); self.value["anonymous_oof_sha256"] = M.sha(self.csv); self.save_report()

    def bridge(self):
        bridge = {"format": "casmi26-stage5-private-hash-truth-bridge-v1",
            "purpose": "post_evaluation_only_never_training_or_production_input", "anonymous_oof_sha256": M.sha(self.csv),
            "cv_report_sha256": M.sha(self.report), "rows": [{"query_id_hash": h("fixture-query-" + str(i)),
                "truth_key": ik(i), "fold": i // 250} for i in range(1250)]}
        path = self.root / "private_hash_join.json"; path.write_text(json.dumps(bridge))
        alignment = {"format": "casmi26-stage5-hmac-bridge-alignment-receipt-v1", "status": "ACTUAL_OOF_HMAC_ALIGNMENT_VERIFIED",
            "anonymous_oof_sha256": M.sha(self.csv), "cv_report_sha256": M.sha(self.report), "private_hash_join_sha256": M.sha(path),
            "cv_input_sha256": h("cvinput"), "ownfold_index_sha256": h("ownfold"), "verified_query_views": 2000,
            "verified_rows": 28000, "verified_molecules": 1250, "methods": list(M.METHODS),
            "original_query_ids_returned": False, "hmac_key_material_returned": False, "audited_original_hmac_alignment": True,
            "alignment_module_sha256": M.SOURCE_SHA256["src/evaluation/stage5_reference_cohort_audit.py"]}
        receipt = self.root / "actual_alignment.json"; receipt.write_text(json.dumps(alignment))
        return path, receipt

    def test_actual_aggregate_definition_and_missing_zeros(self):
        result = M.validate_oof(self.csv, self.report)
        self.assertTrue(result["validated"])
        self.assertEqual(result["population"]["rows"], 28000)
        self.assertEqual(result["methods"]["forward_only"]["np"]["views"]["NP_CLASS_3"]["molecules"], 250)
        self.assertGreater(result["methods"]["cosine_only"]["expanded"]["empty_candidate_queries"], 0)
        self.assertFalse(result["scientific_limitations"]["strict_nested"])
        self.assertEqual(result["scientific_limitations"]["production_rankers_feature_shift"], M.SHIFT)
        self.assertFalse(result["cohort_alignment"]["hmac_recomputed_locally"])
        coverage = result["per_method_view_coverage"]["cosine_only"]["NP_CLASS_2"]
        self.assertEqual(coverage["molecules"], 250)
        self.assertEqual(coverage["truth_in_shortlist_molecules"] + coverage["missing_truth_molecules"], 250)
        self.assertGreater(coverage["missing_truth_molecules"], 0)
        json.dumps(result, allow_nan=False)

    def test_deleted_miss_cannot_improve_denominator(self):
        self.rows.pop(0); self.save_rows()
        with self.assertRaises(M.Rejected): M.validate_oof(self.csv, self.report)

    def test_duplicate_hash_view_method_or_changed_fold_rejected(self):
        self.rows[1] = dict(self.rows[0]); self.save_rows()
        with self.assertRaises(M.Rejected): M.validate_oof(self.csv, self.report)

    def test_rank_rr_and_unavailable_channel_rejected(self):
        self.rows[0]["rank"] = 1; self.rows[0]["rr"] = 1.; self.save_rows()
        with self.assertRaisesRegex(M.Rejected, "missing_truth_or_empty_pool"):
            M.validate_oof(self.csv, self.report)

    def test_rr_not_approximately_manipulated(self):
        selected = next(r for r in self.rows if r["rank"] is not None)
        selected["rr"] += 1e-15; self.save_rows()
        with self.assertRaisesRegex(M.Rejected, "rr_must_exactly"):
            M.validate_oof(self.csv, self.report)

    def test_coverage_cannot_change_between_methods(self):
        selected = next(r for r in self.rows if r["candidate_count"] > 0)
        selected["forward_candidates"] = 0 if selected["forward_candidates"] else 1
        self.save_rows()
        with self.assertRaisesRegex(M.Rejected, "coverage_or_fold_changed"):
            M.validate_oof(self.csv, self.report)

    def test_original_id_or_extra_truth_column_rejected(self):
        with self.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(*M.FIELDS, "truth_key")); writer.writeheader()
            writer.writerows({**r, "truth_key": ik(0)} for r in self.rows)
        self.value["anonymous_oof_sha256"] = M.sha(self.csv); self.save_report()
        with self.assertRaisesRegex(M.Rejected, "exact_12_columns"):
            M.validate_oof(self.csv, self.report)

    def test_public_report_metrics_must_match_oof(self):
        self.value["methods"]["cosine_only"]["expanded"]["mrr_at_25"] += .001; self.save_report()
        with self.assertRaisesRegex(M.Rejected, "report_metric_disagrees"):
            M.validate_oof(self.csv, self.report)

    def test_user_weights_and_non_nested_caveats_cannot_disappear(self):
        self.value["strict_nested"] = True; self.save_report()
        with self.assertRaisesRegex(M.Rejected, "scientific_limit"):
            M.validate_oof(self.csv, self.report)
        self.value["strict_nested"] = False; self.value["methods"]["cosine_only"]["np"]["weights"]["NP_CLASS_2"] = .60; self.save_report()
        with self.assertRaisesRegex(M.Rejected, "report_metric_disagrees"):
            M.validate_oof(self.csv, self.report)

    def test_wrong_top30_gain_and_forbidden_feature_rejected(self):
        self.value["top30_gain_split"][0]["gain"] += 1.; self.save_report()
        with self.assertRaisesRegex(M.Rejected, "top30_gain_outside"):
            M.validate_oof(self.csv, self.report)
        self.value["top30_gain_split"][0]["feature"] = "in_train"; self.save_report()
        with self.assertRaisesRegex(M.Rejected, "invalid_real_feature"):
            M.validate_oof(self.csv, self.report)

    def test_minimal_bridge_and_remote_alignment_without_hmac_key(self):
        bridge, receipt = self.bridge()
        result = M.validate_oof(self.csv, self.report, receipt, bridge)
        self.assertTrue(result["cohort_alignment"]["remote_hmac_alignment_receipt_bindings_verified"])
        self.assertFalse(result["cohort_alignment"]["hmac_recomputed_locally"])
        value = json.loads(bridge.read_text()); value["rows"][0]["np_eligible"] = True; bridge.write_text(json.dumps(value))
        with self.assertRaisesRegex(M.Rejected, "minimal_hash_literal_truth_fold_only"):
            M.validate_oof(self.csv, self.report, receipt, bridge)

    def test_bridge_wrong_fold_and_stale_receipt_rejected(self):
        bridge, receipt = self.bridge()
        value = json.loads(bridge.read_text()); value["rows"][0]["fold"] = 1; bridge.write_text(json.dumps(value))
        with self.assertRaisesRegex(M.Rejected, "fold_misalignment"):
            M.validate_oof(self.csv, self.report, receipt, bridge)
        bridge, receipt = self.bridge()
        value = json.loads(receipt.read_text()); value["private_hash_join_sha256"] = h("wrong"); receipt.write_text(json.dumps(value))
        with self.assertRaisesRegex(M.Rejected, "remote_hmac_alignment"):
            M.validate_oof(self.csv, self.report, receipt, bridge)

    def test_default_import_does_not_import_science_or_kaggle(self):
        import subprocess
        program = "import runpy,sys;runpy.run_path(sys.argv[1]);assert not any(k=='src' or k.startswith(('src.','kaggle','torch')) for k in sys.modules)"
        result = subprocess.run([sys.executable, "-I", "-B", "-c", program, str(PROJECT / "scripts/stage5_return_metrics.py")], capture_output=True)
        self.assertEqual(result.returncode, 0)

    def test_cohort_typed_rows_cannot_drift_from_real_oof_bytes(self):
        bridge, receipt = self.bridge(); parsed = M.parse_oof(self.csv)
        row = next(r for r in parsed if r["rank"] is not None)
        row["rank"] = 1; row["rr"] = 1.
        with self.assertRaisesRegex(M.Rejected, "typed_rows_changed"):
            M.derive_reference_cohorts(bridge, parsed, "unused-reference.json", "unused.tsv", "unused-labels.tsv",
                project_root=PROJECT, cohort_alignment_receipt=receipt)


class RealReferenceReadOnlyTests(unittest.TestCase):
    def test_pinned_existing_reference_cohorts_with_synthetic_oof(self):
        root = PROJECT / "tests/fixtures/stage5_reference_cohorts"
        audit = root / "pretraining-membership/public_msg_reference_membership_audit.json"
        msg = root / "MassSpecGym1.5.tsv"
        labels = root / "source/ms-pred-e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/data/spec_datasets/msg/labels.tsv"
        if not all(p.is_file() for p in (audit, msg, labels)): self.skipTest("private reference inputs unavailable")
        fixture = Fixture(); fixture.setUp()
        try:
            bridge, receipt = fixture.bridge(); parsed = M.parse_oof(fixture.csv)
            result = M.derive_reference_cohorts(bridge, parsed, audit, msg, labels,
                project_root=PROJECT, include_expanded=True, cohort_alignment_receipt=receipt)
            self.assertTrue(result["validated"])
            self.assertEqual(len(result["cohorts"]), 11)
            for cohort in result["cohorts"].values():
                self.assertEqual(sum(v["molecules"] for v in cohort["NP"].values()), 250)
                self.assertEqual(sum(v["molecules"] for v in cohort["EXPANDED"].values()), 1250)
                for partition in cohort["NP"].values():
                    self.assertEqual(len(partition["methods"]), 14)
                    for scores in partition["methods"].values():
                        for values in scores["views"].values():
                            self.assertEqual(values["molecules"], partition["molecules"])
                            if not partition["molecules"]: self.assertIsNone(values["mrr_at_25"])
            self.assertFalse(result["reference_membership_is_exact_historical_checkpoint_exposure"])
            self.assertFalse(result["model_fit_or_inference_executed"])
            self.assertFalse(result["cohort_alignment"]["hmac_recomputed_locally"])
            public = json.dumps(result)
            self.assertNotIn(ik(0), public)
            self.assertNotIn(h("fixture-query-0"), public)
        finally:
            fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
