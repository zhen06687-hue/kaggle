"""Synthetic-only tests for raw-key screening and exact NP identity confirmation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import verify_training_np_ids as verifier
from prepare_isomers import Canonicalizer


def work_root():
    result=Path(__file__).resolve().parents[4]/"work"/"np_membership_synthetic_tests"
    result.mkdir(parents=True,exist_ok=True)
    return result


class MembershipTests(unittest.TestCase):
    def setUp(self):
        self.canonicalizer=Canonicalizer()
        self.acid=self.canonicalizer("CC(=O)O").candidate_id
        self.ethanol=self.canonicalizer("CCO").candidate_id
        self.amine=self.canonicalizer("CCN").candidate_id

    def fixture(self,root):
        license_path=root/"CC0.txt";license_path.write_text("Synthetic CC0 license fixture only")
        csv=root/"raw.csv"
        csv.write_text("standard_inchi_key,canonical_smiles,ignored_np_score\n"
            +f"{self.acid}-UHFFFAOYSA-N,CC(=O)[O-],DO_NOT_READ\n"
            +f"{self.ethanol}-UHFFFAOYSA-N,CCO,DO_NOT_READ\n"
            +f"{self.acid}-UHFFFAOYSA-N,CCN,DO_NOT_READ\n")
        receipt=root/"receipts.json"
        verifier.json_out(receipt,{"approved":True,"review_reference":"synthetic fixture only","sources":[{
            "name":"coconut","path":str(csv),"sha256":verifier.sha256(csv),"format":"csv",
            "smiles_column":"canonical_smiles","license_id":"CC0-1.0","np_membership":True,
            "license_reviewed":True,"training_allowed":True,"redistribution_allowed":True,
            "provenance_url":"https://example.invalid/raw","license_url":"https://example.invalid/license",
            "license_evidence":[{"path":str(license_path),"sha256":verifier.sha256(license_path)}]}]})
        training=root/"training.json";verifier.json_out(training,[self.acid,self.amine])
        holdout=root/"holdout.json";verifier.json_out(holdout,{"tuning":[self.ethanol],"assessment":[]})
        return receipt,csv,training,holdout

    def test_raw_key_label_does_not_override_computed_identity(self):
        rows=[(self.acid,"CC(=O)[O-]"),(self.acid,"CCN"),(self.amine,"not_smiles"),
              (self.ethanol,"CCO"),(None,"CCN")]
        keys,counts,mismatches=verifier.confirmed_members(rows,{self.acid,self.amine},{self.ethanol},self.canonicalizer)
        self.assertEqual(keys,{self.acid})
        self.assertEqual(counts["raw_key_metric_identity_mismatch_rows"],1)
        self.assertEqual(counts["matching_smiles_invalid"],1)
        self.assertEqual(counts["verified_training_np_identities"],1)
        self.assertEqual(mismatches[0]["computed_metric_id"],self.amine)

    def test_protected_holdout_overlap_fails(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            verifier.confirmed_members([],{self.acid},{self.acid},self.canonicalizer)

    def test_wrong_raw_alias_key_is_unknown_not_invented_np(self):
        rows=[(self.ethanol,"CC(=O)O")]
        keys,counts,_=verifier.confirmed_members(rows,{self.acid},set(),self.canonicalizer)
        self.assertFalse(keys)
        self.assertEqual(counts["training_identities_without_confirmed_membership"],1)

    def test_full_csv_projection_and_output_cli(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt,csv,training,holdout=self.fixture(root);out=root/"new_output"
            with redirect_stdout(io.StringIO()):
                code=verifier.main(["--approved-source-receipts",str(receipt),"--receipts-sha256",verifier.sha256(receipt),
                    "--training-key-file",str(training),"--training-key-sha256",verifier.sha256(training),
                    "--holdout-key-file",str(holdout),"--holdout-sha256",verifier.sha256(holdout),"--output-dir",str(out)])
            self.assertEqual(code,0)
            self.assertEqual(json.loads((out/"verified_training_np_ids.json").read_text()),[self.acid])
            manifest=json.loads((out/"training_np_membership_manifest.json").read_text())
            self.assertEqual(manifest["raw_columns_read"],["standard_inchi_key","canonical_smiles"])
            self.assertTrue(manifest["raw_key_alone_never_accepted"])
            self.assertFalse(manifest["learned_np_score_read"])
            self.assertEqual(manifest["counts"]["raw_rows_scanned"],3)

    def test_tamper_and_unapproved_source_fail_before_rows(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt,csv,_,_=self.fixture(root)
            csv.write_text("tampered")
            with self.assertRaisesRegex(ValueError,"SHA-bound"):
                verifier.admit_coconut(receipt,verifier.sha256(receipt))
            document=json.loads(receipt.read_text());document["approved"]=False
            verifier.json_out(receipt,document)
            with self.assertRaisesRegex(ValueError,"approval"):
                verifier.admit_coconut(receipt,verifier.sha256(receipt))

    def test_key_column_ambiguity_requires_explicit_choice(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            path=Path(temporary)/"ambiguous.csv"
            path.write_text("standard_inchi_key,inchikey,canonical_smiles\n")
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                verifier.resolve_columns(path,"canonical_smiles")
            self.assertEqual(verifier.resolve_columns(path,"canonical_smiles","inchikey"),("inchikey","canonical_smiles"))


if __name__=="__main__":
    unittest.main()
