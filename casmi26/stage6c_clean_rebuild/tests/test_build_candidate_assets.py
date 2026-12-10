"""Synthetic-only source admission and bounded candidate-rebuild tests."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import build_candidate_assets as builder


def work_root():
    result=Path(__file__).resolve().parents[4]/"work"/"candidate_builder_synthetic_tests"
    result.mkdir(parents=True,exist_ok=True)
    return result


class CandidateBuilderTests(unittest.TestCase):
    def fixture(self,root):
        license_path=root/"synthetic_primary_license.txt"
        license_path.write_text("Synthetic fixture structures and text: CC0-1.0\n")
        coconut=root/"synthetic_coconut.csv"
        coconut.write_text('canonical_smiles,ignored_probability\nCC(=O)Oc1ccccc1C(=O)O,DO_NOT_USE\nCn1c(=O)c2c(ncn2C)n(C)c1=O,DO_NOT_USE\n')
        msg=root/"synthetic_msg.tsv"
        msg.write_text('smiles\tignored_probability\nCC(=O)Oc1ccccc1C(=O)[O-]\tDO_NOT_USE\nc1ccccc1\tDO_NOT_USE\ninvalid-smiles\tDO_NOT_USE\n')
        sources=[]
        for name,path,fmt,column,license_id in (("coconut",coconut,"csv","canonical_smiles","CC0-1.0"),
                ("massspecgym",msg,"tsv","smiles","MIT")):
            sources.append({"name":name,"path":str(path),"sha256":builder.sha256(path),
                "format":fmt,"smiles_column":column,"license_id":license_id,
                "license_url":"https://example.invalid/synthetic-license",
                "provenance_url":"https://example.invalid/synthetic-only",
                "license_reviewed":True,"training_allowed":True,"redistribution_allowed":True,
                "license_evidence":[{"path":str(license_path),"sha256":builder.sha256(license_path)}]})
        receipt=root/"approved.json"
        builder.json_out(receipt,{"approved":True,"review_reference":"synthetic tests only","sources":sources})
        return receipt

    def test_missing_permission_or_unknown_license_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root)
            document=json.loads(receipt.read_text());document["sources"][0]["license_reviewed"]=False
            builder.json_out(receipt,document)
            with self.assertRaisesRegex(ValueError,"not explicitly reviewed"):
                builder.admit_sources(receipt,builder.sha256(receipt))
            document["sources"][0]["license_reviewed"]=True
            document["sources"][0]["license_id"]="CC-BY-NC-4.0"
            builder.json_out(receipt,document)
            with self.assertRaisesRegex(ValueError,"restrictive"):
                builder.admit_sources(receipt,builder.sha256(receipt))

    def test_tampered_source_or_primary_receipt_rejected(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root)
            document=json.loads(receipt.read_text())
            Path(document["sources"][0]["path"]).write_text("tampered")
            with self.assertRaisesRegex(ValueError,"SHA-bound"):
                builder.admit_sources(receipt,builder.sha256(receipt))

    def test_provider_scope_cannot_invent_np_or_unqualified_pubchem_membership(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root)
            document=json.loads(receipt.read_text());document["sources"][1]["np_membership"]=True
            builder.json_out(receipt,document)
            with self.assertRaisesRegex(ValueError,"NP membership"):
                builder.admit_sources(receipt,builder.sha256(receipt))
            document["sources"][1].update(name="pubchem",np_membership=False)
            builder.json_out(receipt,document)
            with self.assertRaisesRegex(ValueError,"source-qualified"):
                builder.admit_sources(receipt,builder.sha256(receipt))

    def test_raw_rebuild_real_smiles_dedup_physical_fields_and_source_union(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root);output=root/"new_assets"
            with redirect_stdout(io.StringIO()):
                result=builder.main(["--raw-source","--approved-source-receipts",str(receipt),
                    "--receipts-sha256",builder.sha256(receipt),"--output-dir",str(output),"--workers","1"])
            self.assertEqual(result,0)
            manifest=json.loads((output/"candidate_assets_manifest.json").read_text())
            self.assertEqual(manifest["status"],"complete")
            self.assertFalse(manifest["learned_np_prior_read"])
            self.assertEqual(manifest["counts"]["candidates"],2)
            tiers=pq.read_table(output/"clean_pubchem_tier.parquet").to_pylist()
            knowledge=pq.read_table(output/"clean_np_knowledge_table.parquet").to_pylist()
            self.assertEqual(len(knowledge),2)
            self.assertTrue(all(record["verified_np_membership"] for record in knowledge))
            aspirin=next(record for record in tiers if record["formula"]=="C9H8O4")
            self.assertEqual(aspirin["source_flags"],builder.SOURCE_BITS["coconut"]|builder.SOURCE_BITS["massspecgym"])
            self.assertAlmostEqual(aspirin["exact_mass"],180.042258736,places=6)
            self.assertEqual(aspirin["source_qualified_tier"],1)
            self.assertFalse(any("probability" in field or "likeness" in field for field in knowledge[0]))
            self.assertEqual(manifest["counts"]["filtered:outside_140_1200_da"],1)
            self.assertEqual(manifest["counts"]["filtered:invalid_smiles"],1)
            self.assertFalse((output/".build_structures.sqlite").exists())

    def test_bad_external_tautomer_is_counted_without_hiding_integrity_errors(self):
        from rdkit.Chem import rdchem
        builder.initialize_worker()
        *chemistry, canonicalizer = builder._worker_context
        aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        rows = [(aspirin, builder.SOURCE_BITS["coconut"], None)]
        with mock.patch.object(builder, "_worker_context", (*chemistry, mock.Mock(
                cache={}, side_effect=rdchem.KekulizeException("synthetic RDKit failure")))):
            self.assertEqual(builder.process_structure_batch(rows), [(None, "rdkit_sanitization:KekulizeException")])
            with self.assertRaises(rdchem.KekulizeException):
                builder.process_structure_batch([(aspirin, 1, "AAAAAAAAAAAAAA")])
        with mock.patch.object(builder, "_worker_context", (*chemistry, mock.Mock(
                cache={}, side_effect=ValueError(
                    "invalid official normalized_smiles: synthetic standardized aromatic form")))):
            self.assertEqual(builder.process_structure_batch(rows), [
                (None, "standardized_smiles_cannot_be_reparsed"),
            ])
            with self.assertRaisesRegex(ValueError, "invalid official normalized_smiles"):
                builder.process_structure_batch([(aspirin, 1, "AAAAAAAAAAAAAA")])
        with mock.patch.object(builder, "_worker_context", (*chemistry, mock.Mock(
                cache={}, side_effect=ValueError("unrelated producer failure")))):
            with self.assertRaisesRegex(ValueError, "unrelated producer"):
                builder.process_structure_batch(rows)
        self.assertEqual(len(canonicalizer.cache), 0)

    def test_spawn_workers_match_single_worker_outputs(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root)
            results=[]
            for workers in (1,2):
                output=root/f"workers_{workers}"
                with redirect_stdout(io.StringIO()):
                    builder.main(["--raw-source","--approved-source-receipts",str(receipt),
                        "--receipts-sha256",builder.sha256(receipt),"--output-dir",str(output),
                        "--workers",str(workers),"--batch-size","1"])
                results.append(pq.read_table(output/"clean_pubchem_tier.parquet").to_pylist())
            self.assertEqual(results[0],results[1])

    def test_legacy_missing_creation_binding_fails_closed(self):
        import argparse
        with tempfile.TemporaryDirectory(dir=work_root()) as temporary:
            root=Path(temporary);receipt=self.fixture(root)
            document,admitted=builder.admit_sources(receipt,builder.sha256(receipt))
            manifest=root/"legacy_manifest.json";builder.json_out(manifest,{"files":{},"rows":1})
            args=argparse.Namespace(source_manifest=manifest,source_manifest_sha256=builder.sha256(manifest),
                                    source_catalogue=root/"unread_catalogue.parquet",source_flags=None,source_keys=None)
            with self.assertRaisesRegex(ValueError,"creation-code/source"):
                list(builder.legacy_rows(args,document,admitted))


if __name__=="__main__":
    unittest.main()
