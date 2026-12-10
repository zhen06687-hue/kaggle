"""Adversarial tests of the provenance gate; fixtures contain no real models/data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "verify_stage5_reuse.py"
SPEC = importlib.util.spec_from_file_location("verify_stage5_reuse", MODULE_PATH)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class ReuseGateTests(unittest.TestCase):
    def setUp(self):
        self.scratch = MODULE_PATH.parents[1] / "work"
        self.scratch.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="reuse-verifier-", dir=self.scratch)).resolve()
        self.source_root = self.root / "frozen_source"
        self.pins = {"manifests": {}, "sources": {}, "stage4_reports": {}, "data": {}}
        self._fixture()

    def tearDown(self):
        # Verify the absolute deletion target before recursive test cleanup.
        self.root.relative_to(self.scratch.resolve())
        self.assertTrue(self.root.name.startswith("reuse-verifier-"))
        shutil.rmtree(self.root)

    def put(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, dict):
            data = (json.dumps(data, sort_keys=True) + "\n").encode()
        elif isinstance(data, str):
            data = data.encode()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def read(self, relative):
        return json.loads((self.root / relative).read_text())

    def declared(self, relative):
        return gate.EXPECTED_ROOT + "/" + relative

    def _fixture(self):
        for relative in gate.TRUSTED_PINS["data"]:
            self.pins["data"][relative] = self.put(relative, b"opaque data; never parsed")
        constructor = (
            "def train_stage4_retriever_fold():\n"
            "    spectrum = HierarchicalSpectrumEncoder()\n"
            "    molecular = MolecularGraphEncoder()\n"
            "    initialization = _load_fold_initialization()\n"
        )
        for relative in gate.SOURCE_BINDINGS:
            text = constructor if relative.endswith("stage4_training.py") else "# audited fixture source\n"
            self.pins["sources"][relative] = self.put("frozen_source/" + relative, text)
        paths4, paths5, embedding = [], [], []
        for fold in range(5):
            train_index = f"cv_splits/fold_{fold}/train_indices.parquet"
            index_sha = self.put(train_index, f"opaque index {fold}")
            audit = {"official_identity_overlap": 0, "exact_spectrum_overlap": 0,
                     "legacy_identity_overlap": 0, "excluded_training_folds": [fold],
                     "train_indices_sha256": index_sha,
                     "metadata_sha256": self.pins["data"]["processed/clean_train_meta.parquet"],
                     "training_indices_path": self.declared(train_index)}
            parent = None
            for stage, rows in ((4, paths4), (5, paths5)):
                base = f"stage{stage}/models/fold_{fold}/retriever"
                weight_sha = self.put(base + "/retriever_weights.pt",
                                      b"intentionally invalid torch checkpoint " + str((stage, fold)).encode())
                audit_sha = self.put(base + "/fold_training_audit.json", audit)
                provenance = {"stage": stage, "excluded_training_folds": [fold],
                              "training_audit_sha256": audit_sha,
                              "train_indices_sha256": index_sha}
                provenance.update({key: self.pins["data"][relative]
                                   for key, relative in gate.PROVENANCE_DATA.items()})
                bindings = self.pins["sources"] if stage == 5 else {
                    key: self.pins["sources"][key] for key in gate.PARENT_SOURCE_PATHS}
                report = {"formal_training_completed": True,
                          "config": {"smoke_steps": None, "smoke_seconds": None},
                          "checkpoint_sha256": weight_sha,
                          "training_provenance": provenance, "implementation_binding": bindings,
                          "initialization": None if stage == 4 else {
                              "parent_checkpoint_sha256": parent["checkpoint_sha256"],
                              "stage4_implementation_binding": parent["implementation_binding"]}}
                report_sha = self.put(base + "/training_report.json", report)
                rows.append({"fold": fold, "checkpoint": self.declared(base + "/retriever_weights.pt"),
                             "training_report": self.declared(base + "/training_report.json"),
                             "training_audit": self.declared(base + "/fold_training_audit.json"),
                             "train_indices": self.declared(train_index)})
                if stage == 4:
                    parent = report
                    self.pins["stage4_reports"][fold] = report_sha
                else:
                    embedding.append({"fold": fold, "checkpoint_sha256": weight_sha,
                                      "training_report_sha256": report_sha,
                                      "training_audit_sha256": audit_sha,
                                      "stage5_formal_evidence": {
                                          "parent_checkpoint_sha256": parent["checkpoint_sha256"]}})
        for relative, rows in ((gate.STAGE4_PATHS, paths4), (gate.STAGE5_PATHS, paths5),
                               (gate.EMBEDDING_MANIFEST, embedding)):
            self.pins["manifests"][relative] = self.put(relative, {"folds": rows})

    def verify(self):
        return gate.verify_stage5_reuse(self.root, self.source_root,
                                        _trusted_pins=copy.deepcopy(self.pins))

    def test_production_trust_anchors_are_full_sha256_values(self):
        def check(value):
            if isinstance(value, dict):
                for child in value.values():
                    check(child)
            else:
                self.assertIsNotNone(gate.SHA_PATTERN.fullmatch(value), value)
        check(gate.TRUSTED_PINS)

    def test_complete_source_verified_root_can_pass_without_loading_fake_weights(self):
        result = self.verify()
        self.assertEqual(result["status"], "GREEN")
        self.assertEqual(len(result["folds"]), 5)
        self.assertFalse(result["checkpoint_deserialization_performed"])
        self.assertFalse(result["numeric_values_read"])

    def test_earlier_initialization_is_blocked_even_when_boolean_claims_are_favorable(self):
        relative = "stage4/models/fold_0/retriever/training_report.json"
        report = self.read(relative)
        report["initialization"] = {"checkpoint_sha256": "a" * 64,
                                    "external_pretrained_base_used": False,
                                    "same_fold_and_data_verified": True}
        self.pins["stage4_reports"][0] = self.put(relative, report)
        result = self.verify()
        self.assertEqual(result["status"], "NOT_GREEN")
        self.assertIn("NON_ROOT_PARENT_INITIALIZATION", result["folds"][0]["error"])
        self.assertEqual(result["folds"][0]["unresolved_initializer_sha256"], "a" * 64)

    def test_checkpoint_tampering_is_detected_by_current_full_hash(self):
        self.put("stage5/models/fold_2/retriever/retriever_weights.pt", b"changed")
        result = self.verify()
        self.assertFalse(result["green"])
        self.assertIn("SHA mismatch", result["folds"][2]["error"])

    def test_report_tampering_cannot_self_authorize_a_changed_weight(self):
        relative = "stage5/models/fold_0/retriever/training_report.json"
        report = self.read(relative)
        report["checkpoint_sha256"] = self.put(
            "stage5/models/fold_0/retriever/retriever_weights.pt", b"changed")
        self.put(relative, report)
        result = self.verify()
        self.assertIn("SHA mismatch", result["folds"][0]["error"])

    def test_current_source_tampering_fails_before_model_checks(self):
        self.put("frozen_source/src/pipeline/stage4_training.py", "# changed\n")
        result = self.verify()
        self.assertEqual(result["errors"][0]["code"], "TRUST_ANCHOR_OR_INPUT_FAILURE")
        self.assertEqual(result["folds"], [])

    def test_current_official_training_bytes_must_match(self):
        self.put("raw/train.parquet", b"wrong training bytes")
        result = self.verify()
        self.assertFalse(result["green"])
        self.assertIn("raw", result["errors"][0]["detail"])

    def test_missing_fold_is_rejected_even_in_a_hash_bound_manifest(self):
        manifest = self.read(gate.STAGE5_PATHS)
        manifest["folds"].pop()
        self.pins["manifests"][gate.STAGE5_PATHS] = self.put(gate.STAGE5_PATHS, manifest)
        result = self.verify()
        self.assertIn("exactly one record", result["errors"][0]["detail"])

    def test_declared_path_outside_root_is_rejected(self):
        manifest = self.read(gate.STAGE5_PATHS)
        manifest["folds"][0]["checkpoint"] = str(self.root.parent / "outside.pt")
        self.pins["manifests"][gate.STAGE5_PATHS] = self.put(gate.STAGE5_PATHS, manifest)
        result = self.verify()
        self.assertIn("escapes asset root", result["folds"][0]["error"])

    def test_duplicate_json_keys_are_rejected_not_overwritten(self):
        text = '{"folds": [], "folds": []}'
        self.pins["manifests"][gate.STAGE5_PATHS] = self.put(gate.STAGE5_PATHS, text)
        result = self.verify()
        self.assertIn("duplicate JSON key", result["errors"][0]["detail"])

    def add_stage3_ancestors(self):
        root_code = (
            "def train_fold(resume_path=None):\n"
            "    spectrum = HierarchicalSpectrumEncoder()\n"
            "    molecular = MolecularGraphEncoder()\n"
            "    if resume_path is not None:\n"
            "        resumed = torch.load(resume_path)\n"
            "        validate_training_resume(resumed)\n"
            "        spectrum.load_state_dict(resumed)\n"
        )
        self.pins["sources"]["src/pipeline/stage3.py"] = self.put(
            "frozen_source/src/pipeline/stage3.py", root_code)
        self.pins["stage3_reports"] = {}
        roots, locators = [], []
        embedding = self.read(gate.EMBEDDING_MANIFEST)
        for fold in range(5):
            parent_path = f"stage4/models/fold_{fold}/retriever/training_report.json"
            parent = self.read(parent_path)
            parent["implementation_binding"] = {
                key: self.pins["sources"][key] for key in gate.PARENT_SOURCE_PATHS}
            proof = dict(parent["training_provenance"])
            proof.pop("stage")
            base = f"stage3/models/fold_{fold}/retriever"
            digest = self.put(base + "/retriever_weights.pt", f"invalid root checkpoint {fold}")
            old_audit = self.read(f"stage4/models/fold_{fold}/retriever/fold_training_audit.json")
            self.put(base + "/fold_training_audit.json", old_audit)
            report = {"kind": "retriever_training", "completed_phases": ["pretrain", "domain_finetune"],
                      "optimizer_steps": 12000, "config": {"smoke_seconds": None,
                          "pretrain_steps": 10000, "finetune_steps": 2000},
                      "checkpoint_sha256": digest, "training_provenance": proof}
            self.pins["stage3_reports"][fold] = self.put(base + "/training_report.json", report)
            roots.append({"fold": fold, "retriever": {**proof, "checkpoint_sha256": digest}})
            locators.append({"fold": fold, "checkpoint": base + "/retriever_weights.pt",
                             "training_report": base + "/training_report.json",
                             "training_audit": base + "/fold_training_audit.json",
                             "source_root": "frozen_source"})
            parent["initialization"] = {"checkpoint_sha256": digest,
                                       "source_training_provenance": proof}
            self.pins["stage4_reports"][fold] = self.put(parent_path, parent)
            child_path = f"stage5/models/fold_{fold}/retriever/training_report.json"
            child = self.read(child_path)
            child["implementation_binding"] = dict(self.pins["sources"])
            child["initialization"]["stage4_implementation_binding"] = parent["implementation_binding"]
            embedding["folds"][fold]["training_report_sha256"] = self.put(child_path, child)
        self.pins["stage3_model_provenance"] = self.put(
            gate.STAGE3_MODEL_PROVENANCE, {"folds": roots})
        self.pins["manifests"][gate.EMBEDDING_MANIFEST] = self.put(
            gate.EMBEDDING_MANIFEST, embedding)
        self.put("ancestor_locators.json", {"model_provenance": gate.STAGE3_MODEL_PROVENANCE,
                                          "folds": locators})
        return self.root / "ancestor_locators.json"

    def test_known_own_stage3_chain_closes_without_checkpoint_deserialization(self):
        config = self.add_stage3_ancestors()
        result = gate.verify_stage5_reuse(self.root, self.source_root,
                                         ancestor_config=config, _trusted_pins=self.pins)
        self.assertEqual(result["status"], "GREEN", result["errors"])
        self.assertTrue(all(r["from_scratch_ancestor_verified"] for r in result["folds"]))
        self.assertTrue(result["folds"][0]["stage3_root"]["old_report_has_no_per_run_source_hashes"])
        self.assertFalse(result["checkpoint_deserialization_performed"])

    def test_stage3_initializer_current_hash_is_enforced(self):
        config = self.add_stage3_ancestors()
        self.put("stage3/models/fold_1/retriever/retriever_weights.pt", b"wrong root")
        result = gate.verify_stage5_reuse(self.root, self.source_root,
                                         ancestor_config=config, _trusted_pins=self.pins)
        self.assertFalse(result["green"])
        self.assertIn("SHA mismatch", result["folds"][1]["error"])

    def test_root_source_rejects_unguarded_weight_load(self):
        source = (
            "def train_fold(resume_path=None):\n"
            "    spectrum = HierarchicalSpectrumEncoder()\n"
            "    molecular = MolecularGraphEncoder()\n"
            "    validate_training_resume(None)\n"
            "    spectrum.load_state_dict(torch.load('external.pt'))\n"
        )
        with self.assertRaisesRegex(gate.VerificationError, "unguarded weight load"):
            gate.verify_stage3_constructor(source)



if __name__ == "__main__":
    unittest.main()
