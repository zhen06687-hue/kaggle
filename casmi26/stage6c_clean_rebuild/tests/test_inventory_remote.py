"""Tests for payload isolation, bounded enumeration, and symlink rejection."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[1] / "scripts" / "inventory_remote.py"
spec = importlib.util.spec_from_file_location("inventory_remote", SCRIPT)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class InventorySafetyTests(unittest.TestCase):
    def test_model_and_data_payloads_are_never_opened(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for filename in ("model.pt", "weights.pkl", "features.parquet", "scores.csv", "vectors.npy"):
                (root / filename).write_bytes(b"DO_NOT_OPEN_MODEL_OR_NUMERICAL_PAYLOAD")
            source = root / "train.py"
            source.write_text("print('not executed')\n", encoding="utf-8")
            original_open = os.open
            opened = []

            def source_only_open(path, *args, **kwargs):
                opened.append(Path(path).name)
                self.assertEqual(Path(path).suffix, ".py")
                return original_open(path, *args, **kwargs)

            with mock.patch.object(inventory.os, "open", side_effect=source_only_open):
                report = inventory.collect_tree(root, hash_source=True)
            self.assertEqual(opened, ["train.py"])
            entries = {entry["path"]: entry for entry in report["entries"]}
            self.assertEqual(len(entries), 6)
            self.assertEqual(entries["train.py"]["source_hash_state"], "hashed_utf8_py_source")
            for name, row in entries.items():
                if name != "train.py":
                    self.assertNotIn("source_sha256", row)
            self.assertNotIn("DO_NOT_OPEN", json.dumps(report))

    def test_default_inventory_opens_no_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "source.py").write_text("raise RuntimeError('must not run')\n")
            with mock.patch.object(inventory.os, "open", side_effect=AssertionError("payload open")):
                report = inventory.collect_tree(root)
            self.assertEqual(report["recorded_entry_count"], 1)
            self.assertNotIn("source_sha256", report["entries"][0])

    def test_sensitive_names_and_contents_do_not_enter_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sensitive = root / ".ssh"
            sensitive.mkdir()
            (sensitive / "id_ed25519").write_text("NEVER_EXPOSE_SECRET_VALUE")
            for name in (".env", "kaggle.json", "autodl_connection.json", "api-token.txt", "credentials.json", "key.pem"):
                (root / name).write_text("NEVER_EXPOSE_SECRET_VALUE")
            (root / "safe.py").write_text("pass\n")
            report = inventory.collect_tree(root, hash_source=True)
            text = json.dumps(report)
            self.assertEqual([row["path"] for row in report["entries"]], ["safe.py"])
            for forbidden in ("NEVER_EXPOSE", ".ssh", "autodl_connection", "api-token", "credentials.json"):
                self.assertNotIn(forbidden, text)
            self.assertEqual(report["excluded_name_count"], 7)

    def test_descendant_symlink_is_recorded_but_not_followed(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "root"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "must_not_visit.pt").write_bytes(b"NO_READ")
            try:
                (root / "linked").symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"symlink creation unavailable: {type(exc).__name__}")
            report = inventory.collect_tree(root, max_depth=10, hash_source=True)
            self.assertEqual([entry["path"] for entry in report["entries"]], ["linked"])
            self.assertEqual(report["entries"][0]["kind"], "symlink_not_followed")
            with self.assertRaises(ValueError):
                inventory.collect_tree(root / "linked")
            with self.assertRaises(ValueError):
                inventory.collect_tree(root / "linked" / "subdirectory")

    def test_entry_and_depth_limits_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "a"
            nested.mkdir()
            (nested / "deep.py").write_text("pass\n")
            for index in range(10):
                (root / f"model{index}.pt").write_bytes(b"not opened")
            bounded = inventory.collect_tree(root, max_entries=2)
            self.assertLessEqual(bounded["recorded_entry_count"], 2)
            self.assertEqual(bounded["visited_entries"], 2)
            self.assertTrue(bounded["truncated"])
            shallow = inventory.collect_tree(root, max_depth=1)
            self.assertNotIn("a/deep.py", [entry["path"] for entry in shallow["entries"]])
            self.assertEqual(inventory.collect_tree(root, max_depth=0)["entries"], [])

    def test_source_hash_limit_and_binary_source_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "large.py").write_bytes(b"x" * (inventory.SOURCE_LIMIT + 1))
            (root / "binary.py").write_bytes(b"\x00modelpayload")
            report = inventory.collect_tree(root, hash_source=True)
            states = {row["path"]: row["source_hash_state"] for row in report["entries"]}
            self.assertEqual(states["large.py"], "source_size_limit")
            self.assertEqual(states["binary.py"], "not_text_source")

    def test_cli_refuses_symlink_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "existing.json"
            target.write_text("PRESERVE_ME")
            link = root / "linked.json"
            try:
                link.symlink_to(target)
            except OSError as exc:
                self.skipTest(f"symlink creation unavailable: {type(exc).__name__}")
            with mock.patch.object(inventory, "build_report", side_effect=AssertionError("must reject before probe")):
                self.assertEqual(inventory.main(["--root", str(root), "--output", str(link)]), 2)
            self.assertEqual(target.read_text(), "PRESERVE_ME")


if __name__ == "__main__":
    unittest.main()