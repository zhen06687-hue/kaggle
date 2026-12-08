"""Small, local CF metadata contract tests; reuse returned metadata read-only."""
import copy
import os
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import unittest


PROJECT = Path(__file__).resolve().parents[1]
HERE = Path(os.environ.get('STAGE5_PRIVATE_CF_METADATA_ROOT', PROJECT / 'tests/fixtures/cf_lineage_metadata'))


class CFContractTests(unittest.TestCase):
    def setUp(self):
        if not (HERE / 'stage5-r8-formal-close-v5.plan.actual_prepared.json').is_file():
            self.skipTest('optional original private CF metadata is absent')
        spec = importlib.util.spec_from_file_location('cf_final_collector', PROJECT / 'scripts/collect_stage5_small_return_v5.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        m = self.module
        m.Path = Path
        m.HEX = re.compile('[0-9a-f]{64}')
        def need(value, reason):
            if not value:
                raise ValueError(reason)
        def regular(path):
            path = Path(path)
            need(path.is_file() and not path.is_symlink(), 'test_regular_file_required')
            need(path.stat().st_size < 1024 * 1024, 'test_metadata_only_required')
            return path
        m.need, m.regular = need, regular
        m.sha = lambda path: hashlib.sha256(regular(path).read_bytes()).hexdigest()
        m.digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.original_read = lambda path: json.loads(regular(path).read_text())
        m.read = self.original_read
        self.formal = m.read(HERE / 'stage5-r8-formal-close-v5.plan.actual_prepared.json')
        self.root = Path(self.formal['root'])
        self.plans = [{'root': str(self.root)}, {}, self.formal]
        self.resolved = []
        self.receipt_path = self.resolve(Path(self.formal['cf_guarded_reference_typing_receipt']['path']))
        self.base = m.read(self.receipt_path)['original_context']

    def resolve(self, original):
        self.resolved.append(str(original))
        for prefix in ('r8_cf_guard_reference_typing_actual_return_r1',
            'r8_three_metadata_lineage_actual_return_r1',
            'r8_full_code_diagnostic_original_actual_return_r1',
            'r8_formal4_actual_context_complete_return_r1'):
            candidate = HERE / prefix / original.relative_to(self.root)
            if candidate.is_file():
                return candidate
        candidate = HERE / original.relative_to(self.root / 'stage5/provenance')
        if candidate.is_file():
            return candidate
        raise AssertionError('unexpected metadata resolution: ' + str(original))

    def run_contract(self):
        return self.module.cf_typing_inputs(self.plans, self.resolve, self.base)

    def mutate_read(self, target, mutation):
        def read(path):
            value = self.original_read(path)
            if target(value, Path(path)):
                mutation(value)
            return value
        self.module.read = read

    def test_actual_metadata_and_selection_scope(self):
        selected, result = self.run_contract()
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(row['actual'].stat().st_size for row in selected.values()), 1795161)
        self.assertTrue(all(row['path'].suffix == '.json' for row in selected.values()))
        self.assertEqual(result['status'], 'CF_GUARDED_REFERENCE_TYPING_RECONCILED')
        self.assertTrue(result['metadata_typing_receipt_status'].endswith('PENDING_FULL_GATE'))
        self.assertFalse(result['independent_full388_preflight_passed_here'])
        self.assertEqual(result['exact_auxiliary_guarded_reference_evidence_per_fold'], 18)
        self.assertEqual(result['role_scope'],
            'original_CF_producer_guard_roles_not_claim_notebooks_nonexecutable')

    def test_unsealed_plan_receipt_rejected_before_resolution(self):
        self.formal['cf_guarded_reference_typing_receipt']['sha256'] = '1' * 64
        self.resolved.clear()
        with self.assertRaisesRegex(ValueError, 'exact_sealed_metadata_descriptor'):
            self.run_contract()
        self.assertEqual(self.resolved, [])

    def test_wrong_metadata_base_rejected(self):
        self.base = copy.deepcopy(self.base)
        self.base['sha256'] = '1' * 64
        with self.assertRaisesRegex(ValueError, 'bridge_exact_metadata_base'):
            self.run_contract()

    def test_typing_cannot_claim_full_gate(self):
        self.mutate_read(lambda d, p: p == self.receipt_path,
            lambda d: d.update(independent_full388_preflight_passed_here=True))
        with self.assertRaisesRegex(ValueError, 'require_independent_full_gate'):
            self.run_contract()

    def test_original_context_mutation_rejected(self):
        self.mutate_read(lambda d, p: 'stage5_cf_guarded_reference_typing_recovery' in d,
            lambda d: d.update(source_registry={}))
        with self.assertRaisesRegex(ValueError, 'cannot_modify_original_context'):
            self.run_contract()

    def test_deleted_raw_parent_rejected(self):
        def mutation(d):
            d['cf_type_corrections'][0]['corrected_spec']['inputs'].pop(0)
        self.mutate_read(lambda d, p: p == self.receipt_path, mutation)
        with self.assertRaisesRegex(ValueError, 'only_exact_18_reference_roles'):
            self.run_contract()

    def test_changed_original_guard_map_rejected(self):
        def mutation(d):
            d['cf_type_corrections'][0]['original_guarded_source_pins']['LICENSE'] = '1' * 64
        self.mutate_read(lambda d, p: p == self.receipt_path, mutation)
        with self.assertRaisesRegex(ValueError, 'all_original_155_guarded_source_SHA'):
            self.run_contract()

    def test_diagnostic_edge_role_cannot_be_pretyped(self):
        def mutation(d):
            d['invalid_code_parent_edges'][0]['edge']['category'] = 'evidence'
        self.mutate_read(lambda d, p: 'invalid_code_parent_edges' in d, mutation)
        with self.assertRaisesRegex(ValueError, 'diagnostic_edge_must_bind'):
            self.run_contract()


if __name__ == '__main__':
    unittest.main()
