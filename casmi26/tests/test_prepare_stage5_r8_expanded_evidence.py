"""Small local fixtures, not actual CUDA/CV/remote evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('expanded_evidence', HERE.parent / 'scripts/prepare_stage5_r8_expanded_evidence.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / 'source' / 'casmi26'
        self.project.mkdir(parents=True)
        self.pins = dict(m.PINS)
        self.core = {}
        old = {}
        for i, name in enumerate(m.FIXED_CORE):
            p = self.project / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('# core fixture %s\n' % i)
            self.core[name] = m.sha(p)
            old['casmi26/' + name] = {'sha256': m.sha(p), 'bytes': p.stat().st_size}
        parent = self.root / 'old_wrapper.py'
        parent.write_text('# old numerical wrapper fixture\n')
        self.pins['old_wrapper'] = m.sha(parent)
        p = self.project / m.WRAPPER[len('casmi26/'):]
        p.write_text('# new guarded wrapper fixture\n')
        self.pins['new_wrapper'] = m.sha(p)
        old[m.WRAPPER] = {'sha256': self.pins['old_wrapper'], 'bytes': parent.stat().st_size}
        for i in range(338):
            name = 'casmi26/fixtures/member_%03d.py' % i
            p = self.project / name[len('casmi26/'):]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('# member %s\n' % i)
            old[name] = {'sha256': m.sha(p), 'bytes': p.stat().st_size}
        self.assertEqual(len(old), 345)
        new = copy.deepcopy(old)
        new[m.WRAPPER] = {'sha256': self.pins['new_wrapper'], 'bytes': (self.project / m.WRAPPER[8:]).stat().st_size}
        snapshot = self.project / m.SNAPSHOT[8:]
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(parent.read_bytes())
        pc = self.project / m.PROBE_CODE[8:]
        pc.parent.mkdir(parents=True)
        pc.write_text('# actual probe code fixture\n')
        self.pins['probe_code'] = m.sha(pc)
        for name in (m.SNAPSHOT, m.PROBE_CODE):
            p = self.project / name[8:]
            new[name] = {'sha256': m.sha(p), 'bytes': p.stat().st_size}
        self.old = self.put_json('r7.json', old)
        self.new = self.put_json('r8.json', new)
        self.pins['r7_inventory'], self.pins['r8_inventory'] = m.sha(self.old), m.sha(self.new)
        self.generator = self.root / 'compat_generator.py'
        self.generator.write_text('# standalone compatibility producer fixture\n')
        self.pins['compat_generator'] = m.sha(self.generator)
        original = {'format': 'stage5-compliance-evidence-assets-v1', 'assets': [],
                    'original_disclosure': {'claims': 'unchanged historical evidence'}}
        for i in range(21):
            p = self.root / ('evidence_%s.txt' % i)
            p.write_text('fixture evidence %s\n' % i)
            name = 'provenance/COMPLIANCE_AUDIT.md' if i == 0 else 'proofs/original_%s.txt' % i
            original['assets'].append({'path': name, 'source': str(p), 'sha256': m.sha(p),
                'size_bytes': p.stat().st_size, 'role': 'proof', 'original_extra': i})
        self.pins['compliance'] = original['assets'][0]['sha256']
        self.original = self.put_json('original21.json', original)
        self.pins['original_fragment'] = m.sha(self.original)
        self.base_doc = {'source_registry': {'massspecgym': {'sha256': self.pins['public_fixture'], 'untouched': True}},
            'inventories': [{'existing': {'unchanged': True}}], 'producers': [{'old': 'not relabelled'}],
            'scientific_disclosures': ['a', 'b', 'c'], 'other': {'immutable': [1, 2]}}
        self.base = self.put_json('context.json', self.base_doc)
        self.probe_doc = {
            'format': 'casmi26-stage5-forward-root-admissibility-probe-v1',
            'status': 'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED',
            'actual_cuda': True, 'torch_snapshot_preserved': True, 'source_delta_scope_validated': True,
            'old_wrapper_sha256': self.pins['old_wrapper'], 'new_wrapper_sha256': self.pins['new_wrapper'],
            'probe_source_sha256': self.pins['probe_code'], 'rdkit_version': '2026.03.3',
            'real_forward_channels': ['iceberg', 'glacier'], 'unchanged_source_files': self.core,
            'checkpoint_sha256': dict(m.WEIGHTS),
            'source_commit': 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6',
            'source_tree_sha256': '9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7',
            'source_license_sha256': '611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
            'source_delta': {'existing_module_AST_identical_after_removing_only_guard_additions': True},
            'model_fingerprints': {'old': {'iceberg': '1' * 64, 'glacier': '2' * 64},
                                   'new': {'iceberg': '1' * 64, 'glacier': '2' * 64}},
            'valid_cuda_comparison': {'channel': 'iceberg', 'requests': 6, 'all_close': True,
                'raw_smiles_unchanged': True, 'numeric_cache_used': False,
                'max_abs_mz_difference': 0.0, 'max_abs_intensity_difference': 1e-7},
            'unsupported_root': {'source': 'public_MSG4M_not_CASMI', 'public_source_sha256': self.pins['public_fixture'],
                'public_source_line': 46779, 'raw_atoms': 16, 'author_root_atoms': 0,
                'old_backend_failed_as_expected': True, 'new_iceberg_available': False,
                'new_glacier_available': True, 'new_reason': 'iceberg_empty_author_root'},
            'new_glacier_real_valid_requests': 6,
            'backend_error_boundary': {'explicitly_injected_after_numerical_probe': True,
                'valid_request_error_propagated_unchanged': True,
                'injected_error_is_a_boundary_test_not_a_model_failure': True, 'numeric_inference_error_suppressed': False},
            'full_CV_or_400_or_Kaggle_completed': False, 'old_contexts_recomputed_or_relabelled_here': False}
        self.probe = self.put_json('probe.json', self.probe_doc)
        self.pins['probe'] = m.sha(self.probe)
        self.exit_doc = {'status': 'SUCCEEDED', 'exit_code': 0, 'child_returncode': 0,
            'running': False, 'smoke_only': True, 'scientific_completion_verified': False}
        self.exit = self.put_json('probe.exit.json', self.exit_doc)
        self.pins['probe_exit'] = m.sha(self.exit)
        self.compat_doc = {'format': 'stage5-r8-wrapper-compatibility-actual-v1',
            'old_wrapper_sha256': self.pins['old_wrapper'], 'new_wrapper_sha256': self.pins['new_wrapper'],
            'source_r7_inventory_sha256': self.pins['r7_inventory'], 'source_r8_inventory_sha256': self.pins['r8_inventory'],
            'actual_probe_completed': True, 'supported_numeric_path_unchanged': True,
            'empty_author_root_is_unavailable': True, 'genuine_backend_errors_propagate': True,
            'binding_omits_wrapper_sha256_disclosed': True, 'old_contexts_executed_under_new_wrapper': False,
            'scope': {'training_or_indices_rebuilt': False, 'full_CV_or_native400_or_Kaggle_success_claimed': False,
                'supported_numeric_claim': 'finite', 'error_boundary': 'injected', 'unavailable_case': 'public', 'old_contexts': 'historical'},
            'unchanged_source_files': self.core, 'checkpoint_sha256': dict(m.WEIGHTS),
            'actual_probe': m.artifact(self.probe), 'actual_probe_job_exit': m.artifact(self.exit),
            'actual_probe_source': m.artifact(pc), 'compatibility_generator': m.artifact(self.generator)}
        self.compat = self.put_json('compat.json', self.compat_doc)
        self.pins['compatibility'] = m.sha(self.compat)
        self.args = SimpleNamespace(original_fragment=self.original, base_context=self.base,
            compatibility=self.compat, probe=self.probe, probe_exit=self.exit,
            r7_inventory=self.old, r8_inventory=self.new, r8_source=self.project,
            compat_generator=self.generator, output_fragment=self.root/'newfragment.json',
            output_context=self.root/'newcontext.json', output_code_inventory=self.root/'new-code-inventory.json')
        self.patch_pins = patch.object(m, 'PINS', self.pins)
        self.patch_core = patch.object(m, 'FIXED_CORE', self.core)
        self.patch_pins.start(); self.patch_core.start()
        self.addCleanup(self.patch_pins.stop); self.addCleanup(self.patch_core.stop)

    def put_json(self, name, document):
        p = self.root / name
        p.write_bytes(m.json_bytes(document))
        return p

    def mutate(self, kind, doc):
        path = getattr(self, kind)
        path.write_bytes(m.json_bytes(doc))
        self.pins[{'compat': 'compatibility', 'probe': 'probe', 'exit': 'probe_exit', 'new': 'r8_inventory'}[kind]] = m.sha(path)

    def test_actual_input_fixture_preserves_original_prefix_and_26_rows(self):
        before = {p: p.read_bytes() for p in (self.original, self.base, self.old, self.new, self.compat, self.probe)}
        f, c, inv, receipt = m.prepare(self.args)
        self.assertEqual(len(f['assets']), 26)
        self.assertEqual(f['assets'][:21], m.read(self.original)['assets'])
        self.assertEqual(c['producers'], self.base_doc['producers'])
        self.assertEqual(c['inventories'][:-1], self.base_doc['inventories'])
        self.assertEqual(c['source_registry'], self.base_doc['source_registry'])
        self.assertEqual(f['stage5_r8_recovery'], c['stage5_r8_recovery'])
        self.assertEqual(inv['members'][0]['sha256'], self.pins['compat_generator'])
        self.assertFalse(receipt['full_CV_or_native400_or_Kaggle_success_claimed'])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertFalse(self.args.output_context.exists())

    def test_unknown_original_asset_bytes_block(self):
        Path(m.read(self.original)['assets'][5]['source']).write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'SHA_mismatch'): m.prepare(self.args)

    def test_unrelated_R8_code_change_blocks_even_with_rehashed_inventory(self):
        d=m.read(self.new);d['casmi26/fixtures/member_000.py']['sha256']='3'*64
        self.mutate('new',d)
        with self.assertRaisesRegex(ValueError, 'unrelated_R7_member_changed'): m.prepare(self.args)

    def test_actual_R8_file_tamper_blocks(self):
        (self.project/'fixtures/member_100.py').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'SHA_mismatch'): m.prepare(self.args)

    def test_scope_string_or_scientific_success_claim_blocks(self):
        for scope in ('finite', {**self.compat_doc['scope'], 'full_CV_or_native400_or_Kaggle_success_claimed': True}):
            d=copy.deepcopy(self.compat_doc);d['scope']=scope;self.mutate('compat',d)
            with self.assertRaisesRegex(ValueError,'scope_dict'): m.prepare(self.args)

    def test_real_probe_required_not_failed_or_cached(self):
        for field, value in (('status','FAILED'),('full_CV_or_400_or_Kaggle_completed',True)):
            d=copy.deepcopy(self.probe_doc);d[field]=value;self.mutate('probe',d)
            with self.assertRaises(ValueError): m.prepare(self.args)

    def test_probe_exit_must_be_actual_zero(self):
        d=copy.deepcopy(self.exit_doc);d['child_returncode']=1;self.mutate('exit',d)
        with self.assertRaisesRegex(ValueError,'job_success_required'): m.prepare(self.args)

    def test_compat_generator_exact_actual_path_and_sha_required(self):
        d=copy.deepcopy(self.compat_doc);d['compatibility_generator']['path']=str(self.root/'wrong.py');self.mutate('compat',d)
        with self.assertRaisesRegex(ValueError,'input_path_or_SHA'): m.prepare(self.args)

    def test_public_fixture_must_already_be_reviewed(self):
        d=copy.deepcopy(self.base_doc);d['source_registry']={};self.base.write_bytes(m.json_bytes(d))
        with self.assertRaisesRegex(ValueError,'reviewed_public_MSG4M'): m.prepare(self.args)

    def test_no_duplicate_R8_registration_and_producers_have_data_plus_code(self):
        f,c,_,_=m.prepare(self.args)
        self.assertEqual(len(c['inventories']),len(self.base_doc['inventories'])+1)
        self.assertEqual(c['producers'],self.base_doc['producers'])
        for d in f['stage5_r8_recovery']['proof_producers'].values():
            self.assertLessEqual({'data','code'}, {x['category'] for x in d['inputs']})
        d=copy.deepcopy(self.base_doc);d['stage5_r8_recovery']={};self.base.write_bytes(m.json_bytes(d))
        with self.assertRaisesRegex(ValueError,'existing_R8'): m.prepare(self.args)

    def test_already_registered_actual_generator_code_reuses_prior_origin(self):
        existing=self.put_json('existing-code.json',{'members':[{'path':'operator/actual_compat.py',
            'sha256':self.pins['compat_generator']}]})
        d=copy.deepcopy(self.base_doc)
        d['inventories'].append({'artifact':m.artifact(existing),'author':'project_authored',
            'member_sha_pattern':'/members/*/sha256','path_field':'path'})
        self.base.write_bytes(m.json_bytes(d))
        _,c,_,receipt=m.prepare(self.args)
        self.assertEqual(c['inventories'],d['inventories'])
        self.assertFalse(receipt['compatibility_generator_inventory_appended'])
        self.assertEqual(receipt['compatibility_generator_prior_registered_members'][0]['member_path'],'operator/actual_compat.py')
        existing.write_text('tampered')
        with self.assertRaisesRegex(ValueError,'SHA_mismatch'):m.prepare(self.args)

    def test_actual_write_outputs_fresh_and_never_overwrites(self):
        argv=[]
        for key,value in vars(self.args).items():argv += ['--'+key.replace('_','-'),str(value)]
        with patch('builtins.print'):self.assertEqual(m.main(argv),0)
        self.assertTrue(self.args.output_code_inventory.exists())
        self.assertEqual(m.read(self.args.output_context)['inventories'][-1]['artifact']['sha256'],m.sha(self.args.output_code_inventory))
        with self.assertRaisesRegex(ValueError,'distinct_fresh'):m.main(argv)

    def test_duplicate_JSON_keys_and_unsafe_paths_block(self):
        p=self.root/'duplicate.json';p.write_text('{"a":1,"a":2}')
        with self.assertRaisesRegex(ValueError,'duplicate_JSON'):m.read(p)
        for value in ('../escape','/absolute','bad\\name'):
            with self.assertRaises(ValueError):m.safe(value)


class RecordedActualMetadataContractTests(unittest.TestCase):
    def test_real_small_return_contract_accepts_dict_scope_without_relabelling(self):
        actual = __import__('os').getenv('CASMI26_R8_ACTUAL_SMALL_RETURN_ROOT')
        if not actual:self.skipTest('opt-in actual small receipts were not provided')
        root=Path(actual)
        probe = root/'r8_gpu_probe_actual_return_r1/stage5/preflight/forward-root-guard-probe-v1/actual.json'
        compat = root/'r8_compat_adoption_prepare_actual_return_r1/stage5/provenance/r8-wrapper-recovery/compatibility_actual.json'
        exit_record = root/'r8_gpu_probe_actual_return_r1/stage5/runtime/jobs/stage5-r8-root-guard-gpu-probe-v1.exit.json'
        if not all(p.is_file() for p in (probe,compat,exit_record)):
            self.skipTest('actual small return is not supplied in this local test workspace')
        m.artifact(probe,m.PINS['probe']);m.artifact(compat,m.PINS['compatibility']);m.artifact(exit_record,m.PINS['probe_exit'])
        m.validate_probe(m.read(probe),m.read(compat),m.read(exit_record))


if __name__ == '__main__':unittest.main()
