"""Exercise the full sealing chain on synthetic bytes; never contact Kaggle."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seal_clean_release as seal
import make_runtime_recipe as recipe
import pack_runtime_assets as packer
import make_kaggle_notebook as notebook
import audit_runtime_inputs as auditor
import test_make_runtime_recipe as fixtures
from test_make_runtime_recipe import put,work_root


class SealTests(unittest.TestCase):
    def fixture(self,root):
        recipe_args,forward=fixtures.RuntimeRecipeTests().fixture(root)
        source=recipe_args.source_root
        original=Path(__file__).resolve().parents[1]
        (source/'scripts').mkdir()
        for name in seal.STEPS:shutil.copyfile(original/'scripts'/name,source/'scripts'/name)
        validation=root/'validation_v1'
        config=put(validation/'tuned/frozen_config.json',recipe.read_json(recipe_args.config))
        smoke=put(validation/'offline30/run_summary.json',recipe.read_json(recipe_args.smoke_report))
        evidence_doc=recipe.read_json(recipe_args.runtime_evidence)
        evidence_doc.update(config_sha256=recipe.digest(config),report_sha256=recipe.digest(smoke))
        evidence=put(validation/'offline30_evidence.json',evidence_doc)
        baseline=put(root/'baseline.json',{'ref':'owner/original-baseline','inputs':{'dataset':['owner/old-private-input'],'kernel':[]}})
        args=SimpleNamespace(project=root,source_root=source,validation_dir=validation,
            config_sha256=recipe.digest(config),smoke_sha256=recipe.digest(smoke),runtime_evidence_sha256=recipe.digest(evidence),
            negphys_training_report=recipe_args.negphys_training_report,negphys_training_report_sha256=recipe_args.negphys_training_report_sha256,
            baseline_metadata=baseline,baseline_metadata_sha256=recipe.digest(baseline),dataset_id='owner/own-clean-runtime',
            notebook_id='owner/own-clean-rebuild',output_dir=root/'sealed_release',linsatnet_wheel=None,linsatnet_wheel_sha256=None)
        return args,forward

    def runner(self,forward,seen,fail=None):
        def execute(command,check):
            self.assertTrue(check);name=Path(command[1]).name;seen.append(name)
            if name==fail:raise subprocess.CalledProcessError(2,command)
            values={command[i][2:].replace('-','_'):command[i+1] for i in range(2,len(command),2)}
            if name=='make_runtime_recipe.py':
                values['include_cv_proofs']=False
                recipe.generate(SimpleNamespace(**values),_forward_verifier=lambda *a,**kw:forward)
            elif name=='pack_runtime_assets.py':
                with mock.patch.object(packer.shutil,'disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
                    packer.package(Path(values['project']),Path(values['spec']),Path(values['output']))
            elif name=='make_kaggle_notebook.py':
                notebook.write_notebook(Path(values['output']),values['notebook'],values['dataset'],values['archive_sha'],values['manifest_sha'])
            elif name=='audit_runtime_inputs.py':
                result=auditor.audit(Path(values['project']),Path(values['baseline_metadata']),Path(values['recipe']),Path(values['notebook']))
                put(Path(values['output']),result)
                if result['status']!='PASS':raise RuntimeError('synthetic runtime input audit failed: '+str(result['matches']))
            else:self.fail('unexpected child command: '+name)
        return execute

    def test_real_existing_gate_functions_seal_only_synthetic_fixture(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args,forward=self.fixture(root);seen=[]
            config=args.validation_dir/'tuned/frozen_config.json';before=config.read_bytes()
            with redirect_stdout(io.StringIO()):result=seal.orchestrate(args,_runner=self.runner(forward,seen))
            self.assertEqual(seen,list(seal.STEPS));self.assertTrue(result['all_gates_passed'])
            self.assertFalse(result['uploaded']);self.assertFalse(result['kaggle_mutated']);self.assertFalse(result['shutdown_requested'])
            self.assertEqual(before,config.read_bytes())
            receipt=args.output_dir/'transfer_receipts/release_receipt.json'
            self.assertTrue(receipt.exists());self.assertLess(receipt.stat().st_size,25000)
            self.assertEqual(result['archive']['sha256'],recipe.digest(args.output_dir/'dataset/casmi26_clean_runtime.tar'))
            self.assertEqual(recipe.read_json(args.output_dir/'runtime_input_audit.json')['status'],'PASS')

    def test_failed_preflight_does_not_create_staging(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args,forward=self.fixture(Path(temp));args.config_sha256='0'*64;seen=[]
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                seal.orchestrate(args,_runner=self.runner(forward,seen))
            self.assertFalse(args.output_dir.exists());self.assertEqual(seen,[])

    def test_failed_late_gate_emits_no_final_release_receipt(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args,forward=self.fixture(Path(temp));seen=[]
            with redirect_stdout(io.StringIO()),self.assertRaises(subprocess.CalledProcessError):
                seal.orchestrate(args,_runner=self.runner(forward,seen,fail='audit_runtime_inputs.py'))
            self.assertEqual(seen,list(seal.STEPS))
            self.assertTrue((args.output_dir/'dataset/casmi26_clean_runtime.tar').exists())
            self.assertFalse((args.output_dir/'transfer_receipts/release_receipt.json').exists())

    def test_existing_slug_and_old_mount_fail_before_packaging(self):
        baseline={'ref':'owner/original-clean-rebuild','inputs':{'dataset':['owner/existing-clean-runtime']}}
        with self.assertRaisesRegex(ValueError,'notebook'):seal.validate_ids('owner/new-clean-runtime','owner/original-clean-rebuild',baseline)
        with self.assertRaisesRegex(ValueError,'existing baseline'):seal.validate_ids('owner/existing-clean-runtime','owner/new-clean-rebuild',baseline)
        with self.assertRaisesRegex(ValueError,'owners differ'):seal.validate_ids('another/new-clean-runtime','owner/new-clean-rebuild',baseline)


if __name__=='__main__':unittest.main()
