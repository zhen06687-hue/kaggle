"""Synthetic-only runtime recipe gating, exact allowlists and path relocation."""
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import make_runtime_recipe as recipe


def work_root():
    p=Path(__file__).resolve().parents[4]/"work"/"runtime_recipe_synthetic_tests";p.mkdir(parents=True,exist_ok=True);return p


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(value,dict) or isinstance(value,list):recipe.write_json(path,value)
    else:path.write_text(value,encoding="utf-8")
    return path


class RuntimeRecipeTests(unittest.TestCase):
    def fixture(self,root):
        own=root/"own";original=Path(__file__).resolve().parents[1]
        for name in recipe.CORE_SOURCES:
            (own/"src").mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original/"src"/name,own/"src"/name)
        directories={}
        for name,files,manifest_name,status in (("candidate",recipe.CANDIDATE_FILES,"candidate_assets_manifest.json","complete"),
            ("virtual",recipe.VIRTUAL_FILES,"virtual_assets_manifest.json","complete_capped"),("library",recipe.LIBRARY_FILES,"manifest.json","READY"),
            ("massbank",recipe.MASSBANK_FILES,"manifest.json","READY"),("ranker",recipe.RANKER_FILES,"ranker_manifest.json","READY")):
            directory=root/name;directory.mkdir();directories[name]=directory
            for file in files:put(directory/file,"SYNTHETIC FIXTURE ONLY "+file)
            put(directory/manifest_name,{"status":status,"files":{file:{"sha256":recipe.digest(directory/file)} for file in files}})
        ids=put(root/"negphys/training_ids.json",["A"*14]);checkpoint=put(root/"negphys/selected.pt","SYNTHETIC OWN STATE FIXTURE")
        neg_report=put(root/"negphys/report.json",{"status":"complete","model_source_sha256":recipe.digest(own/"src/negphys.py"),
            "training_identity_manifest":{"sha256":recipe.digest(ids)},"selected_checkpoints":[{"file":checkpoint.name,"sha256":recipe.digest(checkpoint)}]})
        stage5=root/"stage5_project";stage_source=root/"stage5_source"
        frozen=put(stage_source/"src/models/frozen_example.py","# synthetic frozen source\n")
        verified=[];folds=[]
        for fold in range(5):
            prefix=stage5/f"stage5/models/fold_{fold}/retriever"
            weight=put(prefix/"retriever_weights.pt",f"SYNTHETIC OWN FOLD {fold}")
            report=put(prefix/"training_report.json",{"synthetic_fold":fold})
            verified.append({"path":report.relative_to(stage5).as_posix(),"sha256":recipe.digest(report)})
            folds.append({"fold":fold,"status":"GREEN","child_checkpoint_sha256":recipe.digest(weight)})
        reuse=put(root/"reuse.json",{"status":"GREEN","green":True,"folds":folds,"verified_files":verified})
        put(own/"src/ablate_stage5.py",f"REUSE_SHA={recipe.digest(reuse)!r}\nSOURCES={{'src/models/frozen_example.py':{recipe.digest(frozen)!r}}}\n")
        ablation=put(root/"ablation.json",{"synthetic":True});gain=put(root/"gain.json",{"identity_disjoint":True,
            "channel_delta_mrr":{"cosine":.01},"ablation_report":{"path":str(ablation),"sha256":recipe.digest(ablation)}})
        fold_map=put(root/"cv_truth_map.json",{"A"*14:0})
        forward=root/"official_forward";author=forward/"original_author";ports=forward/"own_ports"
        readme=put(forward/"authorREADME.md","SYNTHETIC author original release description")
        license=put(author/"LICENSE","SYNTHETIC MIT fixture")
        author_source=put(author/"src/ms_pred/model.py","# synthetic author source\n")
        own_port=put(ports/"src/models/wrapper.py","# synthetic own tensor port\n")
        spectral=put(root/"original_spectral_library.py","# synthetic own spectral source\n")
        models={}
        model_files=[]
        for name in ("iceberg","glacier"):
            archive=put(forward/f"models/{name}/author-release.zip","SYNTHETIC AUTHOR ARCHIVE")
            roles=("gen","inten") if name=="iceberg" else ("joint",)
            paths={role:str(put(forward/f"models/{name}/{role}.ckpt","SYNTHETIC AUTHOR CHECKPOINT")) for role in roles}
            models[name]={"archive":str(archive),"checkpoints":paths}
            model_files.extend([archive]+[Path(p) for p in paths.values()])
        forward_report={"schema":"synthetic-forward-gate","status":"GREEN","root":str(forward),"source_root":str(author),
            "own_source_root":str(ports),"author_readme":str(readme),"spectral_source":str(spectral),"models":models,
            "verified_files":[{"path":str(p),"sha256":recipe.digest(p)} for p in [readme,license,author_source,own_port,spectral]+model_files]}
        gate=put(root/"forward_gate.json",forward_report)
        p,binding_function=recipe.effective_runtime(own/"src/clean_pipeline.py",{"calibration_status":"tuning_frozen"})
        config={"pipeline":asdict(p),"candidate_dir":str(directories['candidate']),"virtual_dir":str(directories['virtual']),
            "library_dir":str(directories['library']),"massbank_dir":str(directories['massbank']),"ranker_dir":str(directories['ranker']),
            "negphys":{"checkpoints":[{"path":str(checkpoint),"sha256":recipe.digest(checkpoint)}],"training_identities":{"path":str(ids),"sha256":recipe.digest(ids)}},
            "stage5":{"constructor":{"root":str(stage5),"source_root":str(stage_source),"reuse_report":str(reuse)},"selected_channels":["cosine"],
                "gain_receipt":{"path":str(gain),"sha256":recipe.digest(gain)},"fold_map":{"path":str(fold_map),"sha256":recipe.digest(fold_map)},
                "fold_training_identities":{},"production_folds":list(range(5))},
            "forward":{"root":str(forward),"own_source_root":str(ports),"gate_report":str(gate),"expected_gate_sha256":recipe.digest(gate)},
            "calibration_receipt":{}}
        manifests={name:{"sha256":recipe.digest(directories[directory]/file),"status":status} for name,directory,file,status in
            [("base","candidate","candidate_assets_manifest.json","complete"),("virtual","virtual","virtual_assets_manifest.json","complete_capped")]}
        fake=SimpleNamespace(config=p,rankers=SimpleNamespace(root=directories['ranker']),
            negphys=SimpleNamespace(model_sha256=hashlib.sha256(recipe.digest(checkpoint).encode()).hexdigest()),
            forward=SimpleNamespace(scorer=SimpleNamespace(adapter_sha256=recipe.digest(own/"src/forward_clean.py"))),
            stage5=SimpleNamespace(selected=["cosine"],scorer=SimpleNamespace(proofs={r['fold']:r for r in folds})),
            candidates=SimpleNamespace(manifests=manifests),library=SimpleNamespace(libraries={"official":SimpleNamespace(root=directories['library']),"massbank":SimpleNamespace(root=directories['massbank'])}))
        calibration=put(root/"calibration.json",{"status":"tuning_frozen","producer_sha256":recipe.digest(own/"src/clean_pipeline.py"),"weights":p.weights,
            "gates":{"fuse_keep1":p.fuse_keep1_threshold,"swap_cap":p.swap_cap,"swap_min_margin":p.swap_min_margin},"model_bindings":binding_function(fake)})
        config['calibration_receipt']={"path":str(calibration),"sha256":recipe.digest(calibration)}
        config_path=put(root/"pipeline.json",config)
        smoke=put(root/"smoke.json",{"status":"READY","real_molecules_processed":30,"config":asdict(p),"assertions":{str(i):True for i in range(10)}})
        evidence=put(root/"acceptance.json",{"status":"READY","preflight_count":30,"report_sha256":recipe.digest(smoke),"config_sha256":recipe.digest(config_path),
            "runtime_source_sha256":{name:recipe.digest(own/"src"/name) for name in recipe.CORE_SOURCES},
            "network_filter_proven":True,"cuda_peak_bytes":1000,"ram_peak_bytes":2000,"t4_400_extrapolated_hours":1.})
        args=SimpleNamespace(project=root,source_root=own,config=config_path,config_sha256=recipe.digest(config_path),smoke_report=smoke,smoke_sha256=recipe.digest(smoke),
            runtime_evidence=evidence,runtime_evidence_sha256=recipe.digest(evidence),negphys_training_report=neg_report,negphys_training_report_sha256=recipe.digest(neg_report),
            output_dir=root/"new_recipe",dataset_id="owner/own-clean-runtime",include_cv_proofs=False)
        put(root/"unselected_unknown.pt","MUST NEVER ENTER ALLOWLIST")
        return args,forward_report

    def execute(self,args,forward):
        with redirect_stdout(io.StringIO()):return recipe.generate(args,_forward_verifier=lambda *a,**kw:forward)

    def repin(self,args):
        args.config_sha256=recipe.digest(args.config)
        doc=recipe.read_json(args.runtime_evidence);doc['config_sha256']=args.config_sha256
        recipe.write_json(args.runtime_evidence,doc);args.runtime_evidence_sha256=recipe.digest(args.runtime_evidence)

    def test_complete_allowlist_rebinds_only_paths_and_keeps_immutable_manifests(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args,forward=self.fixture(root);calibration=recipe.read_json(args.config)['calibration_receipt']
            result=self.execute(args,forward);self.assertEqual(result['status'],'READY_FOR_EXPLICIT_PACKING_ONLY')
            spec=recipe.read_json(args.output_dir/'runtime_recipe.json');members={r['member'] for r in spec['files']}
            self.assertNotIn('unselected_unknown.pt',members)
            self.assertEqual(sum(name.endswith('retriever_weights.pt') for name in members),5)
            self.assertEqual(sum(name.startswith('negphys/selected_') for name in members),1)
            self.assertIn('rankers/oof_predictions.parquet',members)
            self.assertNotIn('cv_truth_map.json',members)
            pipeline=recipe.read_json(args.output_dir/'pipeline.json');recipe.no_local_paths(pipeline)
            self.assertEqual(pipeline['stage5']['fold_training_identities'],{})
            self.assertEqual(recipe.read_json(args.output_dir/'production_fold_map.json'),{})
            frozen=next(r for r in spec['files'] if r['member']=='provenance/fusion_calibration.json')
            self.assertEqual(frozen['sha256'],calibration['sha256'])
            self.assertIn('source/repo-r8/casmi26/src/retrieval/spectral_library.py',members)
            recipe.validate_smoke(root,spec)


    def test_optional_virtual_holdout_receipt_is_rebound_without_rewriting(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args,forward=self.fixture(root)
            holdout=put(root/"virtual_fit_holdout.json",["A"*14,"B"*14])
            config=recipe.read_json(args.config)
            config["virtual_holdout_receipt"]={"path":str(holdout),"sha256":recipe.digest(holdout)}
            recipe.write_json(args.config,config);self.repin(args)
            self.execute(args,forward)
            relocated=recipe.read_json(args.output_dir/"pipeline.json")["virtual_holdout_receipt"]
            self.assertEqual(relocated["path"],"@BUNDLE@/provenance/virtual_fit_holdout.json")
            self.assertEqual(relocated["sha256"],recipe.digest(holdout))

    def test_failed_or_unbound_offline_acceptance_creates_no_recipe(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args,forward=self.fixture(Path(temp));doc=recipe.read_json(args.runtime_evidence);doc['network_filter_proven']=False
            recipe.write_json(args.runtime_evidence,doc);args.runtime_evidence_sha256=recipe.digest(args.runtime_evidence)
            with self.assertRaisesRegex(ValueError,'network filter'):self.execute(args,forward)
            self.assertFalse(args.output_dir.exists())
            doc['network_filter_proven']=True;doc['config_sha256']='0'*64
            recipe.write_json(args.runtime_evidence,doc);args.runtime_evidence_sha256=recipe.digest(args.runtime_evidence)
            with self.assertRaisesRegex(ValueError,'bound'):self.execute(args,forward)

    def test_nonselected_negphys_and_nonproduction_candidate_rejected(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args,forward=self.fixture(Path(temp));config=recipe.read_json(args.config)
            config['negphys']['checkpoints'].append(config['negphys']['checkpoints'][0]);recipe.write_json(args.config,config);self.repin(args)
            with self.assertRaisesRegex(ValueError,'selected original NegPhys'):self.execute(args,forward)

    def test_tampered_asset_and_changed_calibration_binding_rejected(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args,forward=self.fixture(root)
            put(root/'candidate/clean_pubchem_tier.parquet','tampered')
            with self.assertRaisesRegex(ValueError,'file hash differs'):self.execute(args,forward)
            self.assertFalse((args.output_dir/'runtime_recipe.json').exists())
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);args,forward=self.fixture(root);path=root/'candidate/candidate_assets_manifest.json'
            doc=recipe.read_json(path);doc['changed_receipt']=True;recipe.write_json(path,doc)
            with self.assertRaisesRegex(ValueError,'tuning-frozen fusion binding'):self.execute(args,forward)


    def test_post_acceptance_runtime_source_change_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            args,forward=self.fixture(Path(temp))
            path=args.source_root/"src/ablate_stage5.py"
            path.write_text(path.read_text()+"# post acceptance change\n")
            with self.assertRaisesRegex(ValueError,"runtime source changed"):
                self.execute(args,forward)
            self.assertFalse(args.output_dir.exists())

    def test_no_absolute_or_traversal_paths_survive(self):
        for value in ({'path':'/root/autodl-tmp/legacy'},{'path':r'C:\legacy\asset'},{'path':'@BUNDLE@/../secret'}):
            with self.assertRaises(ValueError):recipe.no_local_paths(value)
        recipe.no_local_paths({'path':'@BUNDLE@/candidate/assets.parquet','device':'cuda:0'})


    def test_only_exact_optional_linsatnet_wheel_with_mit_and_universal_metadata(self):
        self.assertIsNone(recipe.linsatnet_wheel(None,None))
        with self.assertRaisesRegex(ValueError,'together'):recipe.linsatnet_wheel(None,'0'*64)
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            path=Path(temp)/recipe.LINSATNET_FILENAME
            with zipfile.ZipFile(path,'w') as archive:
                prefix='LinSATNet-0.1.3.dist-info/'
                archive.writestr(prefix+'METADATA','Metadata-Version: 2.1\nName: LinSATNet\nVersion: 0.1.3\nLicense: MIT\nHome-page: https://github.com/Thinklab-SJTU/LinSATNet\n')
                archive.writestr(prefix+'WHEEL','Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
                archive.writestr(prefix+'LICENSE','MIT License\nPermission is hereby granted, free of charge, synthetic fixture only.\n')
            with self.assertRaisesRegex(ValueError,'exact original'):recipe.linsatnet_wheel(path,recipe.digest(path))
            # Only the synthetic fixture pin is replaced; production code fixes the public PyPI digest.
            with mock.patch.object(recipe,'LINSATNET_SHA256',recipe.digest(path)):
                result=recipe.linsatnet_wheel(path,recipe.digest(path))
                self.assertEqual(result['license_id'],'MIT');self.assertTrue(result['pure_python_universal'])
                with zipfile.ZipFile(path,'a') as archive:archive.writestr('evil.pth','do not allow unpinned bytes')
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):recipe.linsatnet_wheel(path,result['sha256'])

    def test_allowlist_rejects_external_paths_and_duplicate_members(self):
        with tempfile.TemporaryDirectory(dir=work_root()) as temp:
            root=Path(temp);p=put(root/'local.txt','local');allow=recipe.Allowlist(root,root/'out')
            allow.add(p,'data/local.txt',evidence='synthetic fixture')
            with self.assertRaisesRegex(ValueError,'duplicate'):allow.add(p,'data/local.txt',evidence='synthetic fixture')
            with self.assertRaisesRegex(ValueError,'outside'):allow.source(root.parent/'not_in_project.txt')


if __name__=='__main__':unittest.main()
