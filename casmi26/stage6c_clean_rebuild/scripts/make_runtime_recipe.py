"""Create an exact private runtime allowlist only after the real offline30 gate.

Reads JSON/source and streams file hashes; never deserializes checkpoints, reads
numeric tables, stages data, invokes Kaggle, or deploys. Outputs packer-compatible
recipe plus operational-path-only rebinding. Immutable learned/asset manifests
and the tuning receipt retain their original bytes.
"""
from __future__ import annotations
import argparse
import ast
import copy
from dataclasses import asdict,dataclass,field
import hashlib
import importlib.util
import json
import math
from email.parser import Parser
import zipfile
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pack_runtime_assets import MAX_RUNTIME_BYTES,regular_under,safe_relative,validate_smoke

LINSATNET_FILENAME="LinSATNet-0.1.3-py3-none-any.whl"
LINSATNET_SHA256="2d0023dc4a2c42759b6fc3dfd2a68784759b7f7b7a71d8424d101899b0008e33"
LINSATNET_PYPI="https://pypi.org/project/LinSATNet/0.1.3/"
LINSATNET_LICENSE="https://github.com/Thinklab-SJTU/LinSATNet/blob/0.1.3/LICENSE"

CORE_SOURCES=("clean_pipeline.py","prepare_isomers.py","library_core.py","clean_ranker.py",
              "negphys.py","ablate_stage5.py","forward_clean.py","verify_forward_assets.py","build_massbank_library.py")
LIBRARY_FILES={"mzs.npy","weights.npy","length.npy","neutral_mass.npy","structure_id.npy","adduct_id.npy",
    "source_id.npy","polarity.npy","valid.npy","mass_order.npy","mass_sorted.npy","catalogue.json","source_table.json","adduct_table.json","config.json"}
MASSBANK_FILES=LIBRARY_FILES|{"attribution.jsonl","MASSBANK_ATTRIBUTION_NOTICE.md","reference_metadata.parquet","source_receipt.json"}
CANDIDATE_FILES={"clean_pubchem_tier.parquet","clean_np_knowledge_table.parquet"}
VIRTUAL_FILES={"clean_vt0.parquet","clean_vt_tf.json"}
RANKER_FILES={"main.txt","analog.txt","training_query_keys.json","oof_predictions.parquet"}
TOP_CONFIG={"pipeline","candidate_dir","virtual_dir","library_dir","massbank_dir","ranker_dir","negphys","stage5","forward","calibration_receipt"}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def checked(path,expected):
    if not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected) or digest(path)!=expected:
        raise ValueError("current SHA mismatch: "+str(Path(path).name))
    return Path(path)


def literal(source,name):
    tree=ast.parse(Path(source).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
    raise ValueError("required pinned source constant missing: "+name)


def effective_runtime(source,config):
    tree=ast.parse(Path(source).read_text(encoding="utf-8"))
    names={"PipelineConfig","reference_bindings","model_bindings"}
    nodes=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names]
    if {n.name for n in nodes}!=names:raise ValueError("current model/config binding functions missing")
    namespace={"dataclass":dataclass,"field":field,"np":np,"digest_file":digest}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec"),namespace)
    value=namespace["PipelineConfig"](**config);value.validate()
    return value,namespace["model_bindings"]



def linsatnet_wheel(path,expected):
    if path is None and expected is None:return None
    if path is None or expected is None:raise ValueError("LinSATNet wheel path and SHA must be supplied together")
    path=Path(path)
    if path.name!=LINSATNET_FILENAME or expected!=LINSATNET_SHA256:
        raise ValueError("only the exact original PyPI LinSATNet0.1.3 universal wheel is allowed")
    checked(path,expected)
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(set(names))!=len(names):raise ValueError("duplicate wheel members")
        for name in names:safe_relative(name.rstrip("/"))
        def one(suffix):
            matches=[name for name in names if name.endswith(suffix)]
            if len(matches)!=1:raise ValueError("wheel metadata/notice missing or ambiguous")
            return archive.read(matches[0]).decode("utf-8")
        metadata=Parser().parsestr(one(".dist-info/METADATA"))
        wheel=Parser().parsestr(one(".dist-info/WHEEL"))
        license_text=one(".dist-info/LICENSE")
        if (metadata.get("Name","").lower()!="linsatnet" or metadata.get("Version")!="0.1.3"
                or metadata.get("License")!="MIT" or metadata.get("Home-page","").rstrip("/")!="https://github.com/Thinklab-SJTU/LinSATNet"
                or wheel.get("Root-Is-Purelib","").lower()!="true" or set(wheel.get_all("Tag",[]))!={"py3-none-any"}
                or "MIT License" not in license_text or "Permission is hereby granted" not in license_text):
            raise ValueError("LinSATNet wheel release/ABI/MIT metadata differs")
    return {"filename":path.name,"sha256":expected,"pypi_release":LINSATNET_PYPI,"primary_license":LINSATNET_LICENSE,
            "license_id":"MIT","pure_python_universal":True,"install":"offline pip --no-index --no-deps"}


def require_acceptance(config_path,config_sha,smoke_path,smoke_sha,evidence_path,evidence_sha):
    checked(config_path,config_sha);smoke=read_json(checked(smoke_path,smoke_sha))
    evidence=read_json(checked(evidence_path,evidence_sha))
    if (evidence.get("status")!="READY" or evidence.get("preflight_count")!=30
            or evidence.get("report_sha256")!=smoke_sha or evidence.get("config_sha256")!=config_sha):
        raise ValueError("offline acceptance is not bound to this config and real30 report")
    if (smoke.get("status")!="READY" or smoke.get("real_molecules_processed")!=30
            or len(smoke.get("assertions",{}))!=10 or not all(value is True for value in smoke["assertions"].values())):
        raise ValueError("all ten actual real30 submission assertions must pass")
    if evidence.get("network_filter_proven") is not True:raise ValueError("offline network filter not proven")
    limits={"cuda_peak_bytes":12*1024**3,"ram_peak_bytes":24*1024**3,"t4_400_extrapolated_hours":4.5}
    for key,maximum in limits.items():
        value=evidence.get(key)
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or not 0<value<=maximum:
            raise ValueError("offline resource limit not passed: "+key)
        if key!="t4_400_extrapolated_hours" and value==maximum:raise ValueError("strict memory limit not passed")
    return smoke,evidence


class Allowlist:
    def __init__(self,project,output):
        self.project=Path(project).resolve(strict=True);self.output=Path(output).resolve();self.files={};self.hashes={}
        if not self.output.is_relative_to(self.project):raise ValueError("recipe metadata must stay inside packer project")
    def source(self,path):
        path=Path(path)
        if not path.is_absolute():path=self.project/path
        try:relative=path.relative_to(self.project).as_posix()
        except ValueError:raise ValueError("runtime source is outside packer project")
        return regular_under(self.project,relative),relative
    def add(self,path,member,expected=None,evidence=None,*,allow_empty=False):
        member=str(safe_relative(member));source,relative=self.source(path)
        if member in self.files:raise ValueError("duplicate runtime archive member")
        actual=self.hashes.get(str(source))
        if actual is None:actual=digest(source);self.hashes[str(source)]=actual
        if expected is not None and actual!=expected:raise ValueError("runtime file hash differs: "+member)
        if source.stat().st_size==0 and (not allow_empty or expected is None):
            raise ValueError("empty runtime input: "+member)
        if not evidence:raise ValueError("every runtime input needs explicit provenance")
        self.files[member]={"path":relative,"member":member,"sha256":actual,"evidence":evidence}
        return "@BUNDLE@/"+member
    def generated(self,name,value,member,evidence):
        path=self.output/name;write_json(path,value)
        return self.add(path,member,evidence=evidence)
    def assets(self,directory,member,filename,allowed,statuses):
        directory=Path(directory);manifest=read_json(directory/filename)
        if manifest.get("status") not in statuses or set(manifest.get("files",{}))!=allowed:
            raise ValueError("nonproduction or unexpected asset manifest: "+filename)
        self.add(directory/filename,member+"/"+filename,evidence="Immutable completed own asset manifest; source and inputs remain hash-bound")
        for name in sorted(allowed):
            receipt=manifest["files"][name]
            self.add(directory/name,member+"/"+name,receipt["sha256"],"Exact file bound by immutable "+filename)
        return manifest


def no_local_paths(value):
    if isinstance(value,str):
        if value.startswith("@BUNDLE@/"):safe_relative(value.removeprefix("@BUNDLE@/"));return
        if value.startswith(("/root/","/tmp/","/home/","/kaggle/")) or re.match(r"^[A-Za-z]:[\\/]",value):
            raise ValueError("unrebound operational local path remains in runtime config")
    elif isinstance(value,dict):
        for entry in value.values():no_local_paths(entry)
    elif isinstance(value,list):
        for entry in value:no_local_paths(entry)


def generate(args,*,_forward_verifier=None):
    project=Path(args.project).resolve(strict=True);source_root=Path(args.source_root).resolve(strict=True)
    smoke,evidence=require_acceptance(args.config,args.config_sha256,args.smoke_report,args.smoke_sha256,args.runtime_evidence,args.runtime_evidence_sha256)
    expected_sources={name:digest(source_root/"src"/name) for name in CORE_SOURCES}
    if evidence.get("runtime_source_sha256")!=expected_sources:raise ValueError("runtime source changed or source binding absent from real30 acceptance")
    wheel=linsatnet_wheel(getattr(args,"linsatnet_wheel",None),getattr(args,"linsatnet_wheel_sha256",None))
    original=read_json(args.config)
    if not TOP_CONFIG<=set(original) or set(original)-TOP_CONFIG-{"virtual_holdout_receipt"}:raise ValueError("production config has missing or unreviewed top-level keys")
    pipeline,binding_function=effective_runtime(source_root/"src/clean_pipeline.py",original["pipeline"])
    if smoke.get("config")!=asdict(pipeline):raise ValueError("smoke effective pipeline parameters differ from reviewed config")
    if pipeline.calibration_status!="tuning_frozen" or any(not getattr(pipeline,name+"_enabled") for name in ("stage5","negphys","rankers","virtual","forward","physical")):
        raise ValueError("complete production channels and tuning-frozen fusion required")
    calibration=read_json(checked(original["calibration_receipt"]["path"],original["calibration_receipt"]["sha256"]))
    if calibration.get("status")!="tuning_frozen" or calibration.get("producer_sha256")!=digest(source_root/"src/clean_pipeline.py") or calibration.get("weights")!=pipeline.weights:
        raise ValueError("tuning receipt source/weights mismatch")
    gates={"fuse_keep1":pipeline.fuse_keep1_threshold,"swap_cap":pipeline.swap_cap,"swap_min_margin":pipeline.swap_min_margin}
    if calibration.get("gates")!=gates:raise ValueError("tuning-frozen inference guards changed")
    neg_report=read_json(checked(args.negphys_training_report,args.negphys_training_report_sha256))
    selected=neg_report.get("selected_checkpoints",[]);neg=original["negphys"]
    if (neg_report.get("status")!="complete" or not selected or [r["sha256"] for r in selected]!=[r["sha256"] for r in neg["checkpoints"]]
            or neg_report.get("training_identity_manifest",{}).get("sha256")!=neg["training_identities"]["sha256"]
            or neg_report.get("model_source_sha256")!=digest(source_root/"src/negphys.py")):
        raise ValueError("only final selected original NegPhys checkpoints/identities are admissible")
    reuse_path=original["stage5"]["constructor"]["reuse_report"]
    ablate=source_root/"src/ablate_stage5.py";reuse_sha=literal(ablate,"REUSE_SHA")
    reuse=read_json(checked(reuse_path,reuse_sha));folds=reuse.get("folds",[])
    if reuse.get("status")!="GREEN" or reuse.get("green") is not True or sorted(r.get("fold") for r in folds)!=list(range(5)) or any(r.get("status")!="GREEN" for r in folds):
        raise ValueError("complete current fivefold Stage5 reuse proof required")
    stage5=original["stage5"]
    if stage5.get("production_folds")!=list(range(5)):raise ValueError("fivefold production score ensemble required")
    verified={r["path"]:r["sha256"] for r in reuse["verified_files"]}
    gain=read_json(checked(stage5["gain_receipt"]["path"],stage5["gain_receipt"]["sha256"]))
    if gain.get("identity_disjoint") is not True or not stage5["selected_channels"] or any(gain.get("channel_delta_mrr",{}).get(c,0)<=0 for c in stage5["selected_channels"]):
        raise ValueError("only measured positive-gain Stage5 channels may deploy")
    checked(gain["ablation_report"]["path"],gain["ablation_report"]["sha256"])
    forward=original["forward"];forward_report=read_json(checked(forward["gate_report"],forward["expected_gate_sha256"]))
    if _forward_verifier is None:
        spec=importlib.util.spec_from_file_location("_runtime_recipe_forward_gate",source_root/"src/verify_forward_assets.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_forward_verifier=module.verify_assets
    fresh=_forward_verifier(forward["root"],source_root=forward_report["source_root"],own_source_root=forward["own_source_root"],
        author_readme=forward_report["author_readme"],spectral_source=forward_report["spectral_source"])
    if fresh!=forward_report:raise ValueError("official forward gate is not identical to current finite verification")
    output=Path(args.output_dir).resolve()
    if output.exists():raise FileExistsError("recipe output directory must be NEW")
    plan=Allowlist(project,output)
    output.mkdir(parents=True,exist_ok=False)
    if wheel:
        plan.add(args.linsatnet_wheel,"wheels/"+LINSATNET_FILENAME,LINSATNET_SHA256,
            "Original PyPI LinSATNet0.1.3 universal source wheel; MIT notice retained inside wheel; release "+LINSATNET_PYPI+"; author primary "+LINSATNET_LICENSE)
    for name in CORE_SOURCES:plan.add(source_root/"src"/name,"src/"+name,evidence="Own current runtime source; code SHA participates in completed asset and fusion receipts")
    config=copy.deepcopy(original)
    if original.get("virtual_holdout_receipt"):
        receipt=original["virtual_holdout_receipt"]
        config["virtual_holdout_receipt"]["path"]=plan.add(receipt["path"],"provenance/virtual_fit_holdout.json",receipt["sha256"],"Own route-prior fit excludes all exact protected tuning/assessment identities")
    base=plan.assets(original["candidate_dir"],"candidate","candidate_assets_manifest.json",CANDIDATE_FILES,{"complete"})
    virtual=plan.assets(original["virtual_dir"],"virtual","virtual_assets_manifest.json",VIRTUAL_FILES,{"complete","complete_capped"})
    official=plan.assets(original["library_dir"],"library","manifest.json",LIBRARY_FILES,{"READY"})
    massbank=plan.assets(original["massbank_dir"],"massbank","manifest.json",MASSBANK_FILES,{"READY"})
    ranker_manifest=read_json(Path(original["ranker_dir"])/"ranker_manifest.json")
    ranker_files=set(ranker_manifest.get("files",{}))
    if not {"main.txt","analog.txt","training_query_keys.json"}<=ranker_files or ranker_files-RANKER_FILES:
        raise ValueError("unexpected ranking-model asset list")
    plan.assets(original["ranker_dir"],"rankers","ranker_manifest.json",ranker_files,{"READY"})
    for key,member in (("candidate_dir","candidate"),("virtual_dir","virtual"),("library_dir","library"),("massbank_dir","massbank"),("ranker_dir","rankers")):
        config[key]="@BUNDLE@/"+member
    for index,record in enumerate(neg["checkpoints"]):
        config["negphys"]["checkpoints"][index]["path"]=plan.add(record["path"],f"negphys/selected_{index}.pt",record["sha256"],"Final tuning-selected own NegPhys state_dict; bound by complete training report")
    config["negphys"]["training_identities"]["path"]=plan.add(neg["training_identities"]["path"],"negphys/training_identities.json",neg["training_identities"]["sha256"],"Actual selected upstream training identities required by NegPhys adapter")
    plan.add(args.negphys_training_report,"provenance/negphys_training_report.json",args.negphys_training_report_sha256,"Own complete original training/selection/assessment report")
    stage5_root=Path(stage5["constructor"]["root"]);stage5_source=Path(stage5["constructor"]["source_root"])
    for relative,expected in literal(ablate,"SOURCES").items():
        plan.add(stage5_source/relative,"stage5_source/"+relative,expected,"Exact frozen own Stage5 model/observed preprocessing source")
    for proof in folds:
        fold=proof["fold"];prefix=f"stage5/models/fold_{fold}/retriever/"
        plan.add(stage5_root/(prefix+"retriever_weights.pt"),"stage5_root/"+prefix+"retriever_weights.pt",proof["child_checkpoint_sha256"],"Own formal same-fold Stage5 checkpoint; GREEN parent/data/source binding")
        path=prefix+"training_report.json"
        plan.add(stage5_root/path,"stage5_root/"+path,verified[path],"Necessary Stage5 load_fold training_provenance/config verification report")
    config["stage5"]["constructor"].update(root="@BUNDLE@/stage5_root",source_root="@BUNDLE@/stage5_source",
        reuse_report=plan.add(reuse_path,"provenance/stage5_reuse.json",reuse_sha,"Immutable independently verified fivefold GREEN provenance"))
    if args.include_cv_proofs:
        mapping=stage5["fold_map"];config["stage5"]["fold_map"]["path"]=plan.add(mapping["path"],"stage5/fold_map.json",mapping["sha256"],"Optional original CV identity-to-excluded-fold map")
        for fold,receipt in stage5["fold_training_identities"].items():
            config["stage5"]["fold_training_identities"][fold]["path"]=plan.add(receipt["path"],f"stage5/fold_{fold}_training_identities.json",receipt["sha256"],"Optional original CV exact upstream identity exclusion proof")
    else:
        config["stage5"]["fold_map"]={"path":plan.generated("production_fold_map.json",{},"stage5/fold_map.json","Empty production-only query map; hidden queries use the explicit fivefold score ensemble"),"sha256":digest(output/"production_fold_map.json")}
        config["stage5"]["fold_training_identities"]={}
    ablation=plan.add(gain["ablation_report"]["path"],"provenance/stage5_ablation.json",gain["ablation_report"]["sha256"],"Actual independent channel-ablation report; no historical predictions")
    relocated_gain=copy.deepcopy(gain);relocated_gain["ablation_report"]["path"]=ablation
    gain_path=plan.generated("stage5_gain.json",relocated_gain,"config/stage5_gain.json","Operational ablation path rebinding only; original gain evidence and report SHA retained")
    config["stage5"]["gain_receipt"]={"path":gain_path,"sha256":digest(output/"stage5_gain.json")}
    forward_root=Path(forward_report["root"]);author=Path(forward_report["source_root"]);own=Path(forward_report["own_source_root"])
    allowed_model_paths={str(Path(model["archive"])) for model in fresh["models"].values()}|{str(Path(path)) for model in fresh["models"].values() for path in model["checkpoints"].values()}
    for record in fresh["verified_files"]:
        path=Path(record["path"])
        if path==Path(fresh["author_readme"]):member="forward/package-author-r1/README.md"
        elif path==Path(fresh["spectral_source"]):member="source/repo-r8/casmi26/src/retrieval/spectral_library.py"
        elif path.is_relative_to(author):member="forward/r1/vendor/ms-pred/"+path.relative_to(author).as_posix()
        elif path.is_relative_to(own):member="forward/r1/project/"+path.relative_to(own).as_posix()
        elif str(path) in allowed_model_paths and path.is_relative_to(forward_root):member="forward/"+path.relative_to(forward_root).as_posix()
        else:raise ValueError("unexpected official forward verified-file role")
        plan.add(path,member,record["sha256"],"Original author/source/ZIP-member bytes freshly verified by the official-forward gate",
                 allow_empty=path.is_relative_to(author) and path.name=="__init__.py")
    gate_path=plan.add(forward["gate_report"],"provenance/forward_admission.json",forward["expected_gate_sha256"],"Archived current GREEN author release gate; Kaggle reconstructs operational paths and fresh gate")
    config["forward"].update(root="@BUNDLE@/forward",own_source_root="@BUNDLE@/forward/r1/project",gate_report=gate_path)
    config["calibration_receipt"]["path"]=plan.add(original["calibration_receipt"]["path"],"provenance/fusion_calibration.json",original["calibration_receipt"]["sha256"],"Byte-identical tuning-only fusion receipt, immutable model/asset/content SHA bindings")
    manifests={"base":{"sha256":digest(Path(original["candidate_dir"])/"candidate_assets_manifest.json"),"status":base["status"]},
        "virtual":{"sha256":digest(Path(original["virtual_dir"])/"virtual_assets_manifest.json"),"status":virtual["status"]}}
    fake=SimpleNamespace(config=pipeline,rankers=SimpleNamespace(root=Path(original["ranker_dir"])),
        negphys=SimpleNamespace(model_sha256=hashlib.sha256(';'.join(r['sha256'] for r in neg['checkpoints']).encode()).hexdigest()),
        forward=SimpleNamespace(scorer=SimpleNamespace(adapter_sha256=digest(source_root/"src/forward_clean.py"))),
        stage5=SimpleNamespace(selected=stage5["selected_channels"],scorer=SimpleNamespace(proofs={r['fold']:r for r in folds})),
        candidates=SimpleNamespace(manifests=manifests),library=SimpleNamespace(libraries={"official":SimpleNamespace(root=Path(original["library_dir"])),"massbank":SimpleNamespace(root=Path(original["massbank_dir"]))}))
    if calibration.get("model_bindings")!=binding_function(fake):raise ValueError("runtime model/asset content differs from tuning-frozen fusion binding")
    no_local_paths(config)
    plan.generated("pipeline.json",config,"config/pipeline.json","Operational runtime paths rebound to @BUNDLE@; numeric parameters and learned assets unchanged from accepted real30")
    plan.add(args.runtime_evidence,"provenance/offline30_acceptance.json",args.runtime_evidence_sha256,"Measured real30 offline network/memory/T4 budget acceptance")
    plan.add(args.smoke_report,"provenance/offline30_summary.json",args.smoke_sha256,"READY actual30 and all ten submission assertions")
    total=sum((project/row["path"]).stat().st_size for row in plan.files.values())
    if total>MAX_RUNTIME_BYTES or len(plan.files)>1999:raise ValueError("runtime allowlist exceeds packer limits")
    spec={"dataset_id":args.dataset_id,"smoke_report":{"path":plan.source(args.smoke_report)[1],"sha256":args.smoke_sha256},"runtime_evidence":evidence,"files":list(plan.files.values())}
    validate_smoke(project,spec)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*clean[a-z0-9-]*",args.dataset_id):raise ValueError("independent private clean dataset ID required")
    write_json(output/"runtime_recipe.json",spec)
    rebinding={"status":"READY_FOR_EXPLICIT_PACKING_ONLY","original_config_sha256":args.config_sha256,"producer_sha256":digest(__file__),
        "pipeline_config_sha256":digest(output/"pipeline.json"),"recipe_sha256":digest(output/"runtime_recipe.json"),"file_count":len(plan.files),"asset_bytes":total,
        "immutable_manifests_rewritten":False,"numeric_assets_read":False,"checkpoints_deserialized":False,"remote_actions":False,
        "notebook_overrides":["Stage5 gain ablation path and receipt SHA","Fresh official forward report with relocated paths and SHA"],
        "unread_archived_absolute_paths":"Original training/calibration/admission reports retain archival paths only; runtime config has no unresolved AutoDL/Windows paths.",
        "external_environment":"Pinned RDKit2026.03.3 ABI-compatible wheel mount required by notebook; numpy/torch/pyarrow/lightgbm must exist in Kaggle image.",
        "forward_gate_constraints":"Current unchanged verifier requires BOTH original ICEBERG and GLACIER ZIPs/checkpoints plus full pinned author Python/PYX tree.",
        "optional_offline_wheels":[wheel] if wheel else [],"cv_proofs_included":bool(args.include_cv_proofs),"production_folds":stage5["production_folds"],"only_selected_negphys_checkpoints":len(selected)}
    write_json(output/"runtime_rebinding.json",rebinding)
    print(json.dumps({key:rebinding[key] for key in ("status","recipe_sha256","file_count","asset_bytes")},sort_keys=True))
    return rebinding


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("project","source-root","config","smoke-report","runtime-evidence","negphys-training-report","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("config-sha256","smoke-sha256","runtime-evidence-sha256","negphys-training-report-sha256","dataset-id"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--include-cv-proofs",action="store_true")
    parser.add_argument("--linsatnet-wheel",type=Path)
    parser.add_argument("--linsatnet-wheel-sha256")
    args=parser.parse_args(argv);generate(args);return 0


if __name__=="__main__":raise SystemExit(main())
