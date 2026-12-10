"""Seal a private release through existing finite gates; never upload or deploy.

Expected validation layout: tuned/frozen_config.json, offline30/run_summary.json,
offline30_evidence.json. All preflight hashes are explicit inputs. A final small
release receipt is written only after recipe, archive, notebook and input audit
succeed. Failure leaves private staging for review and emits no release receipt.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from make_runtime_recipe import CORE_SOURCES,digest,require_acceptance
from pack_runtime_assets import regular_under

STEPS=("make_runtime_recipe.py","pack_runtime_assets.py","make_kaggle_notebook.py","audit_runtime_inputs.py")


def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked(path,expected):
    if not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected) or digest(path)!=expected:
        raise ValueError("explicit input SHA mismatch: "+Path(path).name)
    return Path(path)


def write_json(path,value):
    with Path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write("\n")


def validate_ids(dataset,notebook,baseline):
    identifier=r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*"
    if not re.fullmatch(identifier,dataset) or "clean" not in dataset.split('/')[1]:raise ValueError("fresh independent clean dataset slug required")
    if (not re.fullmatch(identifier,notebook) or "clean-rebuild" not in notebook.split('/')[1]
            or "0-531" in notebook or notebook==baseline.get("ref")):
        raise ValueError("fresh independent clean-rebuild notebook slug required")
    if dataset in baseline.get("inputs",{}).get("dataset",[]):raise ValueError("dataset slug is an existing baseline mount")
    if dataset.split('/')[0]!=notebook.split('/')[0]:raise ValueError("release dataset and notebook owners differ")


def project_file(project,path):
    path=Path(path).resolve(strict=True)
    try:relative=path.relative_to(project).as_posix()
    except ValueError:raise ValueError("release input lies outside project")
    return regular_under(project,relative)


def orchestrate(args,*,_runner=None):
    project=Path(args.project).resolve(strict=True);source=Path(args.source_root).resolve(strict=True)
    validation=Path(args.validation_dir).resolve(strict=True)
    config=project_file(project,validation/"tuned/frozen_config.json")
    smoke=project_file(project,validation/"offline30/run_summary.json")
    evidence=project_file(project,validation/"offline30_evidence.json")
    require_acceptance(config,args.config_sha256,smoke,args.smoke_sha256,evidence,args.runtime_evidence_sha256)
    source_hashes={name:digest(project_file(project,source/"src"/name)) for name in CORE_SOURCES}
    if read_json(evidence).get("runtime_source_sha256")!=source_hashes:raise ValueError("accepted runtime source differs before sealing")
    baseline=project_file(project,args.baseline_metadata);checked(baseline,args.baseline_metadata_sha256)
    validate_ids(args.dataset_id,args.notebook_id,read_json(baseline))
    negphys=project_file(project,args.negphys_training_report);checked(negphys,args.negphys_training_report_sha256)
    scripts={name:project_file(project,source/"scripts"/name) for name in STEPS}
    script_hashes={name:digest(path) for name,path in scripts.items()}
    output=Path(args.output_dir).resolve()
    if not output.is_relative_to(project) or output.is_relative_to(source):raise ValueError("release staging must stay inside project and outside source repository")
    if output.exists():raise FileExistsError("release staging directory must be NEW")
    wheel=getattr(args,"linsatnet_wheel",None);wheel_sha=getattr(args,"linsatnet_wheel_sha256",None)
    if (wheel is None)!=(wheel_sha is None):raise ValueError("LinSATNet wheel path and SHA must be paired")
    if wheel is not None:wheel=project_file(project,wheel);checked(wheel,wheel_sha)
    output.mkdir(parents=True,exist_ok=False)
    recipe=output/"recipe";dataset=output/"dataset";notebook=output/"notebook"
    audit=output/"runtime_input_audit.json";receipts=output/"transfer_receipts"
    runner=_runner or subprocess.run
    def run(name,values):
        command=[sys.executable,str(scripts[name])]+[str(value) for value in values]
        print(json.dumps({"event":"clean_release_stage","stage":name}),flush=True)
        runner(command,check=True)
        if any(digest(path)!=script_hashes[key] for key,path in scripts.items()):raise ValueError("sealing script changed during release")
    recipe_values=["--project",project,"--source-root",source,"--config",config,"--config-sha256",args.config_sha256,
        "--smoke-report",smoke,"--smoke-sha256",args.smoke_sha256,"--runtime-evidence",evidence,"--runtime-evidence-sha256",args.runtime_evidence_sha256,
        "--negphys-training-report",negphys,"--negphys-training-report-sha256",args.negphys_training_report_sha256,
        "--dataset-id",args.dataset_id,"--output-dir",recipe]
    if wheel is not None:recipe_values.extend(["--linsatnet-wheel",wheel,"--linsatnet-wheel-sha256",wheel_sha])
    run("make_runtime_recipe.py",recipe_values)
    recipe_path=project_file(project,recipe/"runtime_recipe.json");recipe_sha=digest(recipe_path)
    run("pack_runtime_assets.py",["--project",project,"--spec",recipe_path,"--output",dataset])
    seal=read_json(project_file(project,output/"dataset_seal.json"))
    archive=project_file(project,dataset/"casmi26_clean_runtime.tar")
    if (seal.get("dataset_id")!=args.dataset_id or seal.get("archive_bytes")!=archive.stat().st_size
            or seal.get("archive_sha256")!=digest(archive)
            or not re.fullmatch(r"[0-9a-f]{64}",seal.get("runtime_manifest_sha256",""))):
        raise ValueError("actual sealed dataset receipt/archive mismatch")
    run("make_kaggle_notebook.py",["--output",notebook,"--notebook",args.notebook_id,"--dataset",args.dataset_id,
        "--archive-sha",seal["archive_sha256"],"--manifest-sha",seal["runtime_manifest_sha256"]])
    run("audit_runtime_inputs.py",["--project",project,"--baseline-metadata",baseline,"--recipe",recipe_path,"--notebook",notebook,"--output",audit])
    audited=read_json(project_file(project,audit))
    if (audited.get("status")!="PASS" or audited.get("matches") or audited.get("notebook_id")!=args.notebook_id
            or audited.get("runtime_recipe_sha256")!=recipe_sha):raise ValueError("final independent runtime input audit did not pass")
    # No input or runtime source changes are allowed between admission and seal.
    require_acceptance(config,args.config_sha256,smoke,args.smoke_sha256,evidence,args.runtime_evidence_sha256)
    if {name:digest(source/"src"/name) for name in CORE_SOURCES}!=source_hashes:raise ValueError("accepted runtime source changed during sealing")
    if digest(recipe_path)!=recipe_sha:raise ValueError("runtime recipe changed during sealing")
    receipts.mkdir(exist_ok=False)
    for name,path in (("dataset_seal.json",output/"dataset_seal.json"),("runtime_input_audit.json",audit),("runtime_rebinding.json",recipe/"runtime_rebinding.json")):
        shutil.copyfile(path,receipts/name)
    files={}
    for path in [dataset/"dataset-metadata.json",notebook/"kernel-metadata.json",notebook/"casmi26_clean_rebuild.ipynb"]:
        files[path.relative_to(output).as_posix()]={"sha256":digest(path),"bytes":path.stat().st_size}
    report={"schema_version":1,"status":"SEALED_PRIVATE_STAGING_ONLY","dataset_id":args.dataset_id,"notebook_id":args.notebook_id,
        "archive":{"relative_path":"dataset/casmi26_clean_runtime.tar","sha256":seal["archive_sha256"],"bytes":seal["archive_bytes"]},
        "runtime_manifest_sha256":seal["runtime_manifest_sha256"],"runtime_recipe_sha256":recipe_sha,
        "acceptance_bindings":{"config_sha256":args.config_sha256,"smoke_report_sha256":args.smoke_sha256,"runtime_evidence_sha256":args.runtime_evidence_sha256},
        "negphys_training_report_sha256":args.negphys_training_report_sha256,"baseline_metadata_sha256":args.baseline_metadata_sha256,
        "runtime_source_sha256":source_hashes,"orchestration_source_sha256":digest(__file__),"stage_script_sha256":script_hashes,
        "runtime_input_audit_sha256":digest(audit),"transferable_small_files":files,
        "private_competition_data":True,"uploaded":False,"kaggle_mutated":False,"shutdown_requested":False,
        "all_gates_passed":True,"original_preflight_config_unchanged":True}
    write_json(receipts/"release_receipt.json",report)
    print(json.dumps({"event":"clean_release_sealed","status":report["status"],"archive_sha256":seal["archive_sha256"],
        "receipt_sha256":digest(receipts/"release_receipt.json")},sort_keys=True),flush=True)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("project","source-root","validation-dir","negphys-training-report","baseline-metadata","output-dir","linsatnet-wheel"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("config-sha256","smoke-sha256","runtime-evidence-sha256","negphys-training-report-sha256","baseline-metadata-sha256","dataset-id","notebook-id","linsatnet-wheel-sha256"):
        parser.add_argument("--"+name,required=True)
    args=parser.parse_args(argv);orchestrate(args);return 0


if __name__=="__main__":raise SystemExit(main())
