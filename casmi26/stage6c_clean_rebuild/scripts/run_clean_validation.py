"""Run the approved fitting, tuning, assessment and offline acceptance sequence.

The input plan binds the observed-data partitions and model/source receipts.
Asset production, Kaggle upload and formal submission are separate operations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


MAX_SMOKE = 30
MIN_FREE_BYTES = 40 * 1024**3


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def bind_config(path, value, *, reuse):
    if reuse:
        if path.is_symlink() or load_json(path) != value:
            raise ValueError(f"Existing validation config does not match the plan: {path}")
    else:
        write_json(path, value)


def read_receipt(receipt):
    path = Path(receipt["path"])
    if not path.is_absolute() or not path.is_file() or path.is_symlink() or digest(path) != receipt["sha256"]:
        raise ValueError(f"Missing or mismatched input receipt: {path}")
    return path


def receipt(path):
    return {"path": str(path.resolve(strict=True)), "sha256": digest(path)}


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, sort_keys=True, allow_nan=False), flush=True)


def check_bindings(plan, expected_partition_counts):
    partition_manifest = read_receipt(plan["partition_manifest"])
    split = load_json(partition_manifest)
    if (split["status"] != "complete" or not split["all_query_partitions_disjoint"]
            or not split["every_query_excluded_from_its_stage5_model"]
            or not split["ranker_fit_negphys_identity_disjoint"]):
        raise ValueError("The fitting, tuning and assessment partitions lack verified identity exclusions")
    if {name: row["identities"] for name, row in split["partitions"].items()} != expected_partition_counts:
        raise ValueError("A validation partition has a different query count")
    for name, row in split["files"].items():
        if Path(name).name != name:
            raise ValueError("Invalid partition file name")
        read_receipt({"path": str(partition_manifest.parent / name), "sha256": row["sha256"]})
    holdout = read_receipt(plan["holdout_manifest"])
    for name in ("ranker_fit", "tuning", "assessment"):
        provenance = load_json(partition_manifest.parent / f"{name}_provenance_base.json")
        if provenance["holdout_manifest"] != plan["holdout_manifest"]:
            raise ValueError(f"Holdout receipt differs for {name}")
    if holdout.parent == partition_manifest.parent:
        raise ValueError("The official prepared data and ranker partition inputs require distinct roots")
    return partition_manifest.parent


def prepare_config(plan, split, run_dir, *, reuse=False):
    ablation_file = read_receipt(plan["stage5_ablation"])
    ablation = load_json(ablation_file)
    if (ablation["status"] != "NP250_CHANNEL_ABLATION_COMPLETED" or ablation["partial"]
            or ablation["assessment_labels_used_for_weight_selection"]
            or ablation["fingerprint_weight_selected_on_tuning_only"] != 0):
        raise ValueError("Stage5 channel gate does not confirm the tuning-only cosine selection")
    tuning = ablation["tuning"]["mrr_at_25"]
    cosine_gain = tuning["cosine_only"] - tuning["random_same_candidates"]
    if cosine_gain <= 0:
        raise ValueError("The selected Stage5 channel has no measured gain")
    gain = {
        "identity_disjoint": True,
        "channel_delta_mrr": {"cosine": cosine_gain, "fp_soft_tanimoto": 0., "fp_logitdot": 0.},
        "ablation_report": plan["stage5_ablation"],
        "selection_scope": "Complete frozen tuning cohort. Cosine compared with random ranking on the same independently retrieved gallery. Fingerprint channels were excluded after tuning.",
    }
    gain_path = run_dir / "stage5_gain.json"
    bind_config(gain_path, gain, reuse=reuse)
    partition_config = load_json(split / "stage5_partition_config.json")
    config = plan["pipeline_template"]
    config["stage5"].update(partition_config, gain_receipt=receipt(gain_path))
    config["ranker_dir"] = str(run_dir / "rankers")
    for name, filename, status in (
            ("library_dir", "manifest.json", {"READY"}),
            ("massbank_dir", "manifest.json", {"READY"}),
            ("candidate_dir", "candidate_assets_manifest.json", {"complete"}),
            ("virtual_dir", "virtual_assets_manifest.json", {"complete", "complete_capped"})):
        path = Path(config[name]) / filename
        if load_json(path)["status"] not in status:
            raise ValueError(f"Producer has not completed {name}")
    return config


def command(script, *args):
    return [sys.executable, "-u", str(script), *(str(argument) for argument in args)]


def run_phase(name, args, log_path):
    emit("validation_phase_start", phase=name)
    start = time.monotonic()
    with log_path.open("x", encoding="utf-8") as stream:
        subprocess.run(args, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                            "MKL_NUM_THREADS": "2"})
    elapsed = time.monotonic() - start
    emit("validation_phase_complete", phase=name, elapsed_seconds=round(elapsed, 3))
    return elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-feature-manifest-sha256",
                        help="Reuse a verified fit feature table after a failed ranker phase")
    args = parser.parse_args(argv)
    reuse = args.resume_feature_manifest_sha256 is not None
    source = Path(__file__).resolve().parents[1]
    run_dir = args.output_dir.resolve()
    if run_dir.is_relative_to(source):
        raise ValueError("Private validation outputs belong outside the source tree")
    if reuse:
        if not run_dir.is_dir():
            raise FileNotFoundError("The existing validation run directory is required to resume")
        for name in ("rankers", "tuned", "assessment", "offline30"):
            if (run_dir / name).exists():
                raise FileExistsError(f"Cannot resume fitting after {name} was created")
    elif run_dir.exists():
        raise FileExistsError("Validation output directory must be new")
    if shutil.disk_usage(run_dir.parent).free < MIN_FREE_BYTES:
        raise ValueError("Keep at least 40 GiB available for AutoDL")
    plan = load_json(args.plan)
    if plan.get("acceptance_molecules") != MAX_SMOKE:
        raise ValueError("An AutoDL acceptance plan must contain exactly 30 real molecules")
    smoke_file = read_receipt(plan["smoke_test"])
    split = check_bindings(plan, {"ranker_fit": 650, "tuning": 125, "assessment": 125})
    if not reuse:
        run_dir.mkdir()
    config = prepare_config(plan, split, run_dir, reuse=reuse)
    production_unfrozen = run_dir / "pipeline_unfrozen.json"
    feature_config = run_dir / "pipeline_fit.json"
    bind_config(production_unfrozen, config, reuse=reuse)
    fit_options = {
        **config["pipeline"], "rankers_enabled": False, "forward_enabled": False,
        "disabled_reasons": {
            "rankers": "This run computes fit features before training the two trees",
            "forward": "The late-stage forward model does not supply tree fitting features",
        },
    }
    bind_config(feature_config, {**config, "pipeline": fit_options}, reuse=reuse)
    emit("validation_receipts_ready", plan_sha256=digest(args.plan))

    def inputs(partition):
        return ("--records", split / f"{partition}_records.parquet",
                "--labels", split / f"{partition}_labels.json",
                "--provenance", split / f"{partition}_provenance_base.json",
                "--exclude-keys", split / "exclude_keys.json")

    pipeline = source / "src/clean_pipeline.py"
    ranker = source / "src/clean_ranker.py"
    features = run_dir / "fit_features"
    feature_manifest = features / "feature_manifest.json"
    if reuse:
        read_receipt({"path": str(feature_manifest), "sha256": args.resume_feature_manifest_sha256})
        proof = load_json(feature_manifest)
        if (proof["partition"] != "ranker_fit"
                or len(proof["query_keys"]) != 650
                or proof["producer_sha256"] != digest(pipeline)
                or proof["records_sha256"] != digest(split / "ranker_fit_records.parquet")
                or proof["holdout_manifest"] != plan["holdout_manifest"]):
            raise ValueError("The fit feature table does not match the approved run")
        read_receipt({"path": str(features / "features.parquet"), "sha256": proof["features_sha256"]})
        emit("ranker_fit_features_reused", feature_manifest=receipt(feature_manifest),
             feature_rows=proof["feature_rows"], queries=len(proof["query_keys"]))
    else:
        run_phase("ranker_fit_features", command(pipeline, "features", "--config", feature_config,
                  *inputs("ranker_fit"), "--output-dir", features), run_dir / "fit_features.log")
    run_phase("train_both_rankers", command(ranker, "--fit", "--features", features / "features.parquet",
              "--manifest", feature_manifest, "--output", run_dir / "rankers",
              "--n-splits", 3, "--n-estimators", 128, "--min-leaf", 10),
              run_dir / ("rankers_retry.log" if reuse else "rankers.log"))
    emit("trees_ready", model_manifest=receipt(run_dir / "rankers/ranker_manifest.json"))
    holdout = plan["holdout_manifest"]
    grid = plan["predeclared_weight_grid"]
    grid_path = run_dir / "predeclared_weight_grid.json"
    write_json(grid_path, grid)

    def validation_inputs(partition):
        return ("--records", split / f"{partition}_records.parquet",
                "--labels", split / f"{partition}_labels.json",
                "--exclude-keys", split / "exclude_keys.json",
                "--holdout-manifest", holdout["path"], "--holdout-sha256", holdout["sha256"])

    tuned = run_dir / "tuned"
    run_phase("calibrate_fusion_on_tuning", command(
        pipeline, "calibrate", "--config", production_unfrozen,
        *validation_inputs("tuning"), "--weight-grid", grid_path, "--output-dir", tuned),
        run_dir / "tuning.log")
    frozen_config = tuned / "frozen_config.json"
    run_phase("assess_once_after_freeze", command(
        pipeline, "evaluate", "--config", frozen_config, *validation_inputs("assessment"),
        "--partition", "assessment", "--output-dir", run_dir / "assessment"),
        run_dir / "assessment.log")
    run_phase("offline_30_acceptance", command(
        source / "scripts/measure_offline_preflight.py", "--config", frozen_config,
        "--test-parquet", smoke_file, "--pipeline-output", run_dir / "offline30",
        "--evidence", run_dir / "offline30_evidence.json"),
        run_dir / "measurement.log")
    emit("autodl_validation_complete", frozen_config=receipt(frozen_config),
         acceptance=receipt(run_dir / "offline30_evidence.json"))


if __name__ == "__main__":
    main()
