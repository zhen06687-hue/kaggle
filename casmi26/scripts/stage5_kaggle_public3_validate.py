"""Read-only validation of downloaded Stage5 Public3 artifacts.

This private control helper never authenticates, downloads, submits or loads a
model. A successful receipt proves three measured predictions plus a complete
public rehearsal CSV. It does not prove hidden/full400 inference or a score.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess

PUBLIC_SHA = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
CANDIDATES = 4_236_694
REPORT = "stage5_offline_inference_report.json"
ARTIFACTS = ("submission.csv", REPORT, "stage5_public3/submission.csv",
    "stage5_public3/" + REPORT, "stage5_public3/test_first3.parquet")
ASSERTIONS = ("pinned_rdkit_version", "exact_two_column_schema", "nonempty_submission",
    "nonempty_string_values", "unique_molecule_ids", "exact_query_id_coverage",
    "one_to_twenty_five_nonempty_candidates", "all_candidates_have_valid_identity",
    "unique_canonical_candidates_per_molecule", "csv_roundtrip_integrity")
POLICY = "upload_full_sha256_then_runtime_manifest_sizes_headers_and_small_model_sha256"


class ValidationRejected(RuntimeError):
    pass


def need(value, reason):
    if not value:
        raise ValidationRejected(reason)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _regular(path, *, maximum=32 * 1024 * 1024):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= maximum,
        "regular_bounded_artifact_required")
    # Reject a symlink at any path component, not just the leaf.
    need(not any(p.is_symlink() for p in path.parents), "symlink_ancestor_prohibited")
    return path


def _safe(root, relative):
    need(isinstance(relative, str) and bool(relative), "safe_relative_path_required")
    name = PurePosixPath(relative)
    need(isinstance(relative, str) and relative and name.as_posix() == relative
        and not name.is_absolute() and "\\" not in relative
        and all(p not in {"", ".", ".."} for p in name.parts), "safe_relative_path_required")
    root = Path(root)
    need(not root.is_symlink() and not any(p.is_symlink() for p in root.parents), "symlink_root_prohibited")
    root = root.resolve()
    result = _regular(root.joinpath(*name.parts))
    need(result.resolve().is_relative_to(root), "artifact_escaped_root")
    return result


def _json(path):
    # Python's default decoder accepts NaN/Infinity; evidence must not.
    def invalid(value):
        raise ValidationRejected("nonfinite_json_token")
    return json.loads(_regular(path).read_text(), parse_constant=invalid)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _native_log_events(text):
    """Extract events from native ``[{data, stream_name, time}, ...]`` logs.

    Kaggle's response.log is a complete JSON list in the observed SDK shape,
    while convenience downloads can be plain JSONLines. Process only bounded
    entry data and event dictionaries; wrapper metadata is never event proof.
    Nothing from this function is copied into the public receipt verbatim.
    """
    need(isinstance(text, str) and len(text.encode()) <= 8 * 1024 * 1024,
        "bounded_native_log_required")
    events, visited = [], 0

    def collect(value, depth=0):
        nonlocal visited
        visited += 1
        need(depth <= 16 and visited <= 100_000, "native_log_nesting_or_entries_limit")
        if isinstance(value, list):
            for item in value:
                collect(item, depth + 1)
        elif isinstance(value, dict):
            if "data" in value:
                # Observed wrapper fields (time/stream_name) cannot supply or
                # overwrite event fields, even if they happen to have names.
                collect(value["data"], depth + 1)
            elif isinstance(value.get("event"), str) or isinstance(value.get("status"), str):
                events.append(value)
            else:
                # Also accept an explicitly wrapped response log document.
                for key in ("log", "logs", "entries"):
                    if key in value:
                        collect(value[key], depth + 1)
        elif isinstance(value, str):
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, (list, dict)):
                collect(decoded, depth + 1)
            else:
                # Plain stdout can have a timestamp before the printed JSON.
                for line in value.splitlines():
                    at = line.find("{")
                    if at < 0:
                        continue
                    try:
                        decoded, _ = json.JSONDecoder().raw_decode(line[at:])
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(decoded, dict):
                        collect(decoded, depth + 1)

    collect(text)
    return events


def _ten(value, count):
    need(isinstance(value, dict) and value.get("all_passed") is True
        and type(value.get("assertions_count")) is int and value["assertions_count"] == 10
        and type(value.get("molecules")) is int and value["molecules"] == count
        and isinstance(value.get("assertions"), dict)
        and set(value["assertions"]) == set(ASSERTIONS)
        and all(v is True for v in value["assertions"].values()), "actual_ten_format_assertions_required")


def _runtime(report, manifest, manifest_sha):
    need(report.get("model_scope") == "5fold_ensemble"
        and report.get("actual_cuda_scoring_verified") is True
        and report.get("kaggle_submitted") is False, "actual_fivefold_cuda_rehearsal_required")
    env = report.get("execution_environment", {})
    need(all(env.get(k) is True for k in ("fresh_python_process", "cuda_available",
        "system_cuda_torch_preserved", "native_cuda_probe_passed"))
        and env.get("python_target_executed") == "3.13"
        and isinstance(env.get("python_version"), str) and env["python_version"].startswith("3.13.")
        and env.get("torch_provider") == "system_cuda" and env.get("cpu_only_torch") is False
        and env.get("inference_device") == "cuda", "actual_python313_system_cuda_required")
    names = env.get("gpu_names", [])
    need(isinstance(names, list) and len(names) >= 2
        and all(isinstance(n, str) and re.search(r"(?:^|\W)T4(?:$|\W)", n) for n in names[:2])
        and type(env.get("cuda_device_count")) is int and env["cuda_device_count"] == len(names)
        and env.get("native_cuda_devices_probed") == [0, 1]
        and env.get("two_devices_probed_is_not_a_claim_both_were_used_by_predictor") is True,
        "two_actual_t4_native_cuda_probes_required")
    origins = env.get("module_origins_verified", {})
    need(isinstance(origins, dict) and {"numpy", "polars", "pyarrow", "rdkit", "PIL", "numba",
        "llvmlite", "scipy", "lightgbm", "torch"}.issubset(origins)
        and all(v is True for v in origins.values()), "scientific_module_origins_required")
    versions = env.get("module_versions", {})
    need(versions.get("rdkit") in {"2026.03.3", "2026.3.3"}
        and versions.get("lightgbm") == "4.6.0", "actual_rdkit_lightgbm_pins_required")
    network = report.get("network_guard", {})
    need(network.get("python_ip_network_blocked") is True
        and network.get("platform_internet_off_independently_required") is True
        and network.get("native_network_isolation_verified") is False,
        "honest_python_network_guard_required")
    loading = report.get("production_loading", {})
    need(loading.get("catalogue_mmap") is True and loading.get("catalogue_asset_bytes_copied") == 0
        and type(loading.get("chemistry_workers")) is int and loading["chemistry_workers"] == 4
        and loading.get("chemistry_parallel_backend") == "spawn"
        and loading.get("forward_models_loaded") == ["glacier", "iceberg"]
        and loading.get("fixed_tree_ensemble") == {"lgbm": .5, "catboost": .5}
        and loading.get("distribution_shift_covered_by_outer_cv") is False,
        "actual_four_worker_fivefold_production_loading_required")
    # A reporting-fold PPM calibration is not the all-clean production model.
    # The frozen runtime restores the report through from_report and checks its
    # training manifest. Bind that observed restoration to the sealed asset.
    ppm_description = manifest.get("layout", {}).get("ppm_model", {})
    ppm_rows = [row for row in manifest["files"] if row.get("path") == ppm_description.get("path")]
    ppm = loading.get("ppm_calibration", {})
    need(isinstance(ppm_description, dict) and len(ppm_rows) == 1
        and ppm_description.get("purpose") == "production_all_clean"
        and type(ppm_description.get("molecules")) is int and ppm_description["molecules"] == 250
        and re.fullmatch(r"[0-9a-f]{64}", ppm_description.get("training_manifest_sha256", "")) is not None
        and ppm_description.get("sha256", ppm_rows[0]["sha256"]) == ppm_rows[0]["sha256"]
        and ppm.get("available") is True and ppm.get("purpose") == "production_all_clean"
        and type(ppm.get("molecules")) is int and ppm["molecules"] == 250
        and ppm.get("excluded_folds") == []
        and ppm.get("report_sha256") == ppm_rows[0]["sha256"]
        and ppm.get("training_manifest_sha256") == ppm_description["training_manifest_sha256"],
        "actual_all_clean_250_production_ppm_binding_required")
    catalogue = report.get("catalogue", {})
    need(type(catalogue.get("rows")) is int and catalogue["rows"] == CANDIDATES
        and catalogue.get("folds") == list(range(5)) and catalogue.get("query_fold") is None
        and catalogue.get("usage") == "test_deployment_only"
        and catalogue.get("catalog_manifest_sha256") == manifest["catalog_manifest_sha256"]
        and catalogue.get("embedding_manifest_sha256") == manifest["embedding_manifest_sha256"]
        and catalogue.get("latent_vectors_averaged") is False and catalogue.get("read_only_mmaps") is True,
        "actual_full_catalogue_five_spaces_required")
    for proof in (report.get("bundle_verification", {}), catalogue.get("integrity", {})):
        need(proof.get("policy") == POLICY and proof.get("manifest_sha256") == manifest_sha
            and proof.get("runtime_full_large_asset_sha256_performed") is False
            and proof.get("asset_bytes_copied") == 0
            and proof.get("full_sha_of_bulk_middle_bytes_rechecked_at_runtime") is False
            and proof.get("upload_manifest_claims_full_sha256") is True,
            "actual_manifest_binding_and_honest_partial_integrity_required")
        for key in ("actual_runtime_full_sha_reads", "actual_runtime_full_sha_bytes",
                    "large_asset_edge_checks", "large_asset_edge_bytes_read"):
            need(type(proof.get(key)) is int and proof[key] > 0, "actual_small_sha_and_bulk_edge_checks_required")
    need(report.get("runtime_full_large_asset_sha256_performed") is False,
        "runtime_must_not_claim_fresh_full_bulk_sha")
    neural = report.get("runtime_profiles", [])
    need(isinstance(neural, list) and neural and any(isinstance(p, dict)
        and p.get("actual_cuda") is True and p.get("cuda_device_selected") is True
        and p.get("folds") == list(range(5)) and type(p.get("queries")) is int and p["queries"] == 3
        and type(p.get("query_forward_batches")) is int and p["query_forward_batches"] >= 5
        and type(p.get("candidate_matrix_batches")) is int and p["candidate_matrix_batches"] > 0
        and type(p.get("successful_matrix_query_candidate_pairs")) is int
        and p["successful_matrix_query_candidate_pairs"] > 0
        and type(p.get("actual_unique_scored_pairs")) is int and p["actual_unique_scored_pairs"] > 0
        and p.get("paired_fp32_matmul") is True and p.get("latent_vectors_averaged") is False for p in neural),
        "fresh_actual_three_query_fivefold_cuda_matrix_execution_required")
    pool = report.get("parallel_execution", {}).get("chemistry_pool", {})
    need(type(pool.get("requested_workers")) is int and pool["requested_workers"] == 4
        and type(pool.get("max_workers")) is int and pool["max_workers"] == 4
        and pool.get("start_method") == "spawn" and type(pool.get("tasks_submitted")) is int
        and pool["tasks_submitted"] > 0 and pool.get("tasks_completed") == pool["tasks_submitted"]
        and pool.get("failures") == 0, "actual_completed_four_worker_pool_required")
    rows = {r["path"]: r for r in manifest["files"]}
    profiles = pool.get("worker_initializations", [])
    need(isinstance(profiles, list) and profiles and len(profiles) <= 4,
        "observed_worker_initializations_required")
    pids = []
    for worker in profiles:
        need(type(worker.get("pid")) is int and worker["pid"] > 0
            and worker.get("readonly_mmap") is True and worker.get("cuda_initialized") is False
            and worker.get("python_ip_audit_guard_installed") is True
            and worker.get("module_source_sha256") == rows["src/pipeline/stage4_parallel.py"]["sha256"]
            and worker.get("stage5_initializer_source_sha256") == rows["src/inference/stage5_runtime.py"]["sha256"]
            and worker.get("small_global_routing_arrays_readonly") is True
            and worker.get("global_concatenated_peak_array_created") is False,
            "actual_source_bound_readonly_stage5_workers_required")
        origin = worker.get("module_origin")
        need(isinstance(origin, str) and PurePosixPath(origin).parts[-3:] == ("src", "pipeline", "stage4_parallel.py"),
            "actual_bundled_worker_origin_required")
        pids.append(worker["pid"])
    need(len(set(pids)) == len(pids) and pool.get("actual_initialized_worker_count") == len(pids),
        "actual_distinct_worker_count_required")
    validated = report.get("chemistry_execution_validation", {})
    need(validated.get("validated") is True and validated.get("requested_workers") == 4
        and validated.get("actual_initialized_worker_count") == len(pids)
        and validated.get("tasks_submitted") == pool["tasks_submitted"]
        and validated.get("tasks_completed") == pool["tasks_completed"]
        and validated.get("all_worker_mmaps_readonly") is True
        and validated.get("all_worker_python_ip_guards_installed") is True
        and validated.get("worker_cuda_initialized") is False, "actual_chemistry_validation_required")


def validate_report_pair(main, sample, *, manifest, manifest_sha256, hashes):
    """Pure structural checks; success alone is NOT the final receipt.

    ``validate_public3_outputs`` also checks actual bytes, pinned source/model
    bindings, exact test subset and all ten assertions in independent Py3.13.
    """
    need(main.get("status") == "STAGE5_PUBLIC3_SMOKE_COMPLETED"
        and all(type(main.get(k)) is int for k in ("test_molecules", "actual_inference_molecules", "fallback_molecules"))
        and main.get("test_molecules") == 400 and main.get("actual_inference_molecules") == 3
        and main.get("fallback_molecules") == 397 and main.get("public_commit_shortcut_used") is True
        and main.get("all_current_test_molecules_inferred") is False
        and main.get("actual_test_sha256") == PUBLIC_SHA
        and main.get("actual_full400_runtime_measured") is False
        and main.get("native_hidden_or_full400_success_claimed") is False,
        "public3_main_must_not_claim_full400_or_hidden_success")
    need(sample.get("status") == "STAGE5_FULL_INFERENCE_COMPLETED"
        and all(type(sample.get(k)) is int for k in ("test_molecules", "actual_inference_molecules", "fallback_molecules"))
        and sample.get("test_molecules") == 3 and sample.get("actual_inference_molecules") == 3
        and sample.get("fallback_molecules") == 0 and sample.get("all_current_test_molecules_inferred") is True
        and sample.get("public_commit_shortcut_used") is False,
        "sample_requires_three_actual_full_predictions")
    policy = main.get("smoke_policy", {})
    need(policy == {"format": "casmi26-stage5-public3-doublelock-v1", "public_test_sha256": PUBLIC_SHA,
        "public_hash_matched": True, "rerun_environment_empty": True, "hidden_full_inference_enforced": True,
        "actual_real_predictions": 3, "canonical_fallback_rows": 397}, "exact_public_double_lock_required")
    _ten(main.get("submission_validation"), 400)
    _ten(sample.get("submission_validation"), 3)
    for report in (main, sample):
        _runtime(report, manifest, manifest_sha256)
    inherited = ("execution_environment", "network_guard", "production_loading", "catalogue",
        "feature_contract", "model_score_binding", "parallel_execution", "chemistry_execution_validation",
        "bundle_verification", "stage5_profiles", "runtime_profiles", "feature_algorithm_config")
    need(all(main.get(k) == sample.get(k) for k in inherited), "main_must_inherit_actual_sample_runtime_proofs")
    for key, name in (("sample_report", "stage5_public3/" + REPORT),
                      ("sample_submission", "stage5_public3/submission.csv"),
                      ("sample_test", "stage5_public3/test_first3.parquet")):
        need(main.get(key) == {"path": name, "sha256": hashes[name]}, "sample_artifact_hash_binding_required")
    need(main.get("submission_sha256") == hashes["submission.csv"]
        and sample.get("submission_sha256") == hashes["stage5_public3/submission.csv"]
        and sample.get("actual_test_sha256") == hashes["stage5_public3/test_first3.parquet"],
        "actual_submission_and_sample_test_sha_required")
    elapsed, whole, sample_elapsed = (main.get("elapsed_seconds"), main.get("whole_notebook_elapsed_seconds"),
                                    sample.get("elapsed_seconds"))
    need(all(_finite(v) for v in (elapsed, whole, sample_elapsed))
        and 0 < sample_elapsed <= elapsed <= whole < 9 * 3600
        and main.get("whole_worker_elapsed_seconds") == elapsed
        and main.get("whole_notebook_budget_seconds") == 9 * 3600
        and main.get("actual_full400_within_45_minutes_including_bootstrap") is False,
        "actual_whole_notebook_timing_required")
    for report in (main, sample):
        timing = report.get("timing", {})
        total, loop = report.get("elapsed_seconds"), report.get("inference_loop_elapsed_seconds")
        need(_finite(loop) and 0 < loop <= total and timing.get("measured_molecules") == 3
            and timing.get("measured_total_seconds") == total and timing.get("measured_loop_seconds") == loop
            and timing.get("projection_is_unverified") is True
            and timing.get("actual_full400_within_45_minutes") is False
            and timing.get("projection_causes_error") is False,
            "measured_three_and_unverified_projection_must_stay_separate")
        expected = total - loop + 400 * loop / 3
        need(_finite(timing.get("projected_400_seconds"))
            and math.isclose(timing["projected_400_seconds"], expected, rel_tol=1e-9, abs_tol=1e-7),
            "projection_arithmetic_required")
    expected_whole = main["timing"]["projected_400_seconds"] + whole - elapsed
    need(_finite(main["timing"].get("projected_400_whole_notebook_seconds"))
        and math.isclose(main["timing"]["projected_400_whole_notebook_seconds"], expected_whole,
                         rel_tol=1e-9, abs_tol=1e-7), "whole_notebook_projection_arithmetic_required")
    return {"actual_inference_molecules": 3, "fallback_molecules": 397,
        "whole_notebook_elapsed_seconds": whole, "whole_worker_elapsed_seconds": elapsed,
        "sample_full_inference_elapsed_seconds": sample_elapsed,
        "bootstrap_plus_parent_overhead_seconds": whole - elapsed,
        "bootstrap_overhead_is_not_pure_bootstrap_instrumentation": True,
        "projected_400_seconds": main["timing"]["projected_400_seconds"],
        "projected_400_whole_notebook_seconds": expected_whole,
        "projection_is_unverified": True, "projection_is_not_success_gate": True,
        "actual_full400_runtime_measured": False, "hidden_inference_verified": False,
        "kaggle_submitted": False, "score_observed": False,
        "actual_initialized_chemistry_workers": sample["parallel_execution"]["chemistry_pool"]["actual_initialized_worker_count"]}


_INDEPENDENT = r'''
import hashlib,json,math,sys
from pathlib import Path
arg=json.loads(sys.stdin.read())
if sys.version_info[:2]!=(3,13): raise RuntimeError('actual Python3.13 required')
sys.path.insert(0,arg['project_root'])
import polars as pl
from rdkit import Chem,rdBase
if rdBase.rdkitVersion!='2026.03.3': raise RuntimeError('actual official RDKit required')
from src.inference.submission import validate_submission
from src.pipeline.stage5_features import dataset_feature_contract,validate_score_binding
from src.models.forward_sim_wrapper import WEIGHT_ALLOWLIST,SOURCE_COMMIT,SOURCE_TREE_SHA256
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(v,s):
    if not v:raise RuntimeError(s)
manifest=arg['manifest']; rows={r['path']:r for r in manifest['files']}
output=Path(arg['output_dir']); public=Path(arg['public_test_path']); sample=output/'stage5_public3/test_first3.parquet'
full=pl.read_parquet(public); ids=full['molecule_id'].unique(maintain_order=True).to_list()
need(len(ids)==400 and full.height==1213,'exact public input shape')
first=ids[:3]; expected=full.filter(pl.col('molecule_id').is_in(first)); subset=pl.read_parquet(sample)
need(expected.equals(subset),'actual sample parquet must equal exact public first3 subset')
schema={'molecule_id':pl.String,'smiles':pl.String}
main_csv=output/'submission.csv'; sample_csv=output/'stage5_public3/submission.csv'
main=pl.read_csv(main_csv,schema_overrides=schema); small=pl.read_csv(sample_csv,schema_overrides=schema)
main_validation=validate_submission(main,ids,csv_path=main_csv)
sample_validation=validate_submission(small,first,csv_path=sample_csv)
need(main['molecule_id'].to_list()==ids and small['molecule_id'].to_list()==first,'exact maintained query order')
real={r['molecule_id']:r['smiles'] for r in small.iter_rows(named=True)}
fallback=Chem.MolToSmiles(Chem.MolFromSmiles('CCO'),canonical=True,isomericSmiles=False)
need(fallback=='CCO','official canonical fallback')
need(all(r['smiles']==(real[r['molecule_id']] if r['molecule_id'] in real else fallback)
         for r in main.iter_rows(named=True)),'actual3 preserved and only397 explicit canonical fallback')
report=json.loads((output/'stage5_offline_inference_report.json').read_text()); binding=validate_score_binding(report['model_score_binding'])
need(report['feature_contract']==dataset_feature_contract(),'fresh bound feature schema')
need(binding['reporting_fold'] is None,'production must use all5 folds')
proof=arg['model_provenance']; folds=proof.get('folds',[])
need(len(folds)==5 and {r['fold'] for r in folds}==set(range(5)),'five actual model scopes')
nn={}; cf={}
for row in folds:
    for family,target in (('retriever',nn),('formula',cf)):
        model=row[family]; asset=rows[model['path']]
        need(asset['role']=='model' and asset['sha256']==model['checkpoint_sha256'],'formal model asset SHA')
        target[str(row['fold'])]=asset['sha256']
need(binding['retriever_checkpoints_sha256']==nn and binding['formula_checkpoints_sha256']==cf,'actual NN/CF weight binding')
need(binding['embedding_manifests_sha256']=={str(f):manifest['embedding_manifest_sha256'] for f in range(5)},'fivefold index binding')
config=arg['runtime_config']; expected_calibration={'pos_weight':config.get('fingerprint_pos_weight',30.),'temperature':config.get('fingerprint_temperature',1.)}
need(binding['calibration']==expected_calibration,'actual calibration binding')
if config.get('model_score_binding') is not None:need(binding==config['model_score_binding'],'formal explicit production binding')
forward=arg['forward_config']; need(set(forward['models'])=={'iceberg','glacier'},'both formal forward models')
need(forward.get('source_commit',SOURCE_COMMIT)==SOURCE_COMMIT and forward.get('source_tree_sha256',SOURCE_TREE_SHA256)==SOURCE_TREE_SHA256,'reviewed source identity')
fingerprints={}
for channel,spec in forward['models'].items():
    name=spec['release']; allowed=WEIGHT_ALLOWLIST[name]
    need(allowed['family']==channel and set(spec['checkpoints'])==set(allowed['checkpoints']),'forward released family and roles')
    for role,path in spec['checkpoints'].items():
        need(rows[path]['role']=='model' and rows[path]['sha256']==allowed['checkpoints'][role],'actual approved forward weight asset')
    impl=spec.get('implementation','native');need(impl in ('native','tensor'),'known forward implementation')
    data={'model_name':name,'checkpoints':allowed['checkpoints'],'source_commit':SOURCE_COMMIT,'source_tree_sha256':SOURCE_TREE_SHA256,
          'max_nodes':100,'threshold':0.,'precision':'float32','implementation':impl}
    if impl=='tensor':
        adapter='src/models/stage5_glacier_tensor.py' if channel=='glacier' else 'src/models/stage5_iceberg_tensor.py'
        data['adapter_sha256']=rows[adapter]['sha256'];data['author_loader_sha256']=rows['src/models/stage5_glacier_tensor.py']['sha256']
    fingerprints[channel]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
need(binding['forward_checkpoints_sha256']==fingerprints,'actual forward composite source/weight binding')
need(report['feature_algorithm_config'].get('clean_feature_contract')==dataset_feature_contract(), 'actual clean algorithm contract')
for name,module in list(sys.modules.items()):
    if not (name=='src' or name.startswith('src.')):continue
    origin=getattr(module,'__file__',None)
    if origin is None:continue
    path=Path(origin).resolve();root=Path(arg['project_root']).resolve()
    need(path.is_relative_to(root),'independent scientific import outside pinned tree')
    relative=path.relative_to(root).as_posix()
    need(relative in rows and rows[relative]['role']=='source' and sha(path)==rows[relative]['sha256'],
         'independent transitive scientific import must be manifest-pinned')
print(json.dumps({'independent_controller_validation':True,'python_version':sys.version.split()[0], 'rdkit_version':rdBase.rdkitVersion,
    'main_validation':main_validation,'sample_validation':sample_validation,'actual_test_spectra':full.height,
    'sample_test_spectra':subset.height,'exact_first3_parquet_verified':True,'actual3_predictions_preserved':True,
    'fallback_rows_independently_validated':397,'all_five_nn_cf_and_forward_bindings_verified':True,
    'feature_schema_sha256':binding['feature_schema_sha256'],'model_score_binding_sha256':binding['sha256']},allow_nan=False))
'''


def validate_public3_outputs(output_dir, *, formal_manifest_path, formal_manifest_sha256,
                            public_test_path, project_root, validator_python):
    """Validate only local actual output files; no API/network/model inference.

    ``project_root`` must contain the manifest-pinned scientific source tree.
    ``formal_manifest_path.parent`` supplies its pinned small deployment JSONs.
    Large checkpoints and catalogue middle bytes are not rehashed here.
    """
    manifest_path = _regular(formal_manifest_path)
    need(re.fullmatch(r"[0-9a-f]{64}", formal_manifest_sha256 or "") is not None
        and digest(manifest_path) == formal_manifest_sha256, "actual_pinned_formal_manifest_required")
    manifest = _json(manifest_path)
    need(manifest.get("format") == "casmi26-stage5-loose-offline-v1"
        and manifest.get("release_stage") == "formal" and manifest.get("formal_release_evidence_verified") is True
        and manifest.get("python_target") == "3.13" and manifest.get("rdkit_version") == "2026.03.3"
        and manifest.get("torch_provider") == "system_cuda" and manifest.get("model_scope") == "5fold_ensemble"
        and type(manifest.get("candidate_count")) is int and manifest["candidate_count"] == CANDIDATES
        and manifest.get("integrity_policy") == POLICY
        and manifest.get("full_sha256_per_asset_performed_at_build") is True
        and manifest.get("runtime_full_large_asset_sha256_required") is False
        and manifest.get("large_asset_bytes_copied_at_runtime") == 0,
        "actual_stage5_formal_full_catalogue_manifest_required")
    files = manifest.get("files", [])
    need(isinstance(files, list) and files and all(isinstance(r, dict) for r in files), "formal_asset_inventory_required")
    paths = [r.get("path") for r in files]
    need(all(isinstance(p, str) for p in paths) and len(set(paths)) == len(paths), "unique_formal_asset_paths_required")
    rows = {r["path"]: r for r in files}
    for row in files:
        p = PurePosixPath(row["path"])
        need(p.as_posix() == row["path"] and not p.is_absolute() and "\\" not in row["path"]
            and all(x not in {".", ".."} for x in p.parts)
            and type(row.get("size_bytes")) is int and row["size_bytes"] >= 0
            and re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", "")) is not None,
            "safe_hashed_formal_asset_inventory_required")
    # The independent validation program imports only pinned science; checking
    # every small source row also prevents a transitive import drift.
    sources = [r for r in files if r.get("role") == "source"]
    need(sources and {"src/inference/submission.py", "src/pipeline/stage5_features.py",
        "src/models/forward_sim_wrapper.py", "src/pipeline/stage4_parallel.py", "src/inference/stage5_runtime.py"}.issubset(rows),
        "formal_scientific_source_inventory_required")
    source_before = {}
    for row in sources:
        path = _safe(project_root, row["path"])
        need(path.stat().st_size == row["size_bytes"] and digest(path) == row["sha256"], "local_validator_science_sha_mismatch")
        source_before[row["path"]] = row["sha256"]
    layout = manifest.get("layout", {})
    documents = {}
    for role in ("model_provenance", "runtime_config", "forward_config"):
        name = layout.get(role)
        need(isinstance(name, str) and name in rows, "formal_deployment_document_required")
        row, path = rows[name], _safe(manifest_path.parent, name)
        need(path.stat().st_size == row["size_bytes"] and digest(path) == row["sha256"], "actual_formal_deployment_json_sha_required")
        documents[role] = _json(path)
    outputs = {name: _safe(output_dir, name) for name in ARTIFACTS}
    hashes = {name: digest(path) for name, path in outputs.items()}
    public_path = _regular(public_test_path)
    need(digest(public_path) == PUBLIC_SHA, "actual_official_public_placeholder_sha_required")
    main, sample = _json(outputs[REPORT]), _json(outputs["stage5_public3/" + REPORT])
    structural = validate_report_pair(main, sample, manifest=manifest,
        manifest_sha256=formal_manifest_sha256, hashes=hashes)
    arguments = {"manifest": manifest, "output_dir": str(Path(output_dir).resolve()),
        "public_test_path": str(public_path.resolve()), "project_root": str(Path(project_root).resolve()), **documents}
    result = subprocess.run([str(validator_python), "-I", "-B", "-c", _INDEPENDENT],
        input=json.dumps(arguments, allow_nan=False), capture_output=True, text=True, timeout=300, check=False)
    need(result.returncode == 0, "independent_python313_validation_failed_rc_" + str(result.returncode)
        + "_stderr_sha256_" + hashlib.sha256(result.stderr.encode()).hexdigest())
    try:
        independent = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise ValidationRejected("independent_validator_json_required") from None
    need(independent.get("independent_controller_validation") is True
        and independent.get("all_five_nn_cf_and_forward_bindings_verified") is True,
        "independent_actual_content_validation_required")
    need(independent["main_validation"] == main["submission_validation"]
        and independent["sample_validation"] == sample["submission_validation"]
        and independent["actual_test_spectra"] == main.get("test_spectra")
        and independent["sample_test_spectra"] == sample.get("test_spectra"),
        "reported_checks_must_equal_independent_actual_checks")
    need(all(digest(path) == hashes[name] for name, path in outputs.items())
        and digest(public_path) == PUBLIC_SHA and digest(manifest_path) == formal_manifest_sha256
        and all(digest(_safe(project_root, p)) == h for p, h in source_before.items()),
        "artifacts_inputs_or_validator_source_changed_during_validation")
    for role in documents:
        name = layout[role]
        need(digest(_safe(manifest_path.parent, name)) == rows[name]["sha256"], "deployment_document_changed_during_validation")
    logs = []
    log_events = []
    for path in sorted(Path(output_dir).rglob("*.log")):
        _regular(path, maximum=8 * 1024 * 1024)
        logs.append({"path": path.relative_to(output_dir).as_posix(), "sha256": digest(path), "size_bytes": path.stat().st_size})
        log_events.extend(_native_log_events(path.read_text(errors="replace")))
    if logs:
        need(any(e.get("event") == "stage5_bootstrap"
            and e.get("large_catalogue_sha_reads") == 0 and e.get("catalogue_bytes_copied") == 0
            and type(e.get("missing_dependency_wheels_installed")) is int
            and e["missing_dependency_wheels_installed"] >= 0
            and e.get("system_cuda_torch_preserved_by_policy") is True for e in log_events),
            "downloaded_log_requires_actual_bootstrap_event")
        need(any(e.get("event") == "stage5_public3_real_cuda" and e.get("cuda_available") is True
            and e.get("gpu_names") == main["execution_environment"]["gpu_names"]
            and e.get("system_cuda_torch_preserved") is True
            and e.get("actual_inference_molecules_planned") == 3 for e in log_events),
            "downloaded_log_requires_actual_t4_public3_event")
        need(any(e.get("status") == "STAGE5_PUBLIC3_SMOKE_COMPLETED"
            and e.get("actual_inference_molecules") == 3 and e.get("fallback_molecules") == 397
            and e.get("whole_notebook_seconds") == main["whole_notebook_elapsed_seconds"]
            and e.get("performance_projection_is_not_a_success_gate") is True for e in log_events),
            "downloaded_log_requires_final_measured_public3_event")
    return {"format": "casmi26-stage5-public3-controller-verification-v1", "status": "PUBLIC3_ACTUAL_OUTPUTS_VERIFIED",
        "validated": True,
        "formal_manifest_sha256": formal_manifest_sha256, "candidate_count": CANDIDATES,
        "actual_public_test_sha256": PUBLIC_SHA, "files": [{"path": name, "sha256": hashes[name],
        "size_bytes": path.stat().st_size} for name, path in sorted(outputs.items())],
        "downloaded_logs": logs, "log_availability_is_not_inference_proof": True,
        "runtime_bulk_sha_not_independently_rechecked": True,
        "small_deployment_documents_and_scientific_source_sha_verified": True,
        "actual_manifest_asset_count": len(files), "actual_scientific_source_asset_count": len(sources),
        "actual_scientific_source_inventory_sha256": hashlib.sha256(json.dumps(
            source_before, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "native_hidden_or_full400_success_claimed": False,
        **structural, "independent_validation": independent}
