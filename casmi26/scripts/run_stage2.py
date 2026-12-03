#!/usr/bin/env python3
"""Real-data Stage 2: 30-molecule smoke, isolated five-fold ablations and tuning."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
import gc
import ctypes
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
import optuna
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from src.pipeline.stage2 import DEFAULT_CONFIG, configuration, collect_molecule_features, rank_feature_candidates, OBSERVED_COLUMNS
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.retrieval.spectral_library import SpectrumLibrary
from src.utils.artifacts import sha256_file
from src.utils.runtime import run_guarded

VARIANTS = ("cosine_single", "entropy_single", "entropy_multi", "entropy_multi_analog")


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v), allow_nan=False)+"\n")
    temp.replace(path)


def nested_reference_mask(outer_mask, inner_mask, outer_validation_rows=None):
    outer,inner=np.asarray(outer_mask),np.asarray(inner_mask)
    if outer.dtype != bool or inner.dtype != bool or outer.shape != inner.shape:
        raise ValueError("Nested reference masks must be aligned boolean arrays")
    result=outer & inner
    if outer_validation_rows is not None:
        excluded=np.asarray(outer_validation_rows)
        if excluded.dtype != bool or excluded.shape != outer.shape:
            raise ValueError("Outer validation mask must align with index rows")
        result &= ~excluded
    return result


def load_query_spectra(raw_train, selected_ids):
    selected = pa.array(sorted(set(selected_ids)), type=pa.int64())
    columns = [c for c in OBSERVED_COLUMNS if c in pq.read_schema(raw_train).names]
    assert not ({"normalized_smiles", "inchikey14", "molecular_formula", "precursor_error_ppm", "exact_neutral_mass"} & set(columns))
    result, offset = {}, 0
    for batch in pq.ParquetFile(raw_train).iter_batches(columns=columns, batch_size=8192):
        ids = pa.array(np.arange(offset, offset+len(batch), dtype=np.int64))
        mask = pc.is_in(ids, value_set=selected)
        retained = batch.filter(mask)
        kept_ids = pc.filter(ids, mask).to_pylist()
        result.update(zip(kept_ids, retained.to_pylist()))
        offset += len(batch)
    if len(result) != len(selected):
        raise AssertionError("Missing query raw rows")
    # Full-file Parquet decoding can leave large allocator arenas resident even
    # though only a small set of observed query rows survives. Release those
    # temporary buffers before spectral search or additional fold workers.
    batch = retained = mask = ids = None
    gc.collect()
    pa.default_memory_pool().release_unused()
    try:
        trim=getattr(ctypes.CDLL(None),"malloc_trim",None)
        if trim is not None: trim(0)
    except OSError:
        pass
    return result


def metrics(details):
    n = len(details)
    return {"n_molecules": n, "mrr_at_25": sum(d["rr"] for d in details)/n if n else None,
            "recall_at_1": sum(d["rank"] == 1 for d in details)/n if n else None,
            "recall_at_25": sum(d["rank"] is not None for d in details)/n if n else None}


def evaluate(records, config, variant):
    """Score the exact serialized guesses with the official literal decoder.

    Legacy cached identities remain useful for CV grouping/reference masks but
    must never decide a hit. The official decoder caches by input SMILES, so
    repeated Optuna trials do not repeat tautomer enumeration. Invalid strings
    and duplicate identities retain their original positions in this ranking.
    """
    details = []
    for row in records:
        truth_key = canonicalize_smiles_to_ik14(row["truth_smiles"])
        if not truth_key:
            raise ValueError("Ground-truth SMILES has no valid official identity")
        candidates = rank_feature_candidates(row["features"], config=config, variant=variant)
        rank = next((i for i, candidate in enumerate(candidates, 1)
                     if canonicalize_smiles_to_ik14(candidate.get("smiles")) == truth_key), None)
        details.append({"fold": row["fold"], "class": row["class"], "rank": rank, "rr": 1/rank if rank else 0.})
    return details


def tune(records, trials, seed):
    if not records or trials < 1:
        return configuration(), {"class1_molecules": len(records), "trials": 0}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def make_config(values):
        cfg = configuration(); w = cfg["weights"]
        entropy = values["entropy"]; loss = values["loss"]
        total = entropy+loss+values["cosine"]
        w.update(entropy=entropy/total, neutral_loss_entropy=loss/total, sqrt_cosine=values["cosine"]/total,
                 instrument_match=values["instrument"], adduct_match=values["adduct"], energy_match=values["energy"],
                 max_aggregation_weight=values["max_aggregation"], top3_aggregation_weight=0.)
        # Analog promotion remains fixed; only exact retrieval is tuned on Class 1.
        cfg["analog_weight"] = .7
        return cfg
    def objective(trial):
        values = {"entropy": trial.suggest_float("entropy", .2, 1.),
                  "loss": trial.suggest_float("loss", 0., .8), "cosine": trial.suggest_float("cosine", .01, .8),
                  "instrument": trial.suggest_float("instrument", 0., .15),
                  "adduct": trial.suggest_float("adduct", 0., .2), "energy": trial.suggest_float("energy", 0., .1),
                  "max_aggregation": trial.suggest_float("max_aggregation", 0., .8)}
        return metrics(evaluate(records, make_config(values), "entropy_multi"))["mrr_at_25"]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return make_config(study.best_params), {"class1_molecules":len(records), "trials":trials,
        "tuning_mrr_at_25":study.best_value, "params":study.best_params,
        "note":"Tuning objective only; never report as a held-out validation score."}


def run(args):
    started = time.monotonic()
    stage1 = json.loads((PROJECT/"experiments/cv_protocol_summary.json").read_text())
    if not stage1.get("all_required_checks_verified") or stage1.get("synthetic"):
        raise RuntimeError("Stage 1 official five-fold protocol must be complete")
    config = configuration()
    report_dir = PROJECT/"reports"/args.run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    storage = args.storage_root/args.run_id; storage.mkdir(parents=True, exist_ok=True)
    library = SpectrumLibrary(args.index)
    feature_sources=sorted({p for name in ("analog","retrieval","pipeline") for p in (PROJECT/"src"/name).rglob("*.py")}
        | {PROJECT/"src/chemistry"/name for name in ("mass_triangulation.py","mol_utils.py","adducts.py")}
        | {PROJECT/"src/data/spectra.py"})
    signature = {"feature_source_sha256":{str(p.relative_to(PROJECT)):sha256_file(p) for p in feature_sources},
                 "index_manifest_sha256":sha256_file(args.index/"manifest.json"),
                 "cv_summary_sha256":sha256_file(PROJECT/"experiments/cv_protocol_summary.json"),
                 "config":config,"smoke":args.smoke_test}
    if (storage/"signature.json").exists():
        if json.loads((storage/"signature.json").read_text()) != signature:
            raise RuntimeError("Private feature cache provenance changed; use a new run ID")
    write_json(storage/"signature.json", signature)
    selections, all_query_ids = [], []
    for fold in stage1["folds"]:
        if args.fold is not None and fold["fold"] != args.fold:
            continue
        folder=args.storage_root.parent/"cv_splits"/f"fold_{fold['fold']}"
        truth=pl.read_parquet(folder/"ground_truth.parquet").to_dicts()
        if args.smoke_test:
            rng=np.random.default_rng(42+fold["fold"])
            chosen=[]
            for category in (1,2,3):
                rows=[r for r in truth if r["novelty_class"]==category]
                rng.shuffle(rows); chosen.extend(rows[:2])
            truth=chosen
        query=pl.read_parquet(folder/"query_indices.parquet").filter(pl.col("molecule_id").is_in([r["molecule_id"] for r in truth]))
        all_query_ids.extend(query["row_id"].to_list())
        selections.append((fold["fold"],folder,truth,query))
    spectra=load_query_spectra(args.raw_train,all_query_ids)
    print(f"Stage 2: loaded {len(spectra)} observed query spectra; {sum(len(t) for _,_,t,_ in selections)} molecules",flush=True)
    records=[]; fold_masks={}; fold_candidate_keys={}; query_groups={}
    for fold,folder,truth,query in selections:
        ids=pl.read_parquet(folder/"reference_indices.parquet")["row_id"].to_numpy()
        allowed=library.prepare_reference_mask(ids)
        candidate_keys=set(pl.read_parquet(folder/"candidate_structures.parquet",columns=["tautomer_inchikey14"])["tautomer_inchikey14"])
        fold_masks[fold]=allowed; fold_candidate_keys[fold]=candidate_keys
        by_molecule=defaultdict(list)
        for row in query.to_dicts(): by_molecule[row["molecule_id"]].append(spectra[row["row_id"]])
        query_groups[fold]=by_molecule
        for row in truth:
            cache=storage/f"fold_{fold}"/(row["molecule_id"]+".json")
            if cache.exists(): features=json.loads(cache.read_text())
            else:
                features=collect_molecule_features(by_molecule[row["molecule_id"]],library,allowed,
                    candidate_keys=candidate_keys,config=config,enable_analog=True)
                write_json(cache,features)
            records.append({"fold":fold,"molecule_id":row["molecule_id"],"class":int(row["novelty_class"]),
                            "truth_key":row["tautomer_inchikey14"],
                            "truth_smiles":row["normalized_smiles"],"features":features})
            if len(records)%10==0: print(f"Stage 2 features: {len(records)}/{sum(len(t) for _,_,t,_ in selections)} [{time.monotonic()-started:.1f}s]",flush=True)
    if args.features_only:
        print(json.dumps({"status":"features_cached","fold":args.fold,"molecules":len(records),
                          "elapsed_seconds":time.monotonic()-started}),flush=True)
        return {"status":"features_cached"}
    fold_configs,tuning={},{}
    # Changing coordinator isolation logic must not reuse an older nested cache.
    nested_namespace="nested_outer_molecules_removed_v2_"+sha256_file(Path(__file__))[:16]
    for fold in range(5):
        training=[]
        outer_keys={r["truth_key"] for r in records if r["fold"]==fold}
        outer_validation_rows=library.metadata["tautomer_inchikey14"].is_in(outer_keys).to_numpy()
        for inner in range(5):
            if inner==fold: continue
            allowed=nested_reference_mask(fold_masks[fold],fold_masks[inner],outer_validation_rows)
            assert not np.any(allowed & outer_validation_rows)
            keys=(fold_candidate_keys[fold] & fold_candidate_keys[inner])-outer_keys
            for row in (r for r in records if r["fold"]==inner and r["class"]==1):
                cache=storage/nested_namespace/f"outer_{fold}"/(row["molecule_id"]+".json")
                if cache.exists(): features=json.loads(cache.read_text())
                else:
                    features=collect_molecule_features(query_groups[inner][row["molecule_id"]],library,allowed,
                        candidate_keys=keys,config=config,enable_analog=False)
                    write_json(cache,features)
                training.append({**row,"features":features})
        fold_configs[fold],tuning[fold]=tune(training,args.trials,42+fold)
        tuning[fold]["excluded_reporting_fold"]=fold
        tuning[fold]["outer_and_inner_reference_and_candidate_intersections"]=True
        tuning[fold]["all_outer_validation_molecules_absent_from_tuning_references"]=True
        print(f"Nested tuning complete: reporting fold {fold}, Class 1 tuning molecules {len(training)}",flush=True)
    result={"status":"STAGE2_SMOKE_COMPLETED" if args.smoke_test else "STAGE2_LOCAL_CV_COMPLETED",
        "run_id":args.run_id,"date_asia_shanghai":"2026-12-04","synthetic":False,"smoke":args.smoke_test,
        "molecules":len(records),"query_spectra":len(spectra),"elapsed_seconds":time.monotonic()-started,
        "runtime_scope":"This coordinator invocation, including cache loading and nested tuning; initial feature generation may have run in separate bounded-memory workers.",
        "protocol":"Nested reference isolation: outer and inner reference masks/candidate sets intersect for every tuning query, then all outer validation molecules (including Class 1 references) are removed. Only other-fold Class 1 labels tune exact fusion. Outer scoring still permits its independent Class 1 references under Stage 1 policy.",
        "nested_protocol_version":2,
        "generated_candidates_policy":"All parents/reference/database candidates follow the Stage 1 masks. Fixed-rule products are de novo predictions; no held-out label/blocklist is consulted to generate or remove predictions.",
        "np_prior":"Explicit untrained structure-only chemistry heuristic; no proprietary model.",
        "cv_assertions_from_stage1":True,"stage1_summary_sha256":signature["cv_summary_sha256"],
        "tuning":tuning,"optuna_trials_per_fold":args.trials,"ablations":{},"leaderboard_score":None,
        "evaluation_source_sha256":sha256_file(Path(__file__)),
        "scoring_identity":"Actual final candidate SMILES and ground_truth.normalized_smiles decoded with the literal official metric-v14 Canonicalize operation and its SMILES LRU cache. Legacy truth_key is used only for grouping and masks; invalid/duplicate guesses retain their original ranks.",
        "notes":"Local novelty proxy scores do not establish a public LB target or hidden-set performance. No external NIST assets used."}
    for variant in VARIANTS:
        details=[]
        for fold in range(5): details.extend(evaluate([r for r in records if r["fold"]==fold],fold_configs[fold],variant))
        result["ablations"][variant]={"overall":metrics(details),"by_class":{f"class_{c}":metrics([d for d in details if d["class"]==c]) for c in (1,2,3)},
            "folds":[{"fold":f,**metrics([d for d in details if d["fold"]==f])} for f in range(5)]}
    fixed=evaluate(records,configuration(),"entropy_multi_analog")
    result["fixed_default_weights_control"]={"overall":metrics(fixed),"by_class":{f"class_{c}":metrics([d for d in fixed if d["class"]==c]) for c in (1,2,3)}}
    result["candidate_diagnostics"]={
        "molecules_with_generated_candidates":sum(bool(r["features"]["generated"]) for r in records),
        "generated_candidates_total":sum(len(r["features"]["generated"]) for r in records),
        "constant_fallback_molecules":sum(rank_feature_candidates(r["features"],config=fold_configs[r["fold"]])[0].get("candidate_origin")=="constant_last_resort_fallback" for r in records)}
    cache_files=list(storage.glob("fold_*/cv*.json"))
    if cache_files:
        result["feature_cache_write_span_seconds"]=max(p.stat().st_mtime for p in cache_files)-min(p.stat().st_mtime for p in cache_files)
    write_json(report_dir/"stage2_cv_results.json",result)
    write_json(storage/"fold_configs.json",fold_configs)
    if not args.smoke_test:
        production,production_tuning=tune([r for r in records if r["class"]==1],args.trials,142)
        preference=("entropy_single","cosine_single","entropy_multi","entropy_multi_analog")
        selected=max(preference,key=lambda name:result["ablations"][name]["overall"]["mrr_at_25"])
        production["variant"]=selected
        result["production_variant"]=selected
        write_json(PROJECT/"configs/stage2.json",{"pipeline_config":production,"inference":{"max_runtime_seconds":30600},
                   "selection":"Highest reported nested OOF MRR among the four prespecified ablations; prefer simple entropy on exact ties. Production exact fusion weights separately tune on all OOF Class 1; analog weight remains fixed.","production_tuning":production_tuning})
        write_json(report_dir/"stage2_cv_results.json",result)
    print(json.dumps({"status":result["status"],"molecules":len(records),"ablations":{v:r["overall"] for v,r in result["ablations"].items()}},indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root",type=Path,default=Path("/workspace/casmi26-artifacts/stage2"))
    parser.add_argument("--raw-train",type=Path,default=Path("/workspace/kaggle/enveda-casmi-2026/data/train.parquet"))
    parser.add_argument("--index",type=Path,default=Path("/workspace/casmi26-artifacts/stage2/index"))
    parser.add_argument("--run-id",default="stage2-20261204")
    parser.add_argument("--smoke-test",action="store_true")
    parser.add_argument("--trials",type=int,default=24)
    parser.add_argument("--fold",type=int,choices=range(5),help="Cache one fold in an isolated worker")
    parser.add_argument("--features-only",action="store_true",help="Cache features without tuning/reporting")
    args=parser.parse_args()
    if args.fold is not None and not args.features_only:
        parser.error("--fold requires --features-only; reporting must cover all five folds")
    run_guarded(lambda:run(args),repo_root=PROJECT.parent,error_log=PROJECT/"logs/stage2_error.log")


if __name__=="__main__":main()
