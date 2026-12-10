"""Prepare private ranker query partitions and concrete upstream identity receipts.

No checkpoints are deserialized. Stage5 audit/report/index/cache bytes are bound
by the existing GREEN receipt. Legacy grouping keys are retained for audit but
training receipts use freshly computed exact competition identities.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ablate_stage5 import FrozenRuntime,OwnStage5Scorer,RAW_SHA,REUSE_SHA,checked,choose_views,digest,fixed_path,map_query_folds,read_json

_KEY=re.compile(r"[A-Z]{14}")
_worker=None


def write_json(path,document):
    Path(path).write_text(json.dumps(document,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def event(name,**values):
    print(json.dumps(dict(event=name,**values),sort_keys=True,allow_nan=False),flush=True)


def identity_list(path,expected):
    values=read_json(checked(path,expected))
    if (not isinstance(values,list) or len(set(values))!=len(values)
            or any(not isinstance(v,str) or not _KEY.fullmatch(v) for v in values)):
        raise ValueError("unique canonical InChIKey14 JSON list required")
    return set(values)


def deterministic_fit(keys,key_fold,polarity,excluded,*,maximum=650,minimum=500,seed=20261210):
    eligible=set(keys)-set(excluded)
    if len(eligible)<minimum:
        raise ValueError("too few independent ranker-fit query identities")
    if maximum<minimum:
        raise ValueError("maximum fit queries is below minimum")
    strata=defaultdict(list)
    for key in eligible:
        strata[(int(key_fold[key]),polarity[key])].append(key)
    for label,group in strata.items():
        group.sort(key=lambda key:hashlib.sha256(f"{seed}:ranker_fit:{key}".encode()).digest())
        strata[label]=deque(group)
    chosen=[]
    active=sorted(strata)
    while active and len(chosen)<maximum:
        next_active=[]
        for label in active:
            chosen.append(strata[label].popleft())
            if strata[label]:next_active.append(label)
            if len(chosen)==maximum:break
        active=next_active
    if set(chosen)&set(excluded):raise AssertionError("fit query exclusion failure")
    return sorted(chosen)


def initialize_identity_worker():
    global _worker
    from prepare_isomers import Canonicalizer
    _worker=Canonicalizer()


def canonical_batch(smiles):
    result=[]
    for text in smiles:
        if len(_worker.cache)>=4096:_worker.cache.clear()
        result.append((text,_worker(text).candidate_id))
    return result


def canonical_identities(smiles,workers):
    ordered=sorted(smiles)
    batches=(ordered[offset:offset+128] for offset in range(0,len(ordered),128))
    result={}
    if workers==1:
        initialize_identity_worker()
        for batch in batches:result.update(canonical_batch(batch))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=initialize_identity_worker) as pool:
            pending=deque()
            for batch in batches:
                pending.append(pool.submit(canonical_batch,batch))
                if len(pending)>=workers*2:result.update(pending.popleft().result())
            while pending:result.update(pending.popleft().result())
    return result



def verified_identity_lookup(directory,expected_sha,metadata_sha,source_root,required_smiles,workers):
    import pyarrow.parquet as pq
    directory=Path(directory)
    manifest=read_json(checked(directory/"manifest.json",expected_sha))
    expected={"version":1,"identity_method":"official-v14-remove-stereo-Canonicalize-original-string-v1",
        "rdkit_version":"2026.03.3","metadata_sha256":metadata_sha,
        "official_identity_source_sha256":"43737fa657222b9bc05ba881ac01780f238a008a94e2c6af6e13cf6c80922c7b",
        "cache_implementation_sha256":"46e1614d82782942d13050daebdcaba7db0293edb091aadfc4296a79e87548d7",
        "learned_features":False,"fold_roles_used":False}
    if any(manifest.get(k)!=v for k,v in expected.items()):raise ValueError("mechanical identity cache method/source binding mismatch")
    checked(fixed_path(source_root,"src/data/stage3_identity_cache.py"),expected["cache_implementation_sha256"])
    data=checked(directory/"identities.parquet",manifest["identities_sha256"])
    if data.stat().st_size!=manifest["identities_size_bytes"]:raise ValueError("identity cache size mismatch")
    result={};seen=set();count=0
    for batch in pq.ParquetFile(data).iter_batches(columns=["normalized_smiles","official_key","status"],batch_size=65536):
        for row in batch.to_pylist():
            text=row["normalized_smiles"];count+=1
            if text in seen:raise ValueError("identity cache repeated source SMILES")
            seen.add(text)
            if text in required_smiles:
                key=row["official_key"]
                if row["status"]!="ok" or not isinstance(key,str) or not _KEY.fullmatch(key):raise ValueError("required training structure invalid in cache")
                result[text]=key
    if count!=manifest["rows"]:raise ValueError("identity cache row count mismatch")
    missing=set(required_smiles)-result.keys()
    if missing:result.update(canonical_identities(missing,workers))
    return result,{"manifest_sha256":expected_sha,"identities_sha256":manifest["identities_sha256"],
        "cache_implementation_sha256":expected["cache_implementation_sha256"],"required_smiles":len(required_smiles),
        "cached_required_smiles":len(required_smiles)-len(missing),"exact_fallback_smiles":len(missing)}


def fold_training_sets(smiles_memberships,official_by_smiles):
    result={fold:set() for fold in range(5)}
    for smiles,mask in smiles_memberships.items():
        key=official_by_smiles[smiles]
        if not isinstance(key,str) or not _KEY.fullmatch(key):raise ValueError("invalid exact training identity")
        for fold in range(5):
            if mask&(1<<fold):result[fold].add(key)
    return result


def assert_query_isolation(partitions,fold_map,training_sets,negphys_keys):
    fit,tune,assess=(set(partitions[name]) for name in ("ranker_fit","tuning","assessment"))
    if fit&tune or fit&assess or tune&assess:raise ValueError("ranker query partitions overlap")
    if fit&set(negphys_keys):raise ValueError("ranker fit overlaps NegPhys training identities")
    if (tune|assess)&set(negphys_keys):raise ValueError("NegPhys training leaked protected holdout")
    for key in fit|tune|assess:
        if key not in fold_map or key in training_sets[int(fold_map[key])]:
            raise ValueError("query identity appears in its chosen Stage5 fold training set")


def mode_from_view(view):
    state=tuple(float(x) for x in np.asarray(view["metadata"])[:2])
    if state==(1.,0.):return 1
    if state==(0.,1.):return -1
    raise ValueError("cache has unknown observed query polarity")


def observed_record(key,row_id,header,view,runtime,official_key):
    if official_key!=key:raise ValueError("CV query row official identity disagrees with ground truth")
    if not isinstance(header.get("instrument_type"),str) or not header["instrument_type"].strip():
        raise ValueError("actual query instrument_type is missing")
    energy=header.get("collision_energy_ev")
    if (not isinstance(energy,(list,tuple)) or not energy
            or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in energy)):
        raise ValueError("actual query collision energy list is missing or invalid")
    adduct=header.get("adduct")
    if not isinstance(adduct,str) or not adduct.strip():raise ValueError("actual query adduct missing")
    # Source cleaning already supplies canonical adducts. Altering its string
    # changes the trained circular metadata hash, so preserve it exactly.
    runtime.adducts.parse_adduct(adduct)
    mode=mode_from_view(view)
    if int(np.sign(runtime.adducts.parse_adduct(adduct).charge))!=mode:
        raise ValueError("observed query adduct and polarity disagree")
    expected=runtime.metadata_features(header)
    if not np.array_equal(expected,np.asarray(view["metadata"])):
        raise ValueError("clean metadata and observed cache 8D encoding disagree")
    mz=np.asarray(view["mz"]);intensity=np.asarray(view["intensity"])
    precursor=float(view["precursor_mz"])
    if (mz.ndim!=1 or not len(mz) or mz.shape!=intensity.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or np.any(mz<=0) or np.any(intensity<0)
            or not math.isfinite(precursor) or precursor<=0):raise ValueError("invalid observed query spectrum")
    return {"molecule_id":key,"spectrum_id":f"official_cv_row_{row_id}","row_id":int(row_id),
        "mzs":mz.tolist(),"intensities":intensity.tolist(),"precursor_mz":precursor,
        "adduct":adduct,"polarity":mode,"ionization_mode":header["ionization_mode"],
        "instrument_type":header["instrument_type"],"collision_energy_ev":list(energy)}


def read_training_indices(root,fold,audit,provenance,verified,cache_rows,membership):
    import pyarrow.parquet as pq
    expected=f"cv_splits/fold_{fold}/train_indices.parquet"
    declared=Path(audit["training_indices_path"])
    actual=fixed_path(root,expected)
    if declared.is_absolute():
        if declared.resolve()!=actual.resolve():raise ValueError("audited training path does not match current fold")
    elif declared.as_posix()!=expected:raise ValueError("unexpected audited training indices path")
    path=checked(actual,audit["train_indices_sha256"])
    if (provenance.get("train_indices_sha256")!=audit["train_indices_sha256"]
            or provenance.get("metadata_sha256")!=verified["processed/clean_train_meta.parquet"]
            or audit.get("metadata_sha256")!=provenance.get("metadata_sha256")
            or provenance.get("raw_train_sha256")!=RAW_SHA
            or provenance.get("observed_cache_manifest_sha256")!=verified["stage3/observed_cache/manifest.json"]
            or provenance.get("excluded_training_folds")!=[fold]):
        raise ValueError("Stage5 training provenance differs from concrete data/fold receipts")
    seen=np.zeros(cache_rows,dtype=bool);count=0
    for batch in pq.ParquetFile(path).iter_batches(columns=["row_id"],batch_size=65536):
        column=batch.column(0)
        if column.null_count or column.type not in (__import__('pyarrow').int64(),__import__('pyarrow').int32()):
            raise ValueError("training row IDs must be non-null integers")
        ids=column.to_numpy(zero_copy_only=False)
        if (np.any(ids<0) or np.any(ids>=cache_rows) or len(np.unique(ids))!=len(ids)
                or np.any(seen[ids])):raise ValueError("duplicate/out-of-range training row IDs")
        seen[ids]=True;membership[ids]|=np.uint8(1<<fold);count+=len(ids)
    if count==0:raise ValueError("empty fold training index")
    return {"train_indices_sha256":audit["train_indices_sha256"],"train_rows":count}


def run(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    started=time.monotonic();root=Path(args.root).resolve();prepared=Path(args.prepared_dir).resolve()
    output=Path(args.output_dir).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError("private partitions must be outside source repository")
    if output.exists():raise FileExistsError("partition output directory must be NEW")
    runtime=FrozenRuntime(args.source_root)
    scorer=OwnStage5Scorer(root,args.source_root,args.reuse_report,device="cpu",runtime=runtime)
    meta=read_json(checked(prepared/"metadata.json",args.prepared_metadata_sha256))
    if meta.get("source",{}).get("sha256")!=RAW_SHA or meta["source"].get("sha256_verified") is not True:
        raise ValueError("prepared official source is not verified")
    holdout_path=checked(prepared/"holdout_manifest.json",meta["files"]["holdout_manifest.json"]["sha256"])
    holdout=read_json(holdout_path);tune,assessment=set(holdout["tuning"]),set(holdout["assessment"])
    if len(tune)!=125 or len(assessment)!=125 or tune&assessment:raise ValueError("locked NP250 split must be 125/125")
    negphys=identity_list(args.negphys_training_identities,args.negphys_training_identities_sha256)
    np_report=read_json(checked(args.negphys_training_report,args.negphys_training_report_sha256))
    identity_receipt=np_report.get("training_identity_manifest",{})
    if (identity_receipt.get("sha256")!=args.negphys_training_identities_sha256 or identity_receipt.get("count")!=len(negphys)
            or np_report.get("official_input_sha256")!=RAW_SHA
            or np_report.get("prepared_metadata_sha256")!=args.prepared_metadata_sha256):
        raise ValueError("NegPhys selected training identity list/report/source mismatch")
    if negphys&(tune|assessment):raise ValueError("NegPhys identity list contains protected holdout")
    cache_name="stage3/observed_cache/manifest.json"
    checked(fixed_path(root,cache_name),scorer.verified[cache_name])
    store=runtime.store_class(root/"stage3/observed_cache",verify_hashes=True)
    membership=np.zeros(store.manifest["rows"],dtype=np.uint8)
    truths={};queries={};fold_bindings={};identity_cache_hashes=set()
    for fold in range(5):
        name=f"stage5/models/fold_{fold}/retriever/fold_training_audit.json"
        audit=read_json(checked(fixed_path(root,name),scorer.verified[name]))
        if audit.get("identity_cache_manifest_sha256"):identity_cache_hashes.add(audit["identity_cache_manifest_sha256"])
        report_name=f"stage5/models/fold_{fold}/retriever/training_report.json"
        report=read_json(checked(fixed_path(root,report_name),scorer.verified[report_name]))
        provenance=report.get("training_provenance",{})
        if provenance.get("training_audit_sha256")!=scorer.verified[name]:raise ValueError("training report audit SHA mismatch")
        gt=checked(fixed_path(root,f"cv_splits/fold_{fold}/ground_truth.parquet"),audit["ground_truth_sha256"])
        qi=checked(fixed_path(root,f"cv_splits/fold_{fold}/query_indices.parquet"),audit["query_indices_sha256"])
        truths[fold]=pq.read_table(gt).to_pylist();queries[fold]=pq.read_table(qi).to_pylist()
        fold_bindings[fold]=read_training_indices(root,fold,audit,provenance,scorer.verified,store.manifest["rows"],membership)
        fold_bindings[fold].update(audit_sha256=scorer.verified[name],training_report_sha256=scorer.verified[report_name],
            checkpoint_sha256=scorer.proofs[fold]["child_checkpoint_sha256"],ground_truth_sha256=audit["ground_truth_sha256"],query_indices_sha256=audit["query_indices_sha256"])
    fold_map,aliases=map_query_folds(truths,runtime.identity.canonicalize_smiles_to_ik14)
    if not (tune|assessment)<=fold_map.keys():raise ValueError("NP250 identity missing from verified CV folds")
    rows_by_key=defaultdict(list);query_owner={}
    for fold,rows in queries.items():
        for row in rows:
            key=aliases[(fold,row["molecule_id"])];row_id=int(row["row_id"])
            if row_id in query_owner and query_owner[row_id]!=key:raise ValueError("query row belongs to different identities")
            if not 0<=row_id<len(membership) or membership[row_id]&(1<<fold):raise ValueError("CV query row is in chosen fold training indices")
            query_owner[row_id]=key;rows_by_key[key].append(row_id)
    all_query_rows=set(query_owner)
    metadata_path=checked(fixed_path(root,"processed/clean_train_meta.parquet"),scorer.verified["processed/clean_train_meta.parquet"])
    required=["row_id","tautomer_inchikey14","normalized_smiles","is_clean","ionization_mode","adduct","instrument_type","collision_energy_ev"]
    if set(required)-set(pq.read_schema(metadata_path).names):raise ValueError("processed metadata lacks required observed/identity fields")
    seen=np.zeros(len(membership),dtype=bool);smiles_masks={};legacy_sets={f:set() for f in range(5)};headers={};covered=np.zeros(5,dtype=np.int64)
    for batch in pq.ParquetFile(metadata_path).iter_batches(columns=required,batch_size=65536):
        for row in batch.to_pylist():
            row_id=row["row_id"]
            if isinstance(row_id,bool) or not isinstance(row_id,int) or not 0<=row_id<len(membership) or seen[row_id]:raise ValueError("invalid/duplicate metadata row_id")
            seen[row_id]=True;mask=int(membership[row_id]);selected=row_id in all_query_rows
            if not mask and not selected:continue
            if row["is_clean"] is not True:raise ValueError("selected training/query metadata row is unclean")
            legacy=row["tautomer_inchikey14"];smiles=row["normalized_smiles"]
            if not isinstance(legacy,str) or not _KEY.fullmatch(legacy) or not isinstance(smiles,str) or not smiles:raise ValueError("selected row lacks valid structure identity")
            smiles_masks[smiles]=smiles_masks.get(smiles,0)|mask
            for fold in range(5):
                if mask&(1<<fold):legacy_sets[fold].add(legacy);covered[fold]+=1
            if selected:headers[row_id]=row
    if set(headers)!=all_query_rows or any(covered[f]!=fold_bindings[f]["train_rows"] for f in range(5)):
        raise ValueError("metadata did not cover all selected training/query rows")
    event("ranker_partition_identity_mapping",unique_training_structures=len(smiles_masks),query_identities=len(fold_map),workers=args.workers)
    if len(identity_cache_hashes)!=1:raise ValueError("fold audits lack one common hash-bound mechanical identity cache")
    cache_sha=next(iter(identity_cache_hashes))
    official,identity_cache_binding=verified_identity_lookup(args.identity_cache_dir or root/"identity_cache",cache_sha,
        scorer.verified["processed/clean_train_meta.parquet"],args.source_root,smiles_masks,args.workers)
    training_sets=fold_training_sets(smiles_masks,official)
    eligible_rows=defaultdict(list);query_filters=Counter()
    for row_id,header in headers.items():
        truth=query_owner[row_id];actual_key=official[header["normalized_smiles"]]
        if actual_key!=truth:
            query_filters["legacy_group_rows_with_different_official_identity"]+=1
            continue
        try:
            observed_record(truth,row_id,header,store.spectrum(row_id),runtime,actual_key)
        except ValueError as error:
            reason=str(error)
            # Metadata/hash disagreement is an integrity failure, never a filter.
            if "8D encoding" in reason or "ground truth" in reason:raise
            query_filters["observed_view_unavailable:"+reason]+=1
            continue
        eligible_rows[truth].append(row_id)
    if not (tune|assessment)<=eligible_rows.keys():
        raise ValueError("fixed NP250 lacks exact-identity views with actual instrument/CE/adduct metadata")
    selected_views={key:choose_views(ids,store,seed=args.seed,maximum=args.max_views) for key,ids in eligible_rows.items()}
    polarity={key:("mixed" if len({mode_from_view(store.spectrum(i)) for i in ids})==2
                      else "positive_only" if mode_from_view(store.spectrum(ids[0]))==1 else "negative_only") for key,ids in selected_views.items()}
    fit=deterministic_fit(selected_views,fold_map,polarity,negphys|tune|assessment,maximum=args.fit_queries,minimum=args.minimum_fit_queries,seed=args.seed)
    partitions={"ranker_fit":fit,"tuning":sorted(tune),"assessment":sorted(assessment)}
    all_query=set().union(*(set(v) for v in partitions.values()))
    assert_query_isolation(partitions,fold_map,training_sets,negphys)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"fold_map.json",fold_map)
    write_json(output/"exclude_keys.json",sorted(all_query))
    training_receipts={}
    for fold in range(5):
        path=output/f"stage5_fold_{fold}_training_identities.json";write_json(path,sorted(training_sets[fold]))
        legacy_path=output/f"stage5_fold_{fold}_legacy_grouping_keys.json";write_json(legacy_path,sorted(legacy_sets[fold]))
        training_receipts[str(fold)]={"path":str(path),"sha256":digest(path),"checkpoint_sha256":scorer.proofs[fold]["child_checkpoint_sha256"],
            "identity_count":len(training_sets[fold]),"scope":"exact metric identities of all concrete training-index rows"}
        fold_bindings[fold].update(official_identity_count=len(training_sets[fold]),legacy_group_count=len(legacy_sets[fold]),
            official_vs_legacy_symmetric_difference=len(training_sets[fold]^legacy_sets[fold]),legacy_keys_sha256=digest(legacy_path))
    record_schema=pa.schema([("molecule_id",pa.string()),("spectrum_id",pa.string()),("row_id",pa.int64()),
        ("mzs",pa.list_(pa.float32())),("intensities",pa.list_(pa.float32())),("precursor_mz",pa.float64()),
        ("adduct",pa.string()),("polarity",pa.int8()),("ionization_mode",pa.string()),("instrument_type",pa.string()),
        ("collision_energy_ev",pa.list_(pa.float64()))])
    counts={}
    for name,keys in partitions.items():
        records=[]
        for key in keys:
            for row_id in selected_views[key]:
                header=headers[row_id]
                records.append(observed_record(key,row_id,header,store.spectrum(row_id),runtime,official[header["normalized_smiles"]]))
        pq.write_table(pa.Table.from_pylist(records,schema=record_schema),output/f"{name}_records.parquet",compression="zstd")
        write_json(output/f"{name}_labels.json",{key:key for key in keys})
        base={"partition":name,"holdout_manifest":{"path":str(holdout_path),"sha256":digest(holdout_path)},
            "partition_producer_sha256":digest(Path(__file__)),"records_sha256":digest(output/f"{name}_records.parquet"),
            "joint_exclude_keys":{"path":str(output/"exclude_keys.json"),"sha256":digest(output/"exclude_keys.json")},
            "upstream_negphys_training_identities_sha256":args.negphys_training_identities_sha256,
            "source_metadata_sha256":scorer.verified["processed/clean_train_meta.parquet"],"original_observed_cache_verified":True,
            "stage5_query_fold_identity_exclusion_checked":True,"truth_used_only_for_labels_and_identity_exclusion":True}
        write_json(output/f"{name}_provenance_base.json",base)
        counts[name]={"identities":len(keys),"views":len(records),"fold_counts":dict(Counter(str(fold_map[k]) for k in keys)),
            "polarity_counts":dict(Counter(polarity[k] for k in keys))}
    config={"fold_map":{"path":str(output/"fold_map.json"),"sha256":digest(output/"fold_map.json")},"fold_training_identities":training_receipts}
    write_json(output/"stage5_partition_config.json",config)
    manifest={"schema_version":1,"status":"complete","competition_data_do_not_commit":True,"producer_sha256":digest(Path(__file__)),
        "identity_helper_sha256":digest(Path(__file__).resolve().parents[1]/"src/prepare_isomers.py"),"frozen_source_sha256":runtime.source_sha256,
        "reuse_receipt_sha256":REUSE_SHA,"prepared_metadata_sha256":args.prepared_metadata_sha256,
        "processed_metadata_sha256":scorer.verified["processed/clean_train_meta.parquet"],"observed_cache_manifest_sha256":scorer.verified[cache_name],
        "identity_cache_binding":identity_cache_binding,"query_view_filter_counts":dict(query_filters),"cache_array_hashes_verified":True,"negphys_training_identities_sha256":args.negphys_training_identities_sha256,
        "negphys_training_report_sha256":args.negphys_training_report_sha256,"negphys_report_status":np_report.get("status"),
        "final_negphys_report_identity_sha_match_required_on_deployment":True,"partitions":counts,"stage5_fold_bindings":fold_bindings,
        "all_query_partitions_disjoint":True,"ranker_fit_negphys_identity_disjoint":True,"every_query_excluded_from_its_stage5_model":True,
        "crossfit_limitation":"Ordinary crossfit. Other fold models may have seen assessment identities; no strict nested-validation claim.",
        "checkpoints_deserialized":False,"seed":args.seed,"maximum_views_per_identity":args.max_views,
        "files":{p.name:{"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file()},
        "elapsed_seconds":round(time.monotonic()-started,3)}
    write_json(output/"partition_manifest.json",manifest)
    event("ranker_partitions_complete",counts=counts,elapsed_seconds=manifest["elapsed_seconds"])
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source-root","reuse-report","prepared-dir","negphys-training-identities","negphys-training-report","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("prepared-metadata-sha256","negphys-training-identities-sha256","negphys-training-report-sha256"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--identity-cache-dir",type=Path)
    parser.add_argument("--fit-queries",type=int,default=650);parser.add_argument("--minimum-fit-queries",type=int,default=500)
    parser.add_argument("--max-views",type=int,choices=(2,3),default=3)
    parser.add_argument("--workers",type=int,default=6);parser.add_argument("--seed",type=int,default=20261210)
    args=parser.parse_args(argv)
    if not 1<=args.workers<=16 or not 1<=args.minimum_fit_queries<=args.fit_queries<=800:parser.error("invalid bounded cohort/worker limits")
    run(args);return 0


if __name__=="__main__":raise SystemExit(main())
