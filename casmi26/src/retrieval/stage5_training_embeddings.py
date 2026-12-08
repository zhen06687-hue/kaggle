"""Stage5 fresh five-space embeddings; reuse only verified mechanical graphs/FP.

The row-aligned manifest deliberately retains the Stage4 mmap ABI. Five independent
spaces stay separate: CV reads only the held-out tower; deployment averages scores,
never unaligned latent vectors. CUDA OOM splits graph batches without dropping rows.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time

from src.retrieval import stage4_embeddings as stage4_helper
from src.retrieval.stage4_embeddings import (
    FORMAT, DIMENSION, _json, _sha, _digest, _Rows, _mechanical_fp, _atomic,
    _verify_final, _shards, _prune, _entity, _worker_init, _encode_shard,
    _assemble, catalogue_graph_record)


def _formal_models(specification, *, cv_root, raw_train, metadata, observed_cache_manifest, device):
    import torch
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
    from src.pipeline.stage5_training import validate_stage5_checkpoint, implementation_binding
    from src.models.jestr_mist_retriever import MolecularGraphEncoder, GRAPH_FEATURE_SCHEMA_VERSION
    spec=Path(specification).resolve()
    entries=_json(spec).get('folds',[])
    if sorted(e.get('fold') for e in entries)!=list(range(5)):
        raise ValueError('Exactly five complete Stage5 fold checkpoints are required')
    metadata_sha,raw_sha=_sha(metadata),_sha(raw_train)
    models,proofs={},[]
    for entry in sorted(entries,key=lambda e:e['fold']):
        fold=entry['fold']
        def resolve(value):
            path=Path(value)
            return path if path.is_absolute() else spec.parent/path
        checkpoint=resolve(entry['checkpoint'])
        report_path=resolve(entry['training_report']) if entry.get('training_report') else checkpoint.with_name('training_report.json')
        audit_path=resolve(entry['training_audit']) if entry.get('training_audit') else checkpoint.with_name('fold_training_audit.json')
        audit=_json(audit_path)
        indices=resolve(entry['train_indices']) if entry.get('train_indices') else Path(audit.get('training_indices_path',Path(cv_root)/f'fold_{fold}/train_indices.parquet'))
        base=validate_checkpoint_provenance(checkpoint,audit_path,cv_root=cv_root,excluded_folds=[fold],
            metadata_path=metadata,raw_train_path=raw_train,train_indices_path=indices,
            observed_cache_manifest_path=observed_cache_manifest,
            known_metadata_sha256=metadata_sha,known_raw_sha256=raw_sha)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        report=_json(report_path)
        evidence=validate_stage5_checkpoint(payload,report,checkpoint_sha256=base['checkpoint_sha256'],fold=fold)
        if payload.get('graph_feature_schema')!=GRAPH_FEATURE_SCHEMA_VERSION:
            raise ValueError('Stage5 graph schema differs')
        if payload.get('implementation_binding')!=implementation_binding():
            raise ValueError('Stage5 training source must match the actual frozen producer source')
        model=MolecularGraphEncoder()
        model.load_state_dict(payload['molecular'],strict=True)
        model.eval().to(device)
        models[fold]=model
        proof={**payload['training_provenance'],**base}
        proofs.append({'fold':fold,'checkpoint_sha256':base['checkpoint_sha256'],
            'training_audit_sha256':_sha(audit_path),'training_report_sha256':_sha(report_path),
            'training_provenance':proof,'stage5_formal_evidence':evidence})
    return models,proofs


def embed_stage5_catalogue(*,candidate_db,fold_models,mechanical_manifest,cv_root,raw_train,metadata,
        observed_cache_manifest,output,workers=20,cpu_task_rows=256,batch_size=8192,shard_rows=65536,
        max_pending=None,max_nodes=750000,max_edges=2000000,device='cuda',precision='bf16',resume=False,
        prune_shards=False,reserve_bytes=1024**3,numeric_graph_cache=None):
    import torch
    from src.data.stage3_graph_cache import source_bindings
    from src.retrieval.stage4_catalog import STAGE4_EMBEDDING_FORMAT
    started=time.perf_counter()
    if (any(type(v) is not int or v<1 for v in (workers,cpu_task_rows,batch_size,shard_rows,max_nodes,max_edges))
            or workers>64 or device not in {'cuda','cpu'} or precision not in {'bf16','fp16','fp32'}
            or device=='cpu' and precision!='fp32' or type(reserve_bytes) is not int or reserve_bytes<0):raise ValueError('Invalid producer resource/precision configuration')
    if device=='cuda' and (not torch.cuda.is_available() or precision=='bf16' and not torch.cuda.is_bf16_supported()):raise RuntimeError('Requested actual CUDA/BF16 is unavailable')
    max_pending=2*workers if max_pending is None else max_pending
    if type(max_pending) is not int or not 1<=max_pending<=4*workers:raise ValueError('CPU prefetch must be bounded')
    if Path(output).is_symlink():raise ValueError('Output cannot be a symlink')
    output=Path(output).resolve();catalog=Path(candidate_db).resolve();mechanical_manifest=Path(mechanical_manifest).resolve()
    project=Path(__file__).resolve().parents[2]
    if (output.is_relative_to(project) or output.is_relative_to(catalog) or catalog.is_relative_to(output)
            or output.is_relative_to(mechanical_manifest.parent) or mechanical_manifest.parent.is_relative_to(output)):
        raise ValueError('New learned output must be separate from Git/old source catalogue/old indices')
    if numeric_graph_cache is not None:
        numeric_root=Path(numeric_graph_cache).resolve()
        if output==numeric_root or output.is_relative_to(numeric_root) or numeric_root.is_relative_to(output):
            raise ValueError('Learned output must be separate from the immutable numerical graph cache')
    if Path(output).is_symlink():raise ValueError('Output cannot be a symlink')
    if output.exists() and any(output.iterdir()) and not resume:raise ValueError('Output must be new or explicitly resumed')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'producer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any(p.is_symlink() for p in output.rglob('*')):raise ValueError('Owned output contains a symlink')
        rows=_Rows(catalog)
        models,proofs=_formal_models(fold_models,cv_root=cv_root,raw_train=raw_train,metadata=metadata,
            observed_cache_manifest=observed_cache_manifest,device=device)
        fp_path,fp_details,fp_verification=_mechanical_fp(mechanical_manifest,rows,output)
        cache=None
        if numeric_graph_cache is not None:
            from src.retrieval.stage5_numeric_graph_cache import NumericGraphCache
            # Creating the verified FP hardlink changes its inode ctime without
            # changing bytes. Capture cache reader entities after that mutation.
            cache=NumericGraphCache(numeric_graph_cache,candidate_db=catalog,mechanical_manifest=mechanical_manifest)
        binding={'format':FORMAT,'candidate_db_cv_manifest_sha256':rows.sha,'row_keys_sha256':rows.manifest['files']['keys.npy']['sha256'],
            'fold_models_manifest_sha256':_sha(fold_models),'folds':proofs,'mechanical_fingerprints_sha256':fp_details['sha256'],
            'mechanical_graph':source_bindings(),'new_numeric_graph_source_sha256':hashlib.sha256(inspect.getsource(catalogue_graph_record).encode()).hexdigest(),
            'implementation_sha256':_sha(__file__),'mechanical_producer_sha256':_sha(stage4_helper.__file__),
            'rows':len(rows),'batch_size':batch_size,'cpu_task_rows':cpu_task_rows,
            'shard_rows':shard_rows,'precision':precision,'max_nodes':max_nodes,'max_edges':max_edges}
        if cache is not None:
            binding['numeric_graph_cache_manifest_sha256']=cache.manifest_sha256
            binding['numeric_graph_cache_binding_sha256']=cache.manifest['binding_sha256']
        bound=_digest(binding);run_path=output/'producer_manifest.json'
        if run_path.exists():
            if _json(run_path)!=binding:raise ValueError('Resume cannot mix another source/model/row/precision job')
        else:_atomic(run_path,binding)
        final=output/'fold_embeddings_manifest.json'
        if final.exists():
            report=_json(final);_verify_final(output,report,bound);shards=_shards(output,rows,bound,shard_rows,True,allow_pruned=True)
            if prune_shards:
                report['new_shard_data_bytes_pruned_this_run']=_prune(output,shards);report['shard_pruning_complete']=True;_atomic(final,report)
            return {**report,'completion_receipt_reused':True,'current_run_final_arrays_verified':True}
        shards=_shards(output,rows,bound,shard_rows,resume)
        if resume:
            for f in range(5):
                for p in (output/f'fold_{f}'/'embeddings.npy',output/f'fold_{f}'/'.embeddings.pending.npy'):
                    if p.exists():p.unlink()  # Own uncommitted final assembly only.
        completed=sum(stop-start for start,stop,_,_ in shards)
        required=(len(rows)-completed+len(rows))*DIMENSION*2*5+reserve_bytes+1024*1024
        free=shutil.disk_usage(output).free
        if free<required:raise OSError('Insufficient free space for new shards plus final arrays; no old artifacts will be removed')
        stats={'literal_canonicalization_calls':0,'oom_retries':0,'max_actual_rows':0,'max_actual_nodes':0}
        def encode_shards(executor):
            for start in range(completed,len(rows),shard_rows):
                stop=min(len(rows),start+shard_rows)
                shards.append(_encode_shard(output,rows,start,stop,bound,models,executor,batch_size,cpu_task_rows,
                    max_pending,device,precision,max_nodes,max_edges,stats))
                print(json.dumps({'event':'stage5_catalogue_shard_complete','completed_rows':stop,'total_rows':len(rows)}),flush=True)
        if cache is None:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init,
                    initargs=(_sha(stage4_helper.__file__),str(fp_path),_entity(fp_path),len(rows))) as executor:
                encode_shards(executor)
        else:
            from src.retrieval.stage5_numeric_graph_cache import CachedGraphExecutor
            with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='stage5-numeric-decompress') as executor:
                encode_shards(CachedGraphExecutor(executor,cache))
            # The legacy producer counts mechanical records at its task seam.
            # These were verified/decompressed rather than canonicalized here.
            stats['numeric_graph_cache_rows_read']=stats['literal_canonicalization_calls']
            stats['literal_canonicalization_calls']=0
        arrays=_assemble(output,shards,len(rows))
        folds=[{**proof,**details,'normalized':True,'row_keys_sha256':binding['row_keys_sha256']} for proof,details in zip(proofs,arrays)]
        report={'format':STAGE4_EMBEDDING_FORMAT,'purpose':'fold_bound_cv_and_deployment','cv_use_allowed':True,'complete':True,
            'rows':len(rows),'dimension':DIMENSION,'shape':[len(rows),DIMENSION],'dtype':'float16','normalized':True,
            'latent_vectors_averaged':False,'candidate_db_cv_manifest_sha256':rows.sha,'row_keys_sha256':binding['row_keys_sha256'],
            'binding_sha256':bound,'folds':folds,'mechanical_fingerprints':fp_details,'mechanical_graph':binding['mechanical_graph'],
            'precision':precision,'precision_validation':[proof['precision_validation'] for _,_,_,proof in shards],
            'canonicalization_elided':False,'canonicalization_policy':'one literal old-helper Canonicalize per row; never per fold',
            'fingerprints_recomputed':False,'old_learned_vectors_reused':False,'new_weights_encoded':True,
            'cv_use_requires_matching_excluded_fold_and_query_catalogue_masks':True,'statistics_this_run':stats,
            'resumed_complete_rows':completed,'workers':workers,'cpu_task_rows':cpu_task_rows,
            'configured_gpu_batch_size':batch_size,'shard_rows':shard_rows,'max_pending_cpu_tasks':max_pending,
            'input_integrity':rows.verifier.report(),'mechanical_fp_integrity':fp_verification,
            'disk_preflight':{'free_bytes':free,'required_peak_additional_bytes':required,'new_arrays_data_bytes':len(rows)*DIMENSION*2*5},
            'elapsed_seconds_this_run':time.perf_counter()-started,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
            'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0,'actual_cuda':device=='cuda',
            'formal_five_fold_models_verified':True,'stage5_fine_tuned_models':True,'formal_cv_completed':False,'kaggle_submitted':False}
        if cache is not None:
            report.update(numeric_graph_cache_manifest_sha256=cache.manifest_sha256,
                numeric_graph_cache_binding_sha256=cache.manifest['binding_sha256'],
                canonicalization_precomputed=True,canonicalization_elided=True,
                canonicalization_policy='literal original Canonicalize computed once per row in source-bound numerical cache; zero in this GPU producer',
                numeric_cache_contains_learned_vectors=False)
        _verify_final(output,report,bound)
        _atomic(final,report)
        if prune_shards:
            report['new_shard_data_bytes_pruned_this_run']=_prune(output,shards);report['shard_pruning_complete']=True;_atomic(final,report)
        return report
