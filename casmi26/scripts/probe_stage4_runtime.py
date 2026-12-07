#!/usr/bin/env python3
"""Actual CUDA row-index smoke with existing Stage3 baseline weights.

This is execution/numeric evidence only: it does not retrain Stage4, compute CV,
run FormulaNet/virtual expansion/LightGBM, or measure an entire400 pipeline.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root', type=Path, required=True)
    p.add_argument('--test-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--queries', type=int, default=3)
    p.add_argument('--ppm', type=float, default=15.)
    p.add_argument('--candidate-limit', type=int, default=256,
                   help='0 means every mass-filtered library row; capped probes never establish complete coverage')
    p.add_argument('--parity-candidates', type=int, default=16)
    p.add_argument('--query-batch-size', type=int, default=32)
    p.add_argument('--candidate-batch-size', type=int, default=4096)
    return p


def validated_args(args):
    if any(type(getattr(args, k)) is not int or getattr(args, k) < 1
           for k in ('queries', 'parity_candidates', 'query_batch_size', 'candidate_batch_size')):
        raise ValueError('Probe counts and batch limits must be positive integers')
    if type(args.candidate_limit) is not int or args.candidate_limit < 0 or not math.isfinite(args.ppm) or args.ppm < 0:
        raise ValueError('Candidate cap must be nonnegative and ppm finite/nonnegative')
    return args


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def compare_reference(actual, expected, *, cosine_tolerance=5e-4, fingerprint_tolerance=2e-5):
    import numpy as np
    if len(actual) != len(expected):
        raise ValueError('Reference and row-indexed query groups differ')
    cos, fp, compared = 0., 0., 0
    for a, b in zip(actual, expected):
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim != 2 or b.shape != (len(a), 2) or a.shape[1] != 5 or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Reference and row-indexed candidate shapes/values differ')
        if len(a):
            cos = max(cos, float(np.max(np.abs(a[:, 0] - b[:, 0]))))
            fp = max(fp, float(np.max(np.abs(a[:, 3] - b[:, 1]))))
            compared += len(a)
    if compared == 0:
        raise ValueError('A numeric smoke must compare real candidate pairs')
    return {'compared_query_candidate_pairs': compared, 'max_absolute_cosine_difference': cos,
        'max_absolute_soft_tanimoto_difference': fp, 'cosine_tolerance': cosine_tolerance,
        'soft_tanimoto_tolerance': fingerprint_tolerance,
        'passed': cos <= cosine_tolerance and fp <= fingerprint_tolerance,
        'comparison_scope': 'Original fivefold FP32 dynamic GNN mean vs FP16 row-index mean; not ranking/CV parity'}


def run(args):
    validated_args(args)
    started = time.perf_counter()
    sys.path.insert(0, str(PROJECT))
    import numpy as np
    import polars as pl
    import pyarrow.parquet as pq
    import torch
    from src.retrieval.stage4_catalog import Stage4Catalog, OnceSHA256Verifier
    from src.inference.stage4_runtime import BatchedStage4Retriever, CHANNELS, estimate_full_inference
    from src.pipeline.stage3_evaluation import RetrieverPredictor, Candidate
    from src.pipeline.stage2 import OBSERVED_COLUMNS
    from src.chemistry.mass_triangulation import triangulate_mass
    imported = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError('This baseline execution smoke requires actual CUDA; no CPU fallback')
    device = 'cuda'
    torch.set_num_threads(1)
    root = args.bundle_root.resolve()
    verifier = OnceSHA256Verifier()
    provenance, provenance_sha = verifier.manifest(root / 'model_provenance.json')
    bindings = provenance.get('folds', [])
    if sorted(row.get('fold') for row in bindings) != list(range(5)):
        raise ValueError('Baseline bundle must bind all five existing outer retriever models')
    checksums = {row['fold']: row['retriever']['checkpoint_sha256'] for row in bindings}
    catalog = Stage4Catalog(root/'catalog', root/'fold_embeddings', checksums, verifier=verifier)
    catalog_ready = time.perf_counter()
    predictors = {}
    for row in bindings:
        fold = row['fold']; path = root / f'models/fold_{fold}/retriever.pt'
        verifier.verify(path, checksums[fold])
        predictors[fold] = RetrieverPredictor.from_checkpoint(path, provenance=row['retriever'],
                                                              device=device, allow_production=False)
    weights_ready = time.perf_counter()
    columns = [c for c in pq.read_schema(args.test_path).names if c == 'molecule_id' or c in OBSERVED_COLUMNS]
    if 'molecule_id' not in columns:
        raise ValueError('Current input needs actual molecule IDs')
    queries = pl.read_parquet(args.test_path, columns=columns)
    grouped = queries.partition_by('molecule_id', maintain_order=True)[:args.queries]
    if len(grouped) != args.queries:
        raise ValueError('Current input has fewer molecules than requested for this smoke')
    observed = [group.drop('molecule_id').to_dicts() for group in grouped]
    candidates, pool_counts = [], []
    for group in observed:
        hypotheses = triangulate_mass(group, ppm_tolerance=args.ppm)['mass_hypotheses'][:3]
        selected = sorted({int(row) for h in hypotheses for row in catalog.search_mass(h['neutral_mass'], args.ppm)})
        pool_counts.append(len(selected))
        if args.candidate_limit: selected = selected[:args.candidate_limit]
        candidates.append(catalog.candidate_records(selected))
    if not any(candidates):
        raise ValueError('No mass-matched library candidates exist for this probe')
    selected_at = time.perf_counter()
    graph_calls = []
    def forbidden_graphs(strings):
        graph_calls.extend(strings)
        raise RuntimeError('Known library rows attempted dynamic chemical graph preparation')
    # The old weights used unweighted fingerprint BCE: preserve its old sigmoid
    # channel for the semantic oracle, rather than pretending it is Stage4 quality.
    runtime = BatchedStage4Retriever(catalog, predictors, device=device,
        query_batch_size=args.query_batch_size, candidate_batch_size=args.candidate_batch_size,
        pos_weight=1., temperature=1., graph_builder=forbidden_graphs)
    molecular_calls = {fold: 0 for fold in predictors}
    handles = []
    for fold, predictor in predictors.items():
        def forbid_forward(module, inputs, fold=fold):
            molecular_calls[fold] += 1
            raise RuntimeError('Known catalogue row invoked its molecular GNN')
        handles.append(predictor.molecular.register_forward_pre_hook(forbid_forward))
    prohibited_python = {'canonicalize_smiles_to_ik14', 'candidate_from_smiles',
                         'molecular_graph_batch', '_immutable_molecular_features'}
    chemistry_counts = {name: 0 for name in prohibited_python}
    chemistry_counts['rdkit_Canonicalize_c_call'] = 0
    prior_profile = sys.getprofile()
    def chemical_profile(frame, event, arg):
        if event == 'call' and frame.f_code.co_name in prohibited_python:
            chemistry_counts[frame.f_code.co_name] += 1
            raise RuntimeError('Known-row scoring called forbidden chemical normalization/graph helper')
        if event == 'c_call' and getattr(arg, '__name__', '') == 'Canonicalize':
            chemistry_counts['rdkit_Canonicalize_c_call'] += 1
            raise RuntimeError('Known-row scoring called RDKit Canonicalize')
    try:
        torch.cuda.synchronize(); at = time.perf_counter(); sys.setprofile(chemical_profile)
        first = runtime.score_many(observed, candidates)
        torch.cuda.synchronize(); first_seconds = time.perf_counter() - at
        first_profile = copy.deepcopy(runtime.last_profile)
        sys.setprofile(prior_profile)
        at = time.perf_counter(); warm = runtime.score_many(observed, candidates)
        torch.cuda.synchronize(); warm_seconds = time.perf_counter() - at
        warm_profile = copy.deepcopy(runtime.last_profile)
    finally:
        sys.setprofile(prior_profile)
        for handle in handles: handle.remove()
    if graph_calls or any(molecular_calls.values()) or any(chemistry_counts.values()):
        raise RuntimeError('Known-row bypass invariant failed')
    if any(not np.allclose(a,b,atol=1e-5,rtol=1e-5) for a,b in zip(first,warm)):
        raise RuntimeError('Repeated row-indexed execution changed neural features')
    parity_groups = [group[:args.parity_candidates] for group in candidates]
    at = time.perf_counter()
    actual = runtime.score_many(observed, parity_groups)
    fold_reference = []
    for fold, predictor in predictors.items():
        fold_reference.append([predictor.score(group,[Candidate(row['smiles'],row['key'],row['exact_mass'],row['formula']) for row in rows])
                               for group, rows in zip(observed,parity_groups)])
    reference = [np.mean([x[q] for x in fold_reference],axis=0) for q in range(len(observed))]
    parity = compare_reference(actual,reference)
    oracle_seconds = time.perf_counter() - at
    if not parity['passed']:
        raise RuntimeError('Measured FP16 row-index/FP32 original numeric parity failed')
    cold = selected_at - started
    estimate = estimate_full_inference(cold_start_seconds=cold,
        measured_inference_seconds=warm_seconds, measured_molecules=len(observed))
    result = {'status':'baseline_weights_execution_smoke','smoke_passed':True,
        'actual_cuda':True,'gpu_name':torch.cuda.get_device_name(),'python_version':sys.version.split()[0],
        'neural_weights':'existing Stage3 outer-fold checkpoints; not Stage4 retraining',
        'stage4_formal_training_completed':False,'cv_or_quality_score_computed':False,
        'model_provenance_sha256':provenance_sha,'model_checkpoints':checksums,
        'input_sha256':hashlib.sha256(args.test_path.read_bytes()).hexdigest(),
        'queries':len(observed),'queries_with_candidate_rows':sum(bool(x) for x in candidates),'query_spectra':[len(g) for g in observed],
        'full_mass_candidate_counts':pool_counts,'scored_candidate_counts':list(map(len,candidates)),
        'candidate_subsampled':any(a>b for a,b in zip(pool_counts,map(len,candidates))),
        'full_candidate_coverage':all(a==b for a,b in zip(pool_counts,map(len,candidates))),
        'known_chemistry_call_counts':chemistry_counts,'known_molecular_forward_calls':molecular_calls,
        'known_graph_preparation_calls':len(graph_calls),'first_instrumented_known_seconds':first_seconds,
        'warm_known_retrieval_seconds':warm_seconds,'first_profile':first_profile,'warm_profile':warm_profile,
        'numeric_parity':parity,'original_gnn_oracle_seconds':oracle_seconds,
        'phases':{'scientific_import_seconds':imported-started,'catalog_verify_and_mmap_seconds':catalog_ready-imported,
                  'checkpoint_load_seconds':weights_ready-catalog_ready,'candidate_selection_seconds':selected_at-weights_ready},
        'catalog':catalog.report(),'checkpoint_factory_additional_independent_weight_hashes':len(predictors),
        'known_retrieval_only_linear_estimate':estimate,
        'full_stage4_pipeline_400_estimate_available':False,
        'excluded_from_estimate':['Stage2 search/analog','FormulaNet','virtual/network expansion','MetFrag','LightGBM','final output writer'],
        'cold_start_scope':'run() including scientific imports; interpreter startup excluded',
        'total_probe_seconds':time.perf_counter()-started,'raw_ids_or_structures_in_report':False}
    _write(args.output,result)
    return result


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        result=run(args)
        print(json.dumps({'status':result['status'],'smoke_passed':True,'queries':result['queries'],
            'actual_cuda':True,'gpu_name':result['gpu_name'],'full_stage4_pipeline_estimate_available':False}))
        return 0
    except Exception as error:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        private_error=args.output.with_name('.'+args.output.name+'.private_error.txt')
        fd=os.open(private_error,os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w') as handle:handle.write(str(error))
        _write(args.output,{'status':'baseline_weights_execution_smoke_failed','smoke_passed':False,
            'error_class':type(error).__name__,'freeform_error_redacted':True,
            'stage4_formal_training_completed':False,'cv_or_quality_score_computed':False})
        print(json.dumps({'status':'baseline_weights_execution_smoke_failed','error_class':type(error).__name__}))
        return 1


if __name__=='__main__':
    raise SystemExit(main())
