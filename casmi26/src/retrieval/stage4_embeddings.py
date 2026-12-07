"""Fresh Stage4 five-space catalogue encoding, independent of a completed CV.

A producer accepts only complete Stage4 epoch/audit-bound checkpoints. Old latent
vectors are never reused: only the source-bound mechanical fingerprint matrix is
hard-linked. CPU workers construct literal graph bytes once, shared by all five
new towers; no model or CUDA state enters those workers.

The old graph Canonicalize operation changes the actual GNN graph, not merely an
identity key. Formal production therefore retains one literal canonicalization
per row and says so. A few parity examples cannot prove its elision safe for all
4.23M structures. Morgan/MACCS bits are reused from the verified old matrix.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from collections import deque
from datetime import datetime, timezone
from contextlib import nullcontext
import fcntl
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

FORMAT = 'casmi26-stage4-fold-catalogue-v1'
PACKED_BYTES, DIMENSION = 533, 256
_WORKER_FP = _WORKER_ENTITY = None


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _json(path):return json.loads(Path(path).read_text())


def _atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise ValueError('Owned producer receipts must not be symlinks')
    fd,name=tempfile.mkstemp(prefix='.'+path.name,suffix='.pending',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:Path(name).unlink(missing_ok=True)


def _entity(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def _valid_sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def validate_formal_epoch_evidence(payload, report, audit, *, fold, checkpoint_sha256, implementation_binding):
    """Reject smoke/old steps/subset epochs before a model can become CV assets."""
    cfg=payload.get('config',{});provenance=payload.get('training_provenance',{})
    if (payload.get('formal_training_completed') is not True or report.get('formal_training_completed') is not True
            or report.get('kind')!='stage4_retriever_training_completed'
            or payload.get('completed_phases')!=['pretrain','domain_finetune']
            or report.get('completed_phases')!=payload['completed_phases']
            or cfg.get('smoke_seconds') is not None or cfg.get('smoke_steps') is not None
            or cfg.get('batch_size') not in (256,512)
            or type(cfg.get('pretrain_epochs')) is not int or not 6<=cfg['pretrain_epochs']<=8
            or cfg.get('finetune_epochs')!=3
            or cfg.get('fingerprint_pos_weight')!=20.0 or cfg.get('fingerprint_bce_weight',0)<=0
            or cfg.get('fingerprint_tanimoto_weight',0)+cfg.get('fingerprint_cosine_weight',0)<=0
            or any(type(cfg.get(k)) is not int or cfg[k]<1 for k in ('pretrain_steps','finetune_steps'))
            or report.get('optimizer_steps')!=cfg.get('pretrain_steps',0)+cfg.get('finetune_steps',0)
            or report.get('training_progress',{}).get('phase_index')!=2
            or report.get('checkpoint_sha256')!=checkpoint_sha256
            or report.get('training_provenance')!=provenance
            or provenance.get('excluded_training_folds')!=[fold]
            or provenance.get('purpose') is not None or provenance.get('training_scope') is not None
            or payload.get('implementation_binding')!=implementation_binding
            or report.get('implementation_binding')!=implementation_binding
            or report.get('training_pool_verification',{}).get('formal_full_pool_verified') is not True):
        raise ValueError('Only complete source-bound Stage4 six-to-eight plus three epoch folds may produce learned indices')
    required=('training_audit_sha256','train_indices_sha256','metadata_sha256','raw_train_sha256','observed_cache_manifest_sha256')
    if any(not _valid_sha(provenance.get(k)) for k in required):raise ValueError('Formal fold lacks actual data/audit SHA bindings')
    coverage=payload.get('stage4_epoch_coverage')
    if not isinstance(coverage,list) or report.get('epoch_coverage')!=coverage:
        raise ValueError('Weights/report completed epoch coverage differs')
    expected=[('pretrain',i) for i in range(1,cfg['pretrain_epochs']+1)]+[('domain_finetune',i) for i in range(1,4)]
    if len(coverage)!=len(expected):raise ValueError('Formal fold did not finish every required epoch')
    targets={}
    for row,(phase,epoch) in zip(coverage,expected):
        target=row.get('expected',{})
        if (row.get('phase')!=phase or row.get('epoch')!=epoch or row.get('all_molecules_covered') is not True
                or row.get('all_spectra_covered') is not True
                or any(type(target.get(k)) is not int or target[k]<1 for k in ('molecules','spectra','windows'))
                or row.get('molecules_covered')!=target['molecules'] or row.get('spectra_covered')!=target['spectra']
                or row.get('training_windows')!=target['windows']):
            raise ValueError('An allegedly complete formal epoch lacks exact molecule/spectrum/window coverage')
        if phase in targets and targets[phase]!=target:raise ValueError('Formal epoch training universe changed')
        targets[phase]=target
    if (targets['pretrain']['molecules']!=audit.get('train_molecules') or targets['pretrain']['spectra']!=audit.get('train_spectra')
            or report.get('complete_molecule_epochs')!={'pretrain':cfg['pretrain_epochs'],'domain_finetune':3}
            or report.get('phase_targets')!=targets
            or report.get('training_pool_verification',{}).get('provided_molecules')!=audit.get('train_molecules')
            or report.get('training_pool_verification',{}).get('provided_spectra')!=audit.get('train_spectra')):
        raise ValueError('Epoch evidence does not cover the full independently audited fold pool')
    if any(report.get('config',{}).get(k)!=cfg.get(k) for k in ('batch_size','pretrain_epochs','finetune_epochs','d_model','spectrum_layers','smoke_seconds','smoke_steps')):
        raise ValueError('Training report and stored weight recipe differ')
    return {'formal_training_completed':True,'pretrain_epochs':cfg['pretrain_epochs'],'domain_finetune_epochs':3,
        'batch_size':cfg['batch_size'],'full_molecule_and_spectrum_epochs_verified':True,'epoch_coverage_sha256':_digest(coverage),
        'training_implementation_binding':implementation_binding}


def _formal_models(specification, *, cv_root, raw_train, metadata, observed_cache_manifest, device):
    import torch
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
    from src.models.jestr_mist_retriever import MolecularGraphEncoder, GRAPH_FEATURE_SCHEMA_VERSION
    from src.pipeline.stage4_training import _implementation_binding
    spec=Path(specification).resolve();entries=_json(spec).get('folds',[])
    if sorted(e.get('fold') for e in entries)!=list(range(5)):raise ValueError('Exactly five Stage4 fold checkpoints are required')
    meta_sha,raw_sha=_sha(metadata),_sha(raw_train);implementations=_implementation_binding()
    models,proofs={},[]
    for entry in sorted(entries,key=lambda e:e['fold']):
        fold=entry['fold']
        def resolve(value):
            p=Path(value);return p if p.is_absolute() else spec.parent/p
        checkpoint=resolve(entry['checkpoint'])
        report_path=resolve(entry['training_report']) if entry.get('training_report') else checkpoint.with_name('training_report.json')
        audit_path=resolve(entry['training_audit']) if entry.get('training_audit') else checkpoint.with_name('fold_training_audit.json')
        audit=_json(audit_path)
        train_indices=(resolve(entry['train_indices']) if entry.get('train_indices') else Path(audit.get('training_indices_path',Path(cv_root)/f'fold_{fold}/train_indices.parquet')))
        proof=validate_checkpoint_provenance(checkpoint,audit_path,cv_root=cv_root,excluded_folds=[fold],
            metadata_path=metadata,raw_train_path=raw_train,train_indices_path=train_indices,
            observed_cache_manifest_path=observed_cache_manifest,known_metadata_sha256=meta_sha,known_raw_sha256=raw_sha)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True);report=_json(report_path)
        evidence=validate_formal_epoch_evidence(payload,report,audit,fold=fold,checkpoint_sha256=proof['checkpoint_sha256'],implementation_binding=implementations)
        if payload.get('graph_feature_schema')!=GRAPH_FEATURE_SCHEMA_VERSION:raise ValueError('Formal model graph schema differs')
        model=MolecularGraphEncoder();model.load_state_dict(payload['molecular'],strict=True);model.eval().to(device)
        models[fold]=model
        proofs.append({'fold':fold,'checkpoint_sha256':proof['checkpoint_sha256'],'training_audit_sha256':_sha(audit_path),
            'training_report_sha256':_sha(report_path),'training_provenance':proof,'stage4_formal_evidence':evidence})
    return models,proofs


def catalogue_graph_record(text, packed_fingerprint, *, canonicalize=True):
    """Exact old numeric graph, reusing already source-bound fingerprint bytes.

    canonicalize=False exists for explicit mechanical parity experiments only;
    the formal producer always passes True. It is not a claimed global fast ABI.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from src.chemistry.official_identity import assert_rdkit_version
    assert_rdkit_version()
    if type(packed_fingerprint) is not bytes or len(packed_fingerprint)!=PACKED_BYTES:raise ValueError('Packed mechanical fingerprint must contain exactly4263 bits')
    with Chem.rdBase.BlockLogs():mol=Chem.MolFromSmiles(text)
    if mol is None or not mol.GetNumAtoms():raise ValueError('Invalid catalogue graph input')
    Chem.RemoveStereochemistry(mol)
    if canonicalize:mol=rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    if Chem.GetFormalCharge(mol)!=0:raise ValueError('Graph tower requires a net-neutral molecule')
    symbols=('C','H','N','O','P','S','F','Cl','Br','I')
    hybrids=(Chem.HybridizationType.SP,Chem.HybridizationType.SP2,Chem.HybridizationType.SP3,Chem.HybridizationType.SP3D,Chem.HybridizationType.SP3D2)
    nodes,edges,bonds=[],[],[]
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum()<1:raise ValueError('Unsupported graph atom')
        charge=atom.GetFormalCharge()
        f=[float(atom.GetSymbol()==x) for x in symbols]+[float(min(atom.GetDegree(),5)==x) for x in range(6)]
        f += [float(charge<0),float(charge==0),float(charge>0),max(-4,min(4,charge))/4.,atom.GetAtomicNum()/118.]
        f += [float(atom.GetIsAromatic()),float(atom.IsInRing())]+[float(atom.GetHybridization()==x) for x in hybrids]
        f += [float(min(atom.GetTotalNumHs(),3)==x) for x in range(4)];nodes.append(f)
    for bond in mol.GetBonds():
        f=[float(bond.GetBondTypeAsDouble()==x) for x in (1.,2.,3.,1.5)]+[float(bond.GetIsConjugated()),float(bond.IsInRing()),0.,0.]
        a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();edges.extend(((a,b),(b,a)));bonds.extend((f,f))
    return (len(nodes),np.asarray(nodes,dtype='<f4').tobytes(),len(edges),np.asarray(edges,dtype='<i8').reshape(-1,2).tobytes(),
        np.asarray(bonds,dtype='<f4').reshape(-1,8).tobytes(),packed_fingerprint)


def _worker_init(source_sha, fp_path, fp_entity, rows):
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    if _sha(__file__)!=source_sha or _entity(fp_path)!=fp_entity:raise ValueError('Mechanical worker source/fingerprint entity changed')
    global _WORKER_FP,_WORKER_ENTITY
    _WORKER_FP=np.load(fp_path,mmap_mode='r',allow_pickle=False);_WORKER_ENTITY=(str(fp_path),fp_entity)
    if _WORKER_FP.shape!=(rows,PACKED_BYTES) or _WORKER_FP.dtype!=np.uint8:raise ValueError('Mechanical worker fingerprint rows differ')


def _graph_task(rows):
    if _WORKER_FP is None or _entity(_WORKER_ENTITY[0])!=_WORKER_ENTITY[1]:raise ValueError('Verified mechanical FP changed in worker')
    result=[]
    from rdkit import rdBase
    for row,key,text in rows:
        fp=np.asarray(_WORKER_FP[row]).tobytes()
        with rdBase.BlockLogs():graph=catalogue_graph_record(text,fp,canonicalize=True)
        result.append((row,key,hashlib.sha256(text.encode()).hexdigest(),graph))
    return result


class _Rows:
    def __init__(self,root):
        from src.retrieval.stage4_catalog import OnceSHA256Verifier
        self.root=Path(root);self.verifier=OnceSHA256Verifier();self.manifest,self.sha=self.verifier.manifest(self.root/'manifest.json')
        self.count=self.manifest.get('rows')
        if self.manifest.get('format_version')!=1 or type(self.count) is not int or self.count<1:raise ValueError('Invalid frozen source catalogue')
        for name in ('keys.npy','smiles_offsets.npy','smiles.utf8'):
            info=self.manifest['files'][name];self.verifier.verify(self.root/name,info['sha256'],expected_bytes=info.get('bytes',info.get('size_bytes')))
        self.keys=np.load(self.root/'keys.npy',mmap_mode='r',allow_pickle=False);self.offsets=np.load(self.root/'smiles_offsets.npy',mmap_mode='r',allow_pickle=False)
        self.strings=np.memmap(self.root/'smiles.utf8',mode='r',dtype=np.uint8)
        if (self.keys.shape!=(self.count,) or self.keys.dtype!=np.dtype('S14') or self.offsets.shape!=(self.count+1,)
                or self.offsets.dtype!=np.dtype('<u8') or self.offsets[0]!=0 or self.offsets[-1]!=len(self.strings)):
            raise ValueError('Source row keys/serialized strings are not aligned')
    def __len__(self):return self.count
    def rows(self,start,stop):
        result=[]
        for i in range(start,stop):
            a,b=map(int,self.offsets[i:i+2])
            if not 0<=a<=b<=len(self.strings):raise ValueError('Invalid source string offsets')
            result.append((i,bytes(self.keys[i]),self.strings[a:b].tobytes().decode()))
        return result


def _mechanical_fp(manifest_path,rows,output):
    from src.data.stage3_graph_cache import source_bindings
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    manifest_path=Path(manifest_path).resolve();m=_json(manifest_path);d=m['mechanical_fingerprints']
    if (m.get('rows')!=len(rows) or m.get('row_keys_sha256')!=rows.manifest['files']['keys.npy']['sha256']
            or m.get('candidate_db_cv_manifest_sha256')!=rows.sha or m.get('mechanical_graph')!=source_bindings()
            or d.get('shape')!=[len(rows),PACKED_BYTES] or d.get('bits')!=4263 or d.get('bitorder')!='little'):
        raise ValueError('Reused mechanical fingerprints have another catalogue/row/schema binding')
    relative=Path(d['path']);unresolved=manifest_path.parent/relative
    if relative.is_absolute() or '..' in relative.parts or unresolved.is_symlink():raise ValueError('Unsafe mechanical fingerprint path')
    source=unresolved.resolve()
    if not source.is_relative_to(manifest_path.parent):raise ValueError('Unsafe mechanical fingerprint path')
    target=output/'mechanical_fingerprints.npy'
    if target.exists():
        if not os.path.samefile(source,target):raise ValueError('Reused FP output must be the actual old-file hardlink')
    else:os.link(source,target)  # No cross-device copy fallback is allowed.
    verifier=OnceSHA256Verifier();verifier.verify(target,d['sha256'],expected_bytes=d['size_bytes'])
    data=np.load(target,mmap_mode='r',allow_pickle=False)
    if data.shape!=(len(rows),PACKED_BYTES) or data.dtype!=np.uint8:raise ValueError('Reused FP array header differs')
    return target,{**d,'path':target.name,'reused_from_manifest_sha256':_sha(manifest_path),'hardlink_verified':True,
        'fingerprints_recomputed':False,'additional_fingerprint_data_bytes':0},verifier.report()


def _validate_array(path,rows):
    v=np.load(path,mmap_mode='r',allow_pickle=False)
    if v.shape!=(rows,DIMENSION) or v.dtype!=np.float16:raise ValueError('Learned index shape/dtype mismatch')
    for start in range(0,rows,8192):
        x=np.asarray(v[start:start+8192],dtype=np.float32)
        if not np.isfinite(x).all() or np.any(abs(np.linalg.norm(x,axis=1)-1)>2e-3):raise ValueError('Learned index has nonfinite/nonunit rows')


def _array_details(path,base):
    v=np.load(path,mmap_mode='r',allow_pickle=False)
    return {'path':str(Path(path).relative_to(base)),'sha256':_sha(path),'size_bytes':Path(path).stat().st_size,
        'shape':list(v.shape),'dtype':str(v.dtype),'normalized':True}


def _autocast(device,precision):
    import torch
    return nullcontext() if device=='cpu' or precision=='fp32' else torch.autocast('cuda',dtype=torch.bfloat16 if precision=='bf16' else torch.float16)


def _encode(features,models,device,precision,max_nodes,max_edges,stats):
    import torch
    from src.retrieval.catalog_embeddings import assemble_graph_bytes
    cursor=0
    while cursor<len(features):
        stop=cursor;nodes=edges=0
        while stop<len(features):
            n,_,e,*_=features[stop]
            if stop>cursor and (nodes+n>max_nodes or edges+e>max_edges):break
            nodes+=n;edges+=e;stop+=1
        current=features[cursor:stop]
        try:
            graph=assemble_graph_bytes(current,device=device);vectors={}
            with torch.inference_mode(),_autocast(device,precision):
                for fold,model in models.items():
                    value=model(**graph).float()
                    if value.shape!=(len(current),DIMENSION) or not torch.isfinite(value).all():raise ValueError('Invalid new molecular tower output')
                    value=torch.nn.functional.normalize(value,dim=-1)
                    vectors[fold]=value.cpu().numpy().astype('<f2')
            del graph,value
        except torch.cuda.OutOfMemoryError:
            if len(current)<=1:raise
            if 'graph' in locals():del graph
            if 'value' in locals():del value
            vectors=None
        if vectors is None:
            stats['oom_retries']+=1
            if device=='cuda':torch.cuda.empty_cache()
            for a,b,v in _encode(current,models,device,precision,max(1,nodes//2),max(1,edges//2),stats):yield cursor+a,cursor+b,v
        else:
            stats['max_actual_rows']=max(stats['max_actual_rows'],len(current));stats['max_actual_nodes']=max(stats['max_actual_nodes'],nodes)
            yield cursor,stop,vectors
        cursor=stop


def _precision(features,models,device,precision):
    import torch
    from src.retrieval.catalog_embeddings import assemble_graph_bytes
    graph=assemble_graph_bytes(features[:8],device=device);report=[]
    with torch.inference_mode():
        for fold,model in models.items():
            reference=model(**graph).float()
            with _autocast(device,precision):actual=model(**graph).float()
            cos=torch.nn.functional.cosine_similarity(reference,actual,dim=-1);minimum=float(cos.min().cpu())
            if not math.isfinite(minimum) or minimum<.999:raise ValueError('Actual AMP/FP32 sample parity failed')
            report.append({'fold':fold,'sample_rows':len(reference),'min_fp32_cosine':minimum,'max_absolute_difference':float((reference-actual).abs().max().cpu())})
    return report


def _rowproof(rows,start,stop,binding):
    return {'binding_sha256':binding,'start':start,'stop':stop,'row_keys_sha256':hashlib.sha256(rows.keys[start:stop].tobytes()).hexdigest()}


def _shards(output,rows,binding,shard_rows,resume,allow_pruned=False):
    result=[];gap=False
    for start in range(0,len(rows),shard_rows):
        stop=min(len(rows),start+shard_rows);folder=output/'shards'/f'rows_{start:012d}_{stop:012d}';receipt=folder/'complete.json'
        if folder.is_symlink():raise ValueError('Owned shard must not be a symlink')
        if not receipt.exists():
            gap=True
            if folder.exists():
                if not resume:raise ValueError('Uncommitted shard needs explicit resume')
                for p in folder.iterdir():
                    if p.is_symlink() or p.name not in {f'fold_{i}.npy' for i in range(5)}:raise ValueError('Unknown uncommitted shard file')
                    p.unlink()
            continue
        if gap:raise ValueError('Committed shard receipts must be contiguous')
        proof=_json(receipt)
        if any(proof.get(k)!=v for k,v in _rowproof(rows,start,stop,binding).items()):raise ValueError('Shard source/row binding mismatch')
        if set(proof.get('files',{}))!={f'fold_{i}.npy' for i in range(5)}:raise ValueError('Shard lacks one of five independent spaces')
        for name,d in proof['files'].items():
            p=folder/name
            if proof.get('files_pruned') is True:
                if not allow_pruned or p.exists():raise ValueError('Pruned shards require intact verified final arrays')
            elif proof.get('prune_intent') is True and allow_pruned:
                if p.exists() and (p.is_symlink() or _sha(p)!=d['sha256']):raise ValueError('Interrupted prune retained corrupt bytes')
            else:
                if p.is_symlink() or not p.is_file() or _sha(p)!=d['sha256']:raise ValueError('Completed shard bytes changed')
                _validate_array(p,stop-start)
        result.append((start,stop,folder,proof))
    return result


def _encode_shard(output,rows,start,stop,binding,models,executor,batch_size,cpu_task_rows,max_pending,device,precision,max_nodes,max_edges,stats):
    folder=output/'shards'/f'rows_{start:012d}_{stop:012d}';folder.mkdir(parents=True,exist_ok=True)
    arrays={f:np.lib.format.open_memmap(folder/f'fold_{f}.npy',mode='w+',dtype='<f2',shape=(stop-start,DIMENSION)) for f in range(5)}
    seen=np.zeros(stop-start,dtype=bool);pending={};cursor=start;ready=deque();ready_rows=0;precision_report=None
    def consume(force=False):
        nonlocal ready_rows,precision_report
        while ready_rows>=batch_size or force and ready_rows:
            amount=min(batch_size,ready_rows);chosen=[ready.popleft() for _ in range(amount)];ready_rows-=amount
            indices=np.asarray([r[0] for r in chosen],dtype=np.int64);features=[r[1] for r in chosen]
            if precision_report is None:precision_report=_precision(features,models,device,precision)
            for a,b,vectors in _encode(features,models,device,precision,max_nodes,max_edges,stats):
                positions=indices[a:b]-start
                if np.any(seen[positions]):raise RuntimeError('CPU completion replayed a row')
                for f,v in vectors.items():arrays[f][positions]=v
                seen[positions]=True
    try:
        while cursor<stop or pending:
            while cursor<stop and len(pending)<max_pending:
                source=rows.rows(cursor,min(stop,cursor+cpu_task_rows));cursor+=len(source)
                pending[executor.submit(_graph_task,source)]=source
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                source=pending.pop(future);values=future.result()
                if len(values)!=len(source):raise ValueError('CPU graph worker changed row coverage')
                for (index,key,text),(i,k,text_sha,graph) in zip(source,values):
                    if (i,k,text_sha)!=(index,key,hashlib.sha256(text.encode()).hexdigest()):raise ValueError('CPU graph worker changed row identity/input')
                    ready.append((index,graph));ready_rows+=1
                stats['literal_canonicalization_calls']+=len(values)
            consume()
        consume(force=True)
        if not seen.all():raise RuntimeError('A completed shard missed catalogue rows')
        for v in arrays.values():v.flush()
    finally:arrays.clear()
    files={}
    for f in range(5):
        p=folder/f'fold_{f}.npy';_validate_array(p,stop-start);files[p.name]=_array_details(p,folder)
    proof={**_rowproof(rows,start,stop,binding),'files':files,'precision_validation':precision_report,'rows_completed':stop-start,'files_pruned':False}
    _atomic(folder/'complete.json',proof)
    return start,stop,folder,proof


def _assemble(output,shards,rows):
    result=[]
    for f in range(5):
        target=output/f'fold_{f}'/'embeddings.npy';target.parent.mkdir(exist_ok=True)
        tmp=target.with_name('.embeddings.pending.npy');values=np.lib.format.open_memmap(tmp,mode='w+',dtype='<f2',shape=(rows,DIMENSION));cursor=0
        try:
            for start,stop,folder,proof in shards:
                if start!=cursor or _sha(folder/f'fold_{f}.npy')!=proof['files'][f'fold_{f}.npy']['sha256']:raise ValueError('Assembly shard order/hash changed')
                values[start:stop]=np.load(folder/f'fold_{f}.npy',mmap_mode='r',allow_pickle=False);cursor=stop
            if cursor!=rows:raise ValueError('Cannot assemble incomplete catalogue shards')
            values.flush()
        finally:del values
        _validate_array(tmp,rows);os.replace(tmp,target);result.append(_array_details(target,output))
    return result


def _verify_final(output,report,binding):
    if report.get('binding_sha256')!=binding or report.get('format')!=FORMAT or report.get('complete') is not True:raise ValueError('Completed producer binding differs')
    for d in [*report['folds'],report['mechanical_fingerprints']]:
        p=output/d['path']
        if p.is_symlink() or not p.is_file() or _sha(p)!=d['sha256']:raise ValueError('Completed final learned assets changed')
        if 'fold' in d:_validate_array(p,report['rows'])


def _prune(output,shards):
    removed=0
    for _,_,folder,proof in shards:
        if proof.get('files_pruned'):continue
        for name,d in proof['files'].items():
            p=folder/name
            if proof.get('prune_intent') is True and not p.exists():continue
            if p.is_symlink() or not p.is_file() or _sha(p)!=d['sha256']:raise ValueError('Only verified newly owned shard bytes may be pruned')
        proof['prune_intent']=True
        _atomic(folder/'complete.json',proof)
        for name in proof['files']:
            p=folder/name
            if p.exists():removed+=p.stat().st_size;p.unlink()
        proof.update(files_pruned=True,prune_intent=False,pruned_at_utc=datetime.now(timezone.utc).isoformat())
        _atomic(folder/'complete.json',proof)
    return removed


def embed_stage4_catalogue(*,candidate_db,fold_models,mechanical_manifest,cv_root,raw_train,metadata,
        observed_cache_manifest,output,workers=12,cpu_task_rows=256,batch_size=4096,shard_rows=65536,
        max_pending=None,max_nodes=750000,max_edges=2000000,device='cuda',precision='bf16',resume=False,
        prune_shards=False,reserve_bytes=1024**3):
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
        binding={'format':FORMAT,'candidate_db_cv_manifest_sha256':rows.sha,'row_keys_sha256':rows.manifest['files']['keys.npy']['sha256'],
            'fold_models_manifest_sha256':_sha(fold_models),'folds':proofs,'mechanical_fingerprints_sha256':fp_details['sha256'],
            'mechanical_graph':source_bindings(),'new_numeric_graph_source_sha256':hashlib.sha256(inspect.getsource(catalogue_graph_record).encode()).hexdigest(),
            'implementation_sha256':_sha(__file__),'rows':len(rows),'batch_size':batch_size,'cpu_task_rows':cpu_task_rows,
            'shard_rows':shard_rows,'precision':precision,'max_nodes':max_nodes,'max_edges':max_edges}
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
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_worker_init,
                initargs=(_sha(__file__),str(fp_path),_entity(fp_path),len(rows))) as executor:
            for start in range(completed,len(rows),shard_rows):
                stop=min(len(rows),start+shard_rows)
                shards.append(_encode_shard(output,rows,start,stop,bound,models,executor,batch_size,cpu_task_rows,
                    max_pending,device,precision,max_nodes,max_edges,stats))
                print(json.dumps({'event':'stage4_catalogue_shard_complete','completed_rows':stop,'total_rows':len(rows)}),flush=True)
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
            'formal_five_fold_models_verified':True,'formal_cv_completed':False,'kaggle_submitted':False}
        _verify_final(output,report,bound)
        _atomic(final,report)
        if prune_shards:
            report['new_shard_data_bytes_pruned_this_run']=_prune(output,shards);report['shard_pruning_complete']=True;_atomic(final,report)
        return report
