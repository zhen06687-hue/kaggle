#!/usr/bin/env python3
"""Build new Stage4 independent fold indices after genuine epoch completion."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate-db','fold-models','mechanical-manifest','cv-root','raw-train','metadata','observed-cache-manifest','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--cpu-task-rows',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=4096)
    p.add_argument('--shard-rows',type=int,default=65536)
    p.add_argument('--max-pending',type=int)
    p.add_argument('--max-nodes',type=int,default=750000)
    p.add_argument('--max-edges',type=int,default=2000000)
    p.add_argument('--precision',choices=('bf16','fp16','fp32'),default='bf16')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda',help='CPU is fixture-only, requires explicit fp32')
    p.add_argument('--reserve-bytes',type=int,default=1024**3)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--prune-shards',action='store_true',help='Remove only this new run verified redundant shard data after final validation; retain receipts')
    return p


def main(argv=None):
    args=parser().parse_args(argv);sys.path.insert(0,str(PROJECT))
    from src.retrieval.stage4_embeddings import embed_stage4_catalogue
    result=embed_stage4_catalogue(**vars(args))
    print(json.dumps({'format':result['format'],'rows':result['rows'],'complete':result['complete'],
        'cv_use_allowed':result['cv_use_allowed'],'formal_cv_completed':False,
        'canonicalization_elided':result['canonicalization_elided'],'old_learned_vectors_reused':False}))
    return 0


if __name__=='__main__':raise SystemExit(main())
