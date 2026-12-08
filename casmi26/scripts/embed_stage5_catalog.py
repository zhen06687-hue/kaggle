#!/usr/bin/env python3
"""Encode every Stage5 catalogue row in five fresh fold spaces; preserve Stage4 assets."""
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
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--cpu-task-rows',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=8192)
    p.add_argument('--shard-rows',type=int,default=65536)
    p.add_argument('--max-pending',type=int)
    p.add_argument('--numeric-graph-cache',type=Path,help='Completed source-bound compressed numerical graphs; skips fresh CPU Canonicalize only')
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
    from src.retrieval.stage5_training_embeddings import embed_stage5_catalogue
    result=embed_stage5_catalogue(**vars(args))
    print(json.dumps({'format':result['format'],'rows':result['rows'],'complete':result['complete'],
        'cv_use_allowed':result['cv_use_allowed'],'formal_cv_completed':False,
        'canonicalization_elided':result['canonicalization_elided'],'old_learned_vectors_reused':False}))
    return 0


if __name__=='__main__':raise SystemExit(main())
