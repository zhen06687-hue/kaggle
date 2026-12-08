#!/usr/bin/env python3
"""Non-release worst-padding CUDA capacity probe; never changes training recipe.

Uses a full [B,8,256] spectrum tensor and the longest audited training SMILES
for the true positive/hard-negative molecular towers. Synthetic peaks are for
allocation stress only; losses are never called validation or training scores.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent-checkpoint", "metadata", "train-indices", "graph-cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(20, 40, 80, 160), default=40)
    parser.add_argument("--spectra", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--peaks", type=int, choices=range(1, 257), default=256)
    parser.add_argument("--hard-negatives", type=int, default=15)
    args = parser.parse_args(argv)
    import polars as pl
    import torch
    from src.models.jestr_mist_retriever import (HierarchicalSpectrumEncoder, MolecularGraphEncoder,
        molecular_graph_batch, configure_molecular_graph_disk_cache)
    from src.models.stage4_losses import stage4_retrieval_loss, fingerprint_gradient_probe
    from src.pipeline.stage3 import write_json
    from src.utils.artifacts import sha256_file
    if args.output.exists():
        raise FileExistsError("Capacity receipt is immutable; choose a new output")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Actual CUDA BF16 required")
    start = time.perf_counter()
    torch.manual_seed(73)
    torch.cuda.manual_seed_all(73)
    raw = torch.load(args.parent_checkpoint, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    spectrum = HierarchicalSpectrumEncoder(d_model=cfg.get("d_model", 512), num_layers=cfg.get("spectrum_layers", 6)).cuda().train()
    molecular = MolecularGraphEncoder().cuda().train()
    spectrum.load_state_dict(raw["spectrum"], strict=True)
    molecular.load_state_dict(raw["molecular"], strict=True)
    del raw
    configure_molecular_graph_disk_cache(str(args.graph_cache), read_only=True)
    indices = pl.read_parquet(args.train_indices, columns=["row_id"])
    selected = (pl.read_parquet(args.metadata, columns=["row_id", "normalized_smiles"])
        .join(indices, on="row_id", how="inner").select("normalized_smiles").unique()
        .with_columns(pl.col("normalized_smiles").str.len_chars().alias("length"))
        .sort("length", descending=True))
    b, s, p, k = args.batch_size, args.spectra, args.peaks, args.hard_negatives
    texts = selected.head(b * (k + 1))["normalized_smiles"].to_list()
    if len(texts) != b * (k + 1):
        raise ValueError("Capacity graph pool needs the requested number of distinct inputs")
    optimizer = torch.optim.AdamW(list(spectrum.parameters()) + list(molecular.parameters()), lr=5e-5)
    inputs = {"mz": torch.rand((b, s, p), device="cuda") * 1200,
        "intensity": torch.rand((b, s, p), device="cuda"),
        "peak_mask": torch.ones((b, s, p), device="cuda", dtype=torch.bool),
        "precursor_mz": torch.full((b, s), 1200., device="cuda"),
        "metadata": torch.rand((b, s, 8), device="cuda"),
        "spectrum_mask": torch.ones((b, s), device="cuda", dtype=torch.bool)}
    receipt = {"kind": "stage5_nonrelease_worst_padding_capacity", "batch_size": b,
        "spectra": s, "peaks": p, "hard_negatives": k, "synthetic_allocation_probe": True,
        "formal_training_completed": False, "raw_parent_sha256": sha256_file(args.parent_checkpoint),
        "gpu": torch.cuda.get_device_name(), "actual_cuda": True}
    try:
        torch.cuda.reset_peak_memory_stats()
        graph = molecular_graph_batch(texts, device="cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            spec, mol = spectrum(**inputs), molecular(**graph)
            loss = stage4_retrieval_loss(spec["embedding"], mol[:b], spec["fingerprint_logits"],
                graph["fingerprints"][:b], hard_negative_embeddings=mol[b:].reshape(b, k, -1),
                fingerprint_weight=1.5, pos_weight=30., bce_weight=1.25, cosine_weight=1.5)
        probe = fingerprint_gradient_probe(loss, spectrum.molecule_cls)
        loss["loss"].backward()
        torch.nn.utils.clip_grad_norm_(list(spectrum.parameters()) + list(molecular.parameters()), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        receipt.update(status="CAPACITY_STEP_COMPLETED", optimizer_steps=1,
            graph_nodes=len(graph["node_features"]), graph_edges=graph["edge_index"].shape[1],
            **probe, fingerprint_head_gradient_l2=float(spectrum.fingerprint_head.weight.grad.float().norm()))
    except torch.cuda.OutOfMemoryError:
        receipt.update(status="ACTUAL_CUDA_OOM", optimizer_steps=0)
    receipt.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), elapsed_seconds=time.perf_counter() - start)
    write_json(args.output, receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if receipt["status"] == "CAPACITY_STEP_COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
