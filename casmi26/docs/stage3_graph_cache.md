# Shared mechanical graph-byte cache

The optional cache removes repeated CPU graph canonicalization across independent training processes. It stores the **unchanged** `_immutable_molecular_features.__wrapped__` output: node/edge feature bytes and packed Morgan/MACCS bits. It never stores model weights, learned embeddings, predictions, labels, or fold roles. The existing identity helper and graph feature schema are unchanged.

Build once on the AutoDL persistent disk using a structure metadata table:

```sh
python scripts/build_stage3_graph_cache.py \
  --metadata /root/autodl-tmp/casmi26/processed/clean_train_meta.parquet \
  --output /root/autodl-tmp/casmi26/mechanical_graph_cache --workers 8
```

Only `normalized_smiles` is read. The builder streams Parquet batches into a disk-backed unique-input queue; it submits at most `2 × workers` graph batches to spawned CPU workers. The parent is the only SQLite writer. Charged/invalid graphs are counted and remain uncached; a training request for such a graph still uses the unchanged helper and raises its normal error. Failed builds can be rerun: existing valid records are verified and reused. `prebuild_manifest.json` reports the actual unique strings, computed/cached/invalid counts, source hash, policy flags, and implementation bindings.

Opt in for a **new** trainer process:

```sh
python scripts/train_stage3.py ... \
  --graph-cache /root/autodl-tmp/casmi26/mechanical_graph_cache
```

The trainer opens SQLite read-only. WAL allows concurrent prebuild writes and multiple trainers. Missing rows fall back to the original helper and in-process LRU; corrupt or incompatible rows fail rather than falling back. A running trainer is unaffected by creating this cache or changing source files on disk.

Keys bind the exact original SMILES, single-component/unknown-element policy flags, and graph schema. The database binds the pinned RDKit version, helper source SHA-256, cache implementation SHA-256, and format. Each immutable record has a SHA-256 and fixed-layout shape checks. Existing records cannot be replaced by different bytes. The cache uses a fixed binary codec, not pickle. Returned tensors are newly allocated, so caller mutation cannot poison future batches. The default path is `None`, preserving the previous behavior.

`TrainingConfig.graph_disk_cache` is a mechanical execution option. Exact resume validation ignores only this optional path (including its absence from older checkpoints); learning rates, architecture, step counts, sampling, optimizer/RNG state, fold/data bindings, and all other recipe fields remain strict. Optional cache hit/miss statistics appear in training progress and the final training report, with no changes to training provenance. The plan runner may pass `--graph-cache` to future retriever jobs.

Do not replace an input SMILES with a cached canonical SMILES to shortcut bounded canonicalization. Prebuilding the original helper preserves exact feature bytes and avoids representation-sensitive changes. Cache files and raw structure queues stay private on persistent storage and do not belong in Git.
