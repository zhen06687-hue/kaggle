#!/usr/bin/env bash
# Run only after actual complete strict Nested OOF. The controller owns archival
# and shutdown. No Kaggle upload/submission or power command is performed here.
set -euo pipefail
root="${CASMI_ROOT:-/root/autodl-tmp/casmi26}"
py="$root/venv/bin/python"
source_root="$root/control_repo/casmi26"
selection="${CASMI_STAGE3_SELECTION_REPORT:-$root/stage3/oof/stage3_oof_results.json}"
formula_config="${CASMI_STAGE3_FORMULA_CONFIG:-$source_root/configs/stage3_formula_10elements.json}"
retriever="$root/stage3/models/production/retriever"
formula="$root/stage3/models/production/formula"
resume_args=()
graph_args=()
embedding_args=()
if test -f "$retriever/training_state.pt"; then
  resume_args=(--resume "$retriever/training_state.pt")
fi
if test -n "${CASMI_GRAPH_CACHE:-}"; then
  graph_args=(--graph-cache "$CASMI_GRAPH_CACHE")
fi
if test -f "$root/release/catalogue_embedding_job/binding.json"; then
  embedding_args=(--resume)
fi
"$py" "$source_root/scripts/train_stage3.py" \
  --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" \
  --cv-root "$root/cv_splits" --cache "$root/stage3/observed_cache" --identity-cache "$root/identity_cache" \
  --output "$retriever" --production-all-clean --cv-selection-report "$selection" \
  --d-model 512 --spectrum-layers 6 --batch-size 16 --pretrain-steps 10000 --finetune-steps 2000 \
  "${graph_args[@]}" "${resume_args[@]}"
"$py" "$source_root/scripts/train_stage3_formula.py" \
  --mode train --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" \
  --cache "$root/stage3/observed_cache" --identity-cache "$root/identity_cache" \
  --universe-cache "$root/stage3/formula_universe_cache" --output "$formula" --config "$formula_config" \
  --production-all-clean --cv-selection-report "$selection" \
  --init-spectrum-checkpoint "$retriever/retriever_weights.pt"
"$py" "$source_root/scripts/embed_stage3_catalog.py" \
  --candidate-db "$root/candidate_db" --checkpoint "$retriever/retriever_weights.pt" \
  --training-audit "$retriever/production_training_audit.json" \
  --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" \
  --train-indices "$retriever/production_manifest/train_indices.parquet" \
  --cv-selection-report "$selection" --observed-cache-manifest "$root/stage3/observed_cache/manifest.json" \
  --cv-manifest "$root/release/candidate_db_cv_manifest.json" \
  --output "$root/release/catalogue_embedding_job" --workers 16 --batch-size 128 --shard-rows 8192 \
  --device cuda "${embedding_args[@]}"
