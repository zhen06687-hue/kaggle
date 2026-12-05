#!/usr/bin/env bash
# Ten permitted elements with explicit atom-count/search budgets. All misses count in CV.
# Run under the control-plane guarded AutoDL job; this script never powers off.
set -euo pipefail
root=/root/autodl-tmp/casmi26
py="$root/venv/bin/python"
script="$root/control_repo/casmi26/scripts/train_stage3_formula.py"
config="$root/control_repo/casmi26/configs/stage3_formula_10elements.json"
for fold in 0 1 2 3 4; do
  "$py" "$script" --mode train --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" --cv-root "$root/cv_splits" --cache "$root/stage3/observed_cache" --identity-cache "$root/identity_cache" --output "$root/stage3/formula/fold_$fold" --fold "$fold" --workers 8 --universe-cache "$root/stage3/formula/universe_cache" --config "$config"
  "$py" "$script" --mode evaluate --raw-train "$root/raw/train.parquet" --metadata "$root/processed/clean_train_meta.parquet" --cv-root "$root/cv_splits" --checkpoint "$root/stage3/formula/fold_$fold/formula_weights.pt" --output "$root/stage3/formula/fold_$fold" --fold "$fold" --device cuda --expected-molecules 250
 done
"$py" "$script" --mode aggregate --output "$root/stage3/formula" --expected-molecules 1250 --reports "$root/stage3/formula/fold_0/formula_recall.json" "$root/stage3/formula/fold_1/formula_recall.json" "$root/stage3/formula/fold_2/formula_recall.json" "$root/stage3/formula/fold_3/formula_recall.json" "$root/stage3/formula/fold_4/formula_recall.json"
