#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/retouch_resnet18_cache}
FINAL_DIR=${FINAL_DIR:-outputs/retouch_resnet18_final}
BACKBONE=${BACKBONE:-resnet18}
PROJNORM_ITERS=${PROJNORM_ITERS:-50}

DOMAINS=(Training_Cirrus Training_Spectralis Training_Topcon)
SEEDS=(7 11 21)

for heldout in "${DOMAINS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    CACHE="$OUTPUT_ROOT/h${heldout}_s${seed}"
    if [[ ! -f "$CACHE/fold_metadata.json" ]]; then
      echo "ERROR: missing cache: $CACHE" >&2
      exit 1
    fi
    echo "================================================================================"
    echo "ESTIMATORS RETOUCH | backbone=$BACKBONE | heldout=$heldout | seed=$seed"
    echo "================================================================================"
    $PYTHON run_estimators.py \
      --cache_dir "$CACHE" \
      --output_dir "$CACHE" \
      --projnorm_pseudo_iters "$PROJNORM_ITERS"
  done
done

$PYTHON merge_results.py \
  --input_root "$OUTPUT_ROOT" \
  --output_dir "$FINAL_DIR" \
  --prefix "RETOUCH_${BACKBONE}"
