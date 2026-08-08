#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/mnm2_resnet18_cache}
FINAL_DIR=${FINAL_DIR:-outputs/mnm2_resnet18_final}
BACKBONE=${BACKBONE:-resnet18}
PROJNORM_ITERS=${PROJNORM_ITERS:-50}

DOMAINS=("GE MEDICAL SYSTEMS" "Philips Medical Systems" "SIEMENS")
SEEDS=(7 11 21)

for heldout in "${DOMAINS[@]}"; do
  SAFE_HELDOUT=$(echo "$heldout" | tr ' /' '__')
  for seed in "${SEEDS[@]}"; do
    CACHE="$OUTPUT_ROOT/h${SAFE_HELDOUT}_s${seed}"
    if [[ ! -f "$CACHE/fold_metadata.json" ]]; then
      echo "ERROR: missing cache: $CACHE" >&2
      exit 1
    fi
    echo "================================================================================"
    echo "ESTIMATORS MNM2 | backbone=$BACKBONE | heldout=$heldout | seed=$seed"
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
  --prefix "MNM2_${BACKBONE}"
