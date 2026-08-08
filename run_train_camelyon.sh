#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
ROOT_DIR=${CAMELYON17_ROOT:-../data/camelyon17_v1.0}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/camelyon17_resnet18_cache}
BACKBONE=${BACKBONE:-resnet18}
EPOCHS=${EPOCHS:-5}
PATIENCE=${PATIENCE:-3}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-2}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
IMG_SIZE=${IMG_SIZE:-224}

DOMAINS=(0 1 2 3 4)
SEEDS=(7 11 21)

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: CAMELYON17_ROOT/root dir not found: $ROOT_DIR" >&2
  exit 1
fi
if [[ ! -f "$ROOT_DIR/metadata.csv" ]]; then
  echo "ERROR: metadata.csv not found in $ROOT_DIR" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

for heldout in "${DOMAINS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    OUT="$OUTPUT_ROOT/h${heldout}_s${seed}"
    echo "================================================================================"
    echo "TRAIN Camelyon17 | backbone=$BACKBONE | heldout=$heldout | seed=$seed"
    echo "================================================================================"
    $PYTHON train_models.py \
      --dataset_name Camelyon17 \
      --dataset_mode camelyon17 \
      --root_dir "$ROOT_DIR" \
      --metadata_csv metadata.csv \
      --domains "${DOMAINS[@]}" \
      --only_heldout "$heldout" \
      --backbone "$BACKBONE" \
      --seed "$seed" \
      --epochs "$EPOCHS" \
      --early_stopping_patience "$PATIENCE" \
      --batch_size "$BATCH_SIZE" \
      --eval_batch_size "$EVAL_BATCH_SIZE" \
      --lr "$LR" \
      --weight_decay "$WEIGHT_DECAY" \
      --img_size "$IMG_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --device auto \
      --output_dir "$OUT"
  done
done
