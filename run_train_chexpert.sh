#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
ROOT_DIR=${CHEXPERT_ROOT:-../data/CheXpert-v1.0-small}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/chexpert_resnet18_cache}
BACKBONE=${BACKBONE:-resnet18}
EPOCHS=${EPOCHS:-5}
PATIENCE=${PATIENCE:-3}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-2}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
IMG_SIZE=${IMG_SIZE:-224}
LABEL_COL=${CHEXPERT_LABEL_COL:-Pleural Effusion}
MAX_PER_DOMAIN=${CHEXPERT_MAX_SAMPLES_PER_DOMAIN:-0}

DOMAINS=(AP PA)
SEEDS=(7 11 21)

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "ERROR: CHEXPERT_ROOT/root dir not found: $ROOT_DIR" >&2
  exit 1
fi
if [[ ! -f "$ROOT_DIR/train.csv" ]]; then
  echo "ERROR: train.csv not found in $ROOT_DIR" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

for heldout in "${DOMAINS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    OUT="$OUTPUT_ROOT/h${heldout}_s${seed}"
    echo "================================================================================"
    echo "TRAIN CheXpert | backbone=$BACKBONE | heldout=$heldout | seed=$seed"
    echo "================================================================================"
    $PYTHON train_models.py \
      --dataset_name CheXpert \
      --dataset_mode chexpert \
      --root_dir "$ROOT_DIR" \
      --domains "${DOMAINS[@]}" \
      --only_heldout "$heldout" \
      --chexpert_train_csv train.csv \
      --chexpert_label_col "$LABEL_COL" \
      --chexpert_max_samples_per_domain "$MAX_PER_DOMAIN" \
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
