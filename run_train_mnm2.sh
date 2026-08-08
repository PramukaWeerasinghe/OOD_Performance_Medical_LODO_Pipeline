#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
MANIFEST=${MNM2_MANIFEST:-manifests/mnms_binary_manifest.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/mnm2_resnet18_cache}
BACKBONE=${BACKBONE:-resnet18}
EPOCHS=${EPOCHS:-5}
PATIENCE=${PATIENCE:-3}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
NUM_WORKERS=${NUM_WORKERS:-2}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
IMG_SIZE=${IMG_SIZE:-224}

DOMAINS=("GE MEDICAL SYSTEMS" "Philips Medical Systems" "SIEMENS")
SEEDS=(7 11 21)

if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: MNM2_MANIFEST not found: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

for heldout in "${DOMAINS[@]}"; do
  SAFE_HELDOUT=$(echo "$heldout" | tr ' /' '__')
  for seed in "${SEEDS[@]}"; do
    OUT="$OUTPUT_ROOT/h${SAFE_HELDOUT}_s${seed}"
    echo "================================================================================"
    echo "TRAIN MNM2 | backbone=$BACKBONE | heldout=$heldout | seed=$seed"
    echo "================================================================================"
    $PYTHON train_models.py \
      --dataset_name MNM2 \
      --dataset_mode manifest_mnm2 \
      --manifest_csv "$MANIFEST" \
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
