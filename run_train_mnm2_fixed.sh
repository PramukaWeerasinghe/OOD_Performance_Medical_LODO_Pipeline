#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}

# This must be the directory that contains data/MnM2/ because the manifest
# stores paths such as data/MnM2/dataset/001/001_SA_ED.nii.gz.
PROJECT_ROOT=${MNM2_PROJECT_ROOT:-..}
MANIFEST=${MNM2_MANIFEST:-${PROJECT_ROOT}/data/MnM2/mnm2_slice_manifest.csv}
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
DEVICE=${DEVICE:-auto}

DOMAINS=("GE MEDICAL SYSTEMS" "Philips Medical Systems" "SIEMENS")
SEEDS=(7 11 21)

if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "ERROR: M&Ms-2 project root not found: ${PROJECT_ROOT}"
  exit 1
fi

if [[ ! -f "${MANIFEST}" ]]; then
  echo "ERROR: M&Ms-2 manifest not found: ${MANIFEST}"
  exit 1
fi

# Verify that at least the first manifest image can be resolved from PROJECT_ROOT.
FIRST_IMAGE=$(awk -F',' 'NR==2 {print $4}' "${MANIFEST}")
if [[ -z "${FIRST_IMAGE}" ]]; then
  echo "ERROR: Could not read the first image_path from ${MANIFEST}"
  exit 1
fi

if [[ "${FIRST_IMAGE}" = /* ]]; then
  FIRST_RESOLVED="${FIRST_IMAGE}"
elif [[ -f "${FIRST_IMAGE}" ]]; then
  FIRST_RESOLVED="${FIRST_IMAGE}"
else
  FIRST_RESOLVED="${PROJECT_ROOT}/${FIRST_IMAGE}"
fi

if [[ ! -f "${FIRST_RESOLVED}" ]]; then
  echo "ERROR: The first manifest image could not be resolved."
  echo "Manifest value : ${FIRST_IMAGE}"
  echo "Tried          : ${FIRST_RESOLVED}"
  echo "Set MNM2_PROJECT_ROOT to the directory immediately above data/."
  exit 1
fi

echo "[OK] Manifest: ${MANIFEST}"
echo "[OK] Project root: ${PROJECT_ROOT}"
echo "[OK] Example image: ${FIRST_RESOLVED}"

is_complete_fold() {
  local out="$1"
  [[ -f "${out}/fold_metadata.json" && \
     -f "${out}/fold_outputs.npz" && \
     -f "${out}/model.pt" && \
     -f "${out}/src_train_df.csv" && \
     -f "${out}/src_val_df.csv" && \
     -f "${out}/tgt_unl_df.csv" && \
     -f "${out}/tgt_test_df.csv" ]]
}

is_partial_fold() {
  local out="$1"
  [[ -d "${out}" ]] && find "${out}" -maxdepth 1 -type f -print -quit 2>/dev/null | grep -q .
}

safe_name() {
  printf '%s' "$1" | tr ' /\\' '___'
}

for heldout in "${DOMAINS[@]}"; do
  SAFE_HELDOUT=$(safe_name "${heldout}")

  for seed in "${SEEDS[@]}"; do
    OUT="${OUTPUT_ROOT}/h${SAFE_HELDOUT}_s${seed}"

    if is_complete_fold "${OUT}"; then
      echo "Skipping completed fold: M&Ms-2 heldout=${heldout}, seed=${seed}"
      continue
    fi

    if is_partial_fold "${OUT}"; then
      echo "Partial/incomplete cache detected: ${OUT}"
      echo "Removing incomplete folder and retraining this fold..."
      rm -rf "${OUT}"
    fi

    echo "============================================================"
    echo "Training M&Ms-2 | heldout=${heldout} | seed=${seed}"
    echo "Output: ${OUT}"
    echo "============================================================"

    "${PYTHON}" train_models.py \
      --dataset_name MNM2 \
      --dataset_mode manifest_mnm2 \
      --root_dir "${PROJECT_ROOT}" \
      --manifest_csv "${MANIFEST}" \
      --domains "${DOMAINS[@]}" \
      --only_heldout "${heldout}" \
      --backbone "${BACKBONE}" \
      --seed "${seed}" \
      --epochs "${EPOCHS}" \
      --early_stopping_patience "${PATIENCE}" \
      --batch_size "${BATCH_SIZE}" \
      --eval_batch_size "${EVAL_BATCH_SIZE}" \
      --lr "${LR}" \
      --weight_decay "${WEIGHT_DECAY}" \
      --img_size "${IMG_SIZE}" \
      --num_workers "${NUM_WORKERS}" \
      --device "${DEVICE}" \
      --output_dir "${OUT}"
  done
done

echo "All available M&Ms-2 training folds completed or skipped."
