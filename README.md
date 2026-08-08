# Medical OoD Performance Prediction Pipeline

This pipeline follows the fixed-fold protocol:

1. `train_models.py`: train one classifier for one dataset/backbone/held-out-domain/seed and cache the fixed source/target outputs.
2. `run_estimators.py`: load the cached model/output and run ATC, DoC, Mandoline, COT, ProjNorm, and MaNo without retraining.
3. `merge_results.py`: merge all fold CSVs and compute summary metrics.

The true target accuracy/error is computed once per fold and reused across all methods. The merged fold invariance CSV verifies this.

## Run order

Example for Camelyon17 ResNet-18:

```bash
bash run_train_camelyon.sh
bash run_estimators_camelyon.sh
```

For other datasets:

```bash
bash run_train_chexpert.sh
bash run_estimators_chexpert.sh

bash run_train_retouch.sh
bash run_estimators_retouch.sh

bash run_train_mnm2.sh
bash run_estimators_mnm2.sh
```

## Paths

Set dataset paths using environment variables if your folder layout differs:

```bash
export CAMELYON17_ROOT=/path/to/camelyon17_v1.0
export CHEXPERT_ROOT=/path/to/CheXpert-v1.0-small
export RETOUCH_ROOT=/path/to/RETOUCH_binary
export MNM2_MANIFEST=/path/to/mnms_binary_manifest.csv
```

## Backbones

To run ResNet-50 or DenseNet-121:

```bash
BACKBONE=resnet50 OUTPUT_ROOT=outputs/camelyon17_resnet50_cache FINAL_DIR=outputs/camelyon17_resnet50_final bash run_train_camelyon.sh
BACKBONE=resnet50 OUTPUT_ROOT=outputs/camelyon17_resnet50_cache FINAL_DIR=outputs/camelyon17_resnet50_final bash run_estimators_camelyon.sh
```

Use `BACKBONE=densenet121` similarly.
