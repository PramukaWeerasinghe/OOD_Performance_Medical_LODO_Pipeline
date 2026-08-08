import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

import ood_core as core


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def parse_args():
    parser = argparse.ArgumentParser(description="Run all estimators from one cached fixed fold.")
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--mandoline_min_pos", type=int, default=None)
    parser.add_argument("--projnorm_pseudo_iters", type=int, default=None)
    parser.add_argument("--projnorm_pseudo_lr", type=float, default=None)
    parser.add_argument("--mano_norm_type", type=int, default=None)
    return parser.parse_args()


def require_file(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(path)


def load_cached_args(meta: Dict[str, Any], cli_args) -> argparse.Namespace:
    cfg = dict(meta["config"])
    cfg["device"] = cli_args.device
    if cli_args.mandoline_min_pos is not None:
        cfg["mandoline_min_pos"] = cli_args.mandoline_min_pos
    if cli_args.projnorm_pseudo_iters is not None:
        cfg["projnorm_pseudo_iters"] = cli_args.projnorm_pseudo_iters
    if cli_args.projnorm_pseudo_lr is not None:
        cfg["projnorm_pseudo_lr"] = cli_args.projnorm_pseudo_lr
    if cli_args.mano_norm_type is not None:
        cfg["mano_norm_type"] = cli_args.mano_norm_type
    return argparse.Namespace(**cfg)


def add_accuracy_row(long_rows: List[Dict[str, Any]], meta: Dict[str, Any], method: str, pred_acc: float) -> None:
    true_acc = float(meta["true_acc"])
    mae_prediction = float(abs(pred_acc - true_acc)) if np.isfinite(pred_acc) else np.nan
    mae_naive = float(meta["mae_naive"])
    denom = mae_naive if mae_naive > 1e-12 else np.nan
    long_rows.append(
        {
            "dataset": meta["dataset"],
            "fold_id": meta["fold_id"],
            "heldout_domain": meta["heldout_domain"],
            "source_domains": "+".join(meta["source_domains"]),
            "domain_pair": meta["domain_pair"],
            "method": method,
            "backbone": meta["backbone"],
            "seed": int(meta["seed"]),
            "source_val_acc": float(meta["source_val_acc"]),
            "source_error": float(meta["source_error"]),
            "true_acc": true_acc,
            "true_error": float(meta["true_error"]),
            "pred_acc": float(pred_acc) if np.isfinite(pred_acc) else np.nan,
            "pred_error": float(1.0 - pred_acc) if np.isfinite(pred_acc) else np.nan,
            "score": np.nan,
            "mae_naive": mae_naive,
            "mae_prediction": mae_prediction,
            "normalized_error": mae_prediction / denom if np.isfinite(mae_prediction) else np.nan,
        }
    )


def add_score_row(long_rows: List[Dict[str, Any]], meta: Dict[str, Any], method: str, score: float) -> None:
    long_rows.append(
        {
            "dataset": meta["dataset"],
            "fold_id": meta["fold_id"],
            "heldout_domain": meta["heldout_domain"],
            "source_domains": "+".join(meta["source_domains"]),
            "domain_pair": meta["domain_pair"],
            "method": method,
            "backbone": meta["backbone"],
            "seed": int(meta["seed"]),
            "source_val_acc": float(meta["source_val_acc"]),
            "source_error": float(meta["source_error"]),
            "true_acc": float(meta["true_acc"]),
            "true_error": float(meta["true_error"]),
            "pred_acc": np.nan,
            "pred_error": np.nan,
            "score": float(score) if np.isfinite(score) else np.nan,
            "mae_naive": float(meta["mae_naive"]),
            "mae_prediction": np.nan,
            "normalized_error": np.nan,
        }
    )


def main() -> None:
    cli_args = parse_args()
    core.ensure_dir(cli_args.output_dir)

    meta_path = os.path.join(cli_args.cache_dir, "fold_metadata.json")
    arrays_path = os.path.join(cli_args.cache_dir, "fold_outputs.npz")
    ckpt_path = os.path.join(cli_args.cache_dir, "model.pt")
    for path in [meta_path, arrays_path, ckpt_path]:
        require_file(path)

    with open(meta_path, "r") as f:
        meta = json.load(f)

    args = load_cached_args(meta, cli_args)
    device = core.pick_device(args.device)
    args.device_obj = device
    args.current_seed = int(meta["seed"])
    core.patch_mandoline_runtime()

    src_val_df = pd.read_csv(os.path.join(cli_args.cache_dir, "src_val_df.csv"))
    tgt_unl_df = pd.read_csv(os.path.join(cli_args.cache_dir, "tgt_unl_df.csv"))

    arrays = np.load(arrays_path)
    src_probs = arrays["src_probs"]
    src_y = arrays["src_y"]
    tgt_unl_probs = arrays["tgt_unl_probs"]

    model = core.build_model(
        backbone=meta["backbone"],
        num_classes=2,
        pretrained=not bool(getattr(args, "no_pretrained", False)),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    print("\n================ STAGE 2: ESTIMATORS FROM CACHE ================")
    print("Fold:", meta["fold_id"])
    print(
        f"Fixed source val acc={meta['source_val_acc']:.4f} | "
        f"Fixed true target acc={meta['true_acc']:.4f} | "
        f"Naive MAE={meta['mae_naive']:.4f}"
    )

    # Accuracy-based predictors
    atc_thr, _ = core.fit_atc_threshold(src_probs, src_y)
    atc_pred = core.atc_predict(tgt_unl_probs, atc_thr)

    src_acc_doc, ac_src = core.average_confidence_correctness(src_probs, src_y)
    ac_tgt = core.average_confidence_unlabeled(tgt_unl_probs)
    doc_pred = core.doc_predict(src_acc_doc, ac_src, ac_tgt)

    mand_pred = core.mandoline_predict(model, src_val_df, tgt_unl_df, args, device)

    cot_pred, cot_err = core.cot_predict(src_y, tgt_unl_probs)

    # Score-based predictors
    pn_score = core.projnorm_score(model, tgt_unl_df, args, device, seed=int(meta["seed"]) + 5000)
    mn_score = core.mano_score(model, tgt_unl_df, args, device)

    detailed = {
        "dataset": meta["dataset"],
        "dataset_mode": meta["dataset_mode"],
        "backbone": meta["backbone"],
        "seed": int(meta["seed"]),
        "heldout_domain": meta["heldout_domain"],
        "fold_id": meta["fold_id"],
        "domain_pair": meta["domain_pair"],
        "source_domains": "+".join(meta["source_domains"]),
        "source_val_acc": float(meta["source_val_acc"]),
        "source_error": float(meta["source_error"]),
        "target_test_acc": float(meta["true_acc"]),
        "true_target_error": float(meta["true_error"]),
        "mae_naive": float(meta["mae_naive"]),
        "atc_pred_target_acc": float(atc_pred),
        "atc_abs_error": abs(float(atc_pred) - float(meta["true_acc"])),
        "doc_pred_target_acc": float(doc_pred),
        "doc_abs_error": abs(float(doc_pred) - float(meta["true_acc"])),
        "mandoline_pred_target_acc": float(mand_pred) if np.isfinite(mand_pred) else np.nan,
        "mandoline_abs_error": abs(float(mand_pred) - float(meta["true_acc"])) if np.isfinite(mand_pred) else np.nan,
        "cot_pred_target_acc": float(cot_pred) if np.isfinite(cot_pred) else np.nan,
        "cot_abs_error": abs(float(cot_pred) - float(meta["true_acc"])) if np.isfinite(cot_pred) else np.nan,
        "cot_pred_target_error": float(cot_err) if np.isfinite(cot_err) else np.nan,
        "projnorm_score": float(pn_score),
        "mano_score": float(mn_score),
        "n_source_train": int(meta["n_source_train"]),
        "n_source_val": int(meta["n_source_val"]),
        "n_target_unlabeled": int(meta["n_target_unlabeled"]),
        "n_target_test": int(meta["n_target_test"]),
    }

    long_rows: List[Dict[str, Any]] = []
    add_accuracy_row(long_rows, meta, "ATC", float(atc_pred))
    add_accuracy_row(long_rows, meta, "DoC", float(doc_pred))
    add_accuracy_row(long_rows, meta, "Mandoline", float(mand_pred) if np.isfinite(mand_pred) else np.nan)
    add_accuracy_row(long_rows, meta, "COT", float(cot_pred) if np.isfinite(cot_pred) else np.nan)
    add_score_row(long_rows, meta, "ProjNorm", float(pn_score))
    add_score_row(long_rows, meta, "MaNo", float(mn_score))

    prefix = f"{meta['dataset']}_{meta['backbone']}_h{str(meta['heldout_domain']).replace(' ', '_')}_s{meta['seed']}"
    detailed_csv = os.path.join(cli_args.output_dir, f"{prefix}_detailed_results.csv")
    long_csv = os.path.join(cli_args.output_dir, f"{prefix}_lodo_results_long.csv")
    invariant_csv = os.path.join(cli_args.output_dir, f"{prefix}_fold_invariance_check.csv")
    json_path = os.path.join(cli_args.output_dir, f"{prefix}_results.json")

    detailed_df = pd.DataFrame([detailed])
    long_df = pd.DataFrame(long_rows)
    invariant = long_df.groupby("fold_id")[["true_acc", "true_error", "source_val_acc", "mae_naive"]].nunique(dropna=False)
    if (invariant > 1).any(axis=None):
        print(invariant)
        raise RuntimeError("Fold invariance check failed.")

    detailed_df.to_csv(detailed_csv, index=False)
    long_df.to_csv(long_csv, index=False)
    invariant.to_csv(invariant_csv)
    save_json({"metadata": meta, "detailed": detailed, "long_rows": long_rows}, json_path)

    print(
        f"ATC={atc_pred:.4f} | DoC={doc_pred:.4f} | Mandoline={mand_pred:.4f} | "
        f"COT={cot_pred:.4f} | ProjNorm={pn_score:.4f} | MaNo={mn_score:.6f}"
    )
    print("\nSaved:")
    print(" ", detailed_csv)
    print(" ", long_csv)
    print(" ", invariant_csv)
    print(" ", json_path)


if __name__ == "__main__":
    main()
