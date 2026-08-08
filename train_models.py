import argparse
import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

import ood_core as core


def safe_name(x: str) -> str:
    return str(x).replace(" ", "_").replace("/", "_").replace("\\", "_")


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def resolve_existing_path(path_value: str, root_dir: str, manifest_csv: str) -> str:
    """Resolve an absolute, working-directory-relative, root-relative, or manifest-relative path."""
    raw = os.path.expanduser(os.path.expandvars(str(path_value).strip()))
    if not raw:
        raise ValueError("Encountered an empty path in the manifest.")

    candidates = []
    if os.path.isabs(raw):
        candidates.append(raw)
    else:
        # 1) Relative to the current working directory.
        candidates.append(os.path.abspath(raw))

        # 2) Relative to --root_dir. This handles entries such as
        #    data/MnM2/dataset/001/001_SA_ED.nii.gz when root_dir is
        #    the project directory containing data/.
        if root_dir:
            candidates.append(os.path.abspath(os.path.join(root_dir, raw)))

        # 3) Relative to the directory containing the manifest.
        if manifest_csv:
            manifest_dir = os.path.dirname(os.path.abspath(manifest_csv))
            candidates.append(os.path.abspath(os.path.join(manifest_dir, raw)))

        # 4) If root_dir itself is data/MnM2, avoid duplicating that prefix.
        normalized = raw.replace("\\", "/")
        prefix = "data/MnM2/"
        if root_dir and normalized.startswith(prefix):
            candidates.append(
                os.path.abspath(os.path.join(root_dir, normalized[len(prefix):]))
            )

    # Preserve order while removing duplicates.
    unique_candidates = list(dict.fromkeys(candidates))
    for candidate in unique_candidates:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not resolve manifest path {!r}. Tried:\n  {}".format(
            path_value, "\n  ".join(unique_candidates)
        )
    )


def resolve_mnm2_manifest_paths(df: pd.DataFrame, args) -> pd.DataFrame:
    required = [
        "case_id", "vendor", "phase", "image_path",
        "mask_path", "slice_idx", "label",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"M&Ms-2 manifest is missing required columns: {missing}")

    resolved = df.copy()
    resolved["image_path"] = resolved["image_path"].apply(
        lambda value: resolve_existing_path(
            value, root_dir=args.root_dir, manifest_csv=args.manifest_csv
        )
    )
    resolved["mask_path"] = resolved["mask_path"].apply(
        lambda value: resolve_existing_path(
            value, root_dir=args.root_dir, manifest_csv=args.manifest_csv
        )
    )

    print("[OK] Resolved all M&Ms-2 image and mask paths.")
    print("Example image path:", resolved["image_path"].iloc[0])
    return resolved


def parse_args():
    parser = argparse.ArgumentParser(description="Train and cache one fixed LODO fold.")

    # Dataset selection
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument(
        "--dataset_mode",
        type=str,
        required=True,
        choices=["image_folder", "chexpert", "manifest_images", "manifest_mnm2", "camelyon17"],
    )
    parser.add_argument("--root_dir", type=str, default="")
    parser.add_argument("--manifest_csv", type=str, default="")
    parser.add_argument("--metadata_csv", type=str, default="metadata.csv")
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--only_heldout", type=str, required=True)

    # CheXpert direct metadata mode
    parser.add_argument("--chexpert_train_csv", type=str, default="train.csv")
    parser.add_argument("--chexpert_valid_csv", type=str, default="")
    parser.add_argument("--chexpert_path_col", type=str, default="Path")
    parser.add_argument("--chexpert_frontal_col", type=str, default="Frontal/Lateral")
    parser.add_argument("--chexpert_view_col", type=str, default="AP/PA")
    parser.add_argument("--chexpert_label_col", type=str, default="Pleural Effusion")
    parser.add_argument("--chexpert_uncertain_as", type=float, default=0.0)
    parser.add_argument("--chexpert_domains", nargs="+", default=["AP", "PA"])
    parser.add_argument("--chexpert_max_samples_per_domain", type=int, default=0)
    parser.add_argument("--chexpert_sample_seed", type=int, default=123)

    # Generic manifest column mapping
    parser.add_argument("--path_col", type=str, default="path")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--domain_col", type=str, default="domain")
    parser.add_argument("--case_col", type=str, default="case_id")

    # Model/training
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet50", "densenet121"])
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Kept for compatibility with ood_core Namespace
    parser.add_argument("--mandoline_min_pos", type=int, default=5)
    parser.add_argument("--projnorm_pseudo_iters", type=int, default=50)
    parser.add_argument("--projnorm_pseudo_lr", type=float, default=1e-3)
    parser.add_argument("--mano_norm_type", type=int, default=4)

    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def check_required_paths(args) -> None:
    if args.dataset_mode in {"image_folder", "chexpert", "camelyon17"}:
        if not args.root_dir:
            raise ValueError(f"--root_dir is required for dataset_mode={args.dataset_mode}")
        if not os.path.isdir(args.root_dir):
            raise FileNotFoundError(f"root_dir not found: {args.root_dir}")

    if args.dataset_mode in {"manifest_images", "manifest_mnm2"}:
        if not args.manifest_csv:
            raise ValueError(f"--manifest_csv is required for dataset_mode={args.dataset_mode}")
        if not os.path.exists(args.manifest_csv):
            raise FileNotFoundError(f"manifest_csv not found: {args.manifest_csv}")

    if args.dataset_mode == "manifest_mnm2":
        if not args.root_dir:
            raise ValueError(
                "--root_dir is required for manifest_mnm2 so relative image paths can be resolved"
            )
        if not os.path.isdir(args.root_dir):
            raise FileNotFoundError(f"M&Ms-2 root_dir not found: {args.root_dir}")

    if args.dataset_mode == "camelyon17":
        meta_path = os.path.join(args.root_dir, args.metadata_csv)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Camelyon17 metadata not found: {meta_path}")

    if args.dataset_mode == "chexpert":
        csv_path = args.chexpert_train_csv
        if not os.path.isabs(csv_path):
            csv_path = os.path.join(args.root_dir, csv_path)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CheXpert train CSV not found: {csv_path}")


def main() -> None:
    args = parse_args()
    check_required_paths(args)
    core.ensure_dir(args.output_dir)

    device = core.pick_device(args.device)
    args.device_obj = device
    args.current_seed = int(args.seed)
    core.set_seed(args.seed)

    df, domains, domain_col, group_col = core.load_domain_dataframe(args)

    if args.dataset_mode == "manifest_mnm2":
        df = resolve_mnm2_manifest_paths(df, args)

    domains = [str(d) for d in domains]
    heldout = str(args.only_heldout)

    if heldout not in domains:
        raise ValueError(f"--only_heldout {heldout!r} not in domains: {domains}")

    source_domains = [d for d in domains if d != heldout]
    source_pool = df[df[domain_col].astype(str).isin(source_domains)].reset_index(drop=True)
    target_pool = df[df[domain_col].astype(str) == heldout].reset_index(drop=True)

    if len(source_pool) == 0 or len(target_pool) == 0:
        raise ValueError(f"Empty source/target pool. source={len(source_pool)}, target={len(target_pool)}")

    src_train_df, src_val_df, tgt_unl_df, tgt_test_df = core.split_source_target(
        source_pool, target_pool, seed=args.seed, group_col=group_col
    )

    fold_id = f"{args.dataset_name}|{args.backbone}|seed={args.seed}|heldout={heldout}"

    print("\n================ STAGE 1: TRAIN/CACHE ONE FOLD ================")
    print(f"Fold: {fold_id}")
    print(f"Source domains: {source_domains}")
    print(f"Held-out domain: {heldout}")
    print(f"Source train={len(src_train_df)} | Source val={len(src_val_df)} | Target unl={len(tgt_unl_df)} | Target test={len(tgt_test_df)}")
    print(f"Device: {device}")

    model = core.train_model(src_train_df, src_val_df, args, device).to(device)

    src_val_loader = core.make_loader(src_val_df, args, train=False, shuffle=False)
    tgt_unl_loader = core.make_loader(tgt_unl_df, args, train=False, shuffle=False)
    tgt_test_loader = core.make_loader(tgt_test_df, args, train=False, shuffle=False)

    _, src_probs, src_y = core.collect_logits_probs(model, src_val_loader, device)
    _, tgt_unl_probs, _ = core.collect_logits_probs(model, tgt_unl_loader, device)
    _, tgt_test_probs, tgt_test_y = core.collect_logits_probs(model, tgt_test_loader, device)

    source_val_acc = float((np.argmax(src_probs, axis=1) == src_y).mean())
    true_target_acc = float((np.argmax(tgt_test_probs, axis=1) == tgt_test_y).mean())
    source_error = float(1.0 - source_val_acc)
    true_error = float(1.0 - true_target_acc)
    mae_naive = float(abs(source_val_acc - true_target_acc))

    # Save checkpoint and fixed fold outputs.
    ckpt_path = os.path.join(args.output_dir, "model.pt")
    torch.save(model.state_dict(), ckpt_path)

    src_train_df.to_csv(os.path.join(args.output_dir, "src_train_df.csv"), index=False)
    src_val_df.to_csv(os.path.join(args.output_dir, "src_val_df.csv"), index=False)
    tgt_unl_df.to_csv(os.path.join(args.output_dir, "tgt_unl_df.csv"), index=False)
    tgt_test_df.to_csv(os.path.join(args.output_dir, "tgt_test_df.csv"), index=False)

    np.savez_compressed(
        os.path.join(args.output_dir, "fold_outputs.npz"),
        src_probs=src_probs,
        src_y=src_y,
        tgt_unl_probs=tgt_unl_probs,
        tgt_test_probs=tgt_test_probs,
        tgt_test_y=tgt_test_y,
    )

    fold_meta = {
        "fold_id": fold_id,
        "dataset": args.dataset_name,
        "dataset_mode": args.dataset_mode,
        "backbone": args.backbone,
        "seed": int(args.seed),
        "heldout_domain": heldout,
        "source_domains": source_domains,
        "domain_pair": f"source={'+'.join(source_domains)}->target={heldout}",
        "source_val_acc": source_val_acc,
        "source_error": source_error,
        "true_acc": true_target_acc,
        "true_error": true_error,
        "mae_naive": mae_naive,
        "n_source_train": int(len(src_train_df)),
        "n_source_val": int(len(src_val_df)),
        "n_target_unlabeled": int(len(tgt_unl_df)),
        "n_target_test": int(len(tgt_test_df)),
        "config": vars(args),
    }
    save_json(fold_meta, os.path.join(args.output_dir, "fold_metadata.json"))

    print("\nSaved cache to:", args.output_dir)
    print(f"Source val acc={source_val_acc:.4f} | True target acc={true_target_acc:.4f} | Naive MAE={mae_naive:.4f}")


if __name__ == "__main__":
    main()
