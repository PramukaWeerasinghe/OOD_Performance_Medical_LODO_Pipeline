import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ACCURACY_METHODS = ["ATC", "DoC", "Mandoline", "COT"]
SCORE_METHODS = ["ProjNorm", "MaNo"]


def safe_corr(x, y, kind="pearson"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]

    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0

    if kind == "pearson":
        return float(pearsonr(x, y)[0])
    return float(spearmanr(x, y)[0])


def parse_args():
    parser = argparse.ArgumentParser(description="Merge LODO estimator outputs.")
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prefix", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    long_files = sorted(
        glob.glob(os.path.join(args.input_root, "**", "*_lodo_results_long.csv"), recursive=True)
    )
    detailed_files = sorted(
        glob.glob(os.path.join(args.input_root, "**", "*_detailed_results.csv"), recursive=True)
    )

    if not long_files:
        raise FileNotFoundError(f"No *_lodo_results_long.csv files found under {args.input_root}")

    long_df = pd.concat([pd.read_csv(f) for f in long_files], ignore_index=True)
    long_df = long_df.drop_duplicates(subset=["fold_id", "method"], keep="last").reset_index(drop=True)

    if detailed_files:
        detailed_df = pd.concat([pd.read_csv(f) for f in detailed_files], ignore_index=True)
        detailed_df = detailed_df.drop_duplicates(subset=["fold_id"], keep="last").reset_index(drop=True)
    else:
        detailed_df = pd.DataFrame()

    invariant = long_df.groupby("fold_id")[["true_acc", "true_error", "source_val_acc", "mae_naive"]].nunique(dropna=False)
    bad = invariant[(invariant > 1).any(axis=1)]
    if len(bad) > 0:
        print(bad)
        raise RuntimeError("Fold invariance check failed: true/source values changed across methods.")
    print("[OK] Fold invariance check passed.")

    rows = []
    for method in ACCURACY_METHODS + SCORE_METHODS:
        sub = long_df[long_df["method"] == method].copy()
        if len(sub) == 0:
            continue

        row = {"method": method, "n": int(len(sub))}
        if method in ACCURACY_METHODS:
            row.update(
                {
                    "mean_mae_prediction": float(sub["mae_prediction"].mean()),
                    "std_mae_prediction": float(sub["mae_prediction"].std()),
                    "mean_mae_naive": float(sub["mae_naive"].mean()),
                    "mean_normalized_error": float(sub["normalized_error"].mean()),
                    "std_normalized_error": float(sub["normalized_error"].std()),
                }
            )
        else:
            row.update(
                {
                    "mean_mae_prediction": np.nan,
                    "std_mae_prediction": np.nan,
                    "mean_mae_naive": float(sub["mae_naive"].mean()),
                    "mean_normalized_error": np.nan,
                    "std_normalized_error": np.nan,
                    "pearson_score_vs_true_error": safe_corr(sub["true_error"], sub["score"], "pearson"),
                    "spearman_score_vs_true_error": safe_corr(sub["true_error"], sub["score"], "spearman"),
                }
            )
        rows.append(row)

    summary_df = pd.DataFrame(rows)

    long_path = os.path.join(args.output_dir, f"{args.prefix}_lodo_results_long.csv")
    detailed_path = os.path.join(args.output_dir, f"{args.prefix}_detailed_results.csv")
    summary_path = os.path.join(args.output_dir, f"{args.prefix}_summary.csv")
    invariant_path = os.path.join(args.output_dir, f"{args.prefix}_fold_invariance_check.csv")

    long_df.to_csv(long_path, index=False)
    detailed_df.to_csv(detailed_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    invariant.to_csv(invariant_path)

    print("Saved:")
    print(" ", long_path)
    print(" ", detailed_path)
    print(" ", summary_path)
    print(" ", invariant_path)


if __name__ == "__main__":
    main()
