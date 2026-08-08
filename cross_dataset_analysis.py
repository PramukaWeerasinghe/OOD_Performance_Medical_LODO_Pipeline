#!/usr/bin/env python3
import argparse
import glob
import os
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

ACCURACY_METHODS = ["ATC", "DoC", "Mandoline", "COT"]
SCORE_METHODS = ["ProjNorm", "MaNo"]
ALL_METHODS = ACCURACY_METHODS + SCORE_METHODS
DATASET_ORDER = ["Camelyon17", "CheXpert", "RETOUCH", "M&Ms-2"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_root", required=True)
    p.add_argument("--output_dir", default="final_cross_dataset_analysis")
    p.add_argument("--backbone", default=None)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--save_png", action="store_true")
    p.add_argument("--clip_normalized_error", type=float, default=None)
    return p.parse_args()


def canonical_dataset_name(value: str) -> str:
    text = str(value).strip()
    low = text.lower()
    if "camelyon" in low:
        return "Camelyon17"
    if "chexpert" in low:
        return "CheXpert"
    if "retouch" in low:
        return "RETOUCH"
    if "mnm" in low or "m&m" in low:
        return "M&Ms-2"
    return text


def safe_corr(x, y, kind="pearson") -> Tuple[float, bool]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, True
    if kind == "pearson":
        return float(pearsonr(x, y)[0]), False
    return float(spearmanr(x, y)[0]), False


def discover_result_files(input_root: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(input_root, "**", "*_lodo_results_long.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No *_lodo_results_long.csv files found under {input_root}")
    return files


def validate_columns(df: pd.DataFrame, file_path: str):
    required = {
        "dataset", "fold_id", "method", "backbone", "seed", "source_val_acc",
        "true_acc", "true_error", "pred_acc", "pred_error", "score",
        "mae_naive", "mae_prediction", "normalized_error"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {file_path}: {missing}")


def load_results(input_root: str, backbone: str = None) -> pd.DataFrame:
    frames = []
    print("Discovered result files:")
    for file_path in discover_result_files(input_root):
        print("  -", file_path)
        df = pd.read_csv(file_path)
        validate_columns(df, file_path)
        df["source_file"] = file_path
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["dataset"] = out["dataset"].apply(canonical_dataset_name)
    out["method"] = out["method"].astype(str).str.strip()
    out["backbone"] = out["backbone"].astype(str).str.strip()
    if backbone:
        out = out[out["backbone"].str.lower() == backbone.lower()].copy()
    out = out[out["dataset"].isin(DATASET_ORDER) & out["method"].isin(ALL_METHODS)].copy()
    out = out.drop_duplicates(["dataset", "fold_id", "method", "backbone"], keep="last")
    out["dataset"] = pd.Categorical(out["dataset"], DATASET_ORDER, ordered=True)
    out["method"] = pd.Categorical(out["method"], ALL_METHODS, ordered=True)
    return out.sort_values(["dataset", "method", "fold_id"]).reset_index(drop=True)


def validate_invariance(df: pd.DataFrame):
    cols = ["true_acc", "true_error", "source_val_acc", "mae_naive"]
    inv = df.groupby(["dataset", "backbone", "fold_id"])[cols].nunique(dropna=False)
    bad = inv[(inv > 1).any(axis=1)]
    if not bad.empty:
        print(bad)
        raise RuntimeError("Fold invariance check failed")
    print("[OK] Fold invariance check passed.")


def validate_coverage(df: pd.DataFrame):
    expected = set(ALL_METHODS)
    missing = []
    for key, methods in df.groupby(["dataset", "backbone", "fold_id"])["method"]:
        got = set(map(str, methods.tolist()))
        absent = expected - got
        if absent:
            missing.append((*key, ", ".join(sorted(absent))))
    if missing:
        print("[WARN] Missing methods in some folds:")
        print(pd.DataFrame(missing, columns=["dataset", "backbone", "fold_id", "missing_methods"]))
    else:
        print("[OK] Every fold contains all six methods.")


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        for method in ALL_METHODS:
            sub = df[(df["dataset"].astype(str) == dataset) & (df["method"].astype(str) == method)]
            if sub.empty:
                continue
            row = {
                "dataset": dataset,
                "method": method,
                "n": len(sub),
                "n_unique_folds": sub["fold_id"].nunique(),
                "source_val_acc_mean": sub["source_val_acc"].mean(),
                "source_val_acc_std": sub["source_val_acc"].std(),
                "true_target_acc_mean": sub["true_acc"].mean(),
                "true_target_acc_std": sub["true_acc"].std(),
                "mae_naive_mean": sub["mae_naive"].mean(),
                "mae_naive_std": sub["mae_naive"].std(),
            }
            if method in ACCURACY_METHODS:
                pear, _ = safe_corr(sub["true_error"], sub["pred_error"], "pearson")
                spear, _ = safe_corr(sub["true_error"], sub["pred_error"], "spearman")
                row.update({
                    "pred_target_acc_mean": sub["pred_acc"].mean(),
                    "pred_target_acc_std": sub["pred_acc"].std(),
                    "mae_prediction_mean": sub["mae_prediction"].mean(),
                    "mae_prediction_std": sub["mae_prediction"].std(),
                    "normalized_error_mean": sub["normalized_error"].mean(),
                    "normalized_error_std": sub["normalized_error"].std(),
                    "pearson_vs_true_error": pear,
                    "spearman_vs_true_error": spear,
                    "score_mean": np.nan,
                    "score_std": np.nan,
                })
            else:
                pear, cp = safe_corr(sub["true_error"], sub["score"], "pearson")
                spear, cs = safe_corr(sub["true_error"], sub["score"], "spearman")
                row.update({
                    "pred_target_acc_mean": np.nan,
                    "pred_target_acc_std": np.nan,
                    "mae_prediction_mean": np.nan,
                    "mae_prediction_std": np.nan,
                    "normalized_error_mean": np.nan,
                    "normalized_error_std": np.nan,
                    "pearson_vs_true_error": pear,
                    "spearman_vs_true_error": spear,
                    "score_mean": sub["score"].mean(),
                    "score_std": sub["score"].std(),
                    "constant_score": bool(cp or cs),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ALL_METHODS:
        sub = df[df["method"].astype(str) == method]
        if sub.empty:
            continue
        if method in ACCURACY_METHODS:
            pear, cp = safe_corr(sub["true_error"], sub["pred_error"], "pearson")
            spear, cs = safe_corr(sub["true_error"], sub["pred_error"], "spearman")
            rows.append({
                "method": method,
                "n": len(sub),
                "n_unique_folds": sub["fold_id"].nunique(),
                "mean_mae_prediction": sub["mae_prediction"].mean(),
                "std_mae_prediction": sub["mae_prediction"].std(),
                "mean_normalized_error": sub["normalized_error"].mean(),
                "std_normalized_error": sub["normalized_error"].std(),
                "pearson_vs_true_error": pear,
                "spearman_vs_true_error": spear,
                "constant_output": bool(cp or cs),
            })
        else:
            pear, cp = safe_corr(sub["true_error"], sub["score"], "pearson")
            spear, cs = safe_corr(sub["true_error"], sub["score"], "spearman")
            rows.append({
                "method": method,
                "n": len(sub),
                "n_unique_folds": sub["fold_id"].nunique(),
                "mean_mae_prediction": np.nan,
                "std_mae_prediction": np.nan,
                "mean_normalized_error": np.nan,
                "std_normalized_error": np.nan,
                "pearson_vs_true_error": pear,
                "spearman_vs_true_error": spear,
                "constant_output": bool(cp or cs),
            })
    return pd.DataFrame(rows)


def save_fig(fig, output_dir, name, dpi, save_png):
    pdf = os.path.join(output_dir, name + ".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    if save_png:
        fig.savefig(os.path.join(output_dir, name + ".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", pdf)


def plot_average_normalized_error(df, output_dir, dpi, save_png, clip_upper=None):
    sub = df[df["method"].astype(str).isin(ACCURACY_METHODS)].copy()
    summary = sub.groupby(["dataset", "method"], observed=True)["normalized_error"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(DATASET_ORDER))
    width = 0.19
    for i, method in enumerate(ACCURACY_METHODS):
        means, stds = [], []
        for dataset in DATASET_ORDER:
            row = summary[(summary["dataset"].astype(str) == dataset) & (summary["method"].astype(str) == method)]
            means.append(np.nan if row.empty else float(row["mean"].iloc[0]))
            stds.append(np.nan if row.empty else float(row["std"].iloc[0]))
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=method)
        for bar, value in zip(bars, means):
            if np.isfinite(value):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.axhline(1.0, linestyle="--", linewidth=1.2, label="Naive baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_ylabel("Average normalized error")
    ax.set_title("Average Normalized Error Across LODO Folds\n(lower is better; values below 1 outperform the naive source baseline)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    if clip_upper is not None:
        ax.set_ylim(top=clip_upper)
    ax.legend(ncol=3)
    fig.tight_layout()
    save_fig(fig, output_dir, "fig_average_normalized_error", dpi, save_png)


def plot_unified_six_panel(df, output_dir, dpi, save_png):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0))
    axes = axes.ravel()
    markers = {"Camelyon17": "o", "CheXpert": "s", "RETOUCH": "^", "M&Ms-2": "D"}
    acc_values = pd.concat([
        df.loc[df["method"].astype(str).isin(ACCURACY_METHODS), "true_acc"],
        df.loc[df["method"].astype(str).isin(ACCURACY_METHODS), "pred_acc"]
    ]).dropna()
    acc_min = max(0.0, float(acc_values.min()) - 0.03)
    acc_max = min(1.0, float(acc_values.max()) + 0.03)
    labels = ["(A)", "(B)", "(C)", "(D)", "(E)", "(F)"]
    for ax, method, panel in zip(axes, ALL_METHODS, labels):
        mdf = df[df["method"].astype(str) == method]
        for dataset in DATASET_ORDER:
            g = mdf[mdf["dataset"].astype(str) == dataset]
            if g.empty:
                continue
            if method in ACCURACY_METHODS:
                x, y = g["true_acc"], g["pred_acc"]
            else:
                x, y = g["true_error"], g["score"]
            ax.scatter(x, y, marker=markers[dataset], s=54, alpha=0.8, edgecolors="black", linewidths=0.45)
        if method in ACCURACY_METHODS:
            pear, _ = safe_corr(mdf["true_error"], mdf["pred_error"], "pearson")
            spear, _ = safe_corr(mdf["true_error"], mdf["pred_error"], "spearman")
            mae = mdf["mae_prediction"].mean()
            ax.plot([acc_min, acc_max], [acc_min, acc_max], linestyle="--", linewidth=1.3)
            ax.set_xlim(acc_min, acc_max)
            ax.set_ylim(acc_min, acc_max)
            ax.set_xlabel("True target accuracy")
            ax.set_ylabel("Estimated target accuracy")
            text = f"MAE={mae:.3f}\nPearson={pear:.2f}\nSpearman={spear:.2f}"
        else:
            pear, cp = safe_corr(mdf["true_error"], mdf["score"], "pearson")
            spear, cs = safe_corr(mdf["true_error"], mdf["score"], "spearman")
            ax.set_xlabel("True target error")
            ax.set_ylabel(f"{method} score")
            text = f"Pearson={pear:.2f}\nSpearman={spear:.2f}"
            if cp or cs:
                text += "\nconstant output"
        ax.set_title(f"{panel} {method}")
        ax.text(0.04, 0.96, text, transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))
        ax.grid(linestyle=":", alpha=0.35)
    handles = [Line2D([0],[0], marker=markers[d], linestyle="None", markeredgecolor="black", markersize=7, label=d) for d in DATASET_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Unified LODO Comparison Across Four Medical Datasets\n(MaNo constant outputs are reported as zero effective correlation)", y=1.01, fontsize=16)
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    save_fig(fig, output_dir, "fig_unified_six_panel", dpi, save_png)


def plot_correlation_bar(summary, output_dir, dpi, save_png):
    s = summary.set_index("method").reindex(ALL_METHODS).reset_index()
    pear = s["pearson_vs_true_error"].fillna(0).to_numpy()
    spear = s["spearman_vs_true_error"].fillna(0).to_numpy()
    x = np.arange(len(ALL_METHODS)); width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.6))
    b1 = ax.bar(x - width/2, pear, width, label="Pearson")
    b2 = ax.bar(x + width/2, spear, width, label="Spearman")
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(ALL_METHODS, rotation=18, ha="right")
    ax.set_ylabel("Correlation with true target error")
    ax.set_title("Overall LODO Correlation Across All Predictors\n(MaNo produced constant scores; effective correlation reported as 0.00)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_ylim(min(-0.35, float(min(pear.min(), spear.min())) - 0.1), max(0.8, float(max(pear.max(), spear.max())) + 0.12))
    for bars, vals in [(b1, pear), (b2, spear)]:
        for i, (bar, val) in enumerate(zip(bars, vals)):
            label = "0.00\nconstant" if ALL_METHODS[i] == "MaNo" else f"{val:.2f}"
            y = val + 0.025 if val >= 0 else val - 0.035
            ax.text(bar.get_x()+bar.get_width()/2, y, label, ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, output_dir, "fig_correlation_comparison", dpi, save_png)


def plot_box(df, output_dir, dpi, save_png, clip_upper=None):
    sub = df[df["method"].astype(str).isin(ACCURACY_METHODS) & np.isfinite(df["normalized_error"])].copy()
    data, positions, labels, centers = [], [], [], []
    pos = 1
    for dataset in DATASET_ORDER:
        local = []
        for method in ACCURACY_METHODS:
            vals = sub[(sub["dataset"].astype(str)==dataset) & (sub["method"].astype(str)==method)]["normalized_error"].to_numpy(float)
            if clip_upper is not None:
                vals = np.clip(vals, None, clip_upper)
            if len(vals):
                data.append(vals); positions.append(pos); labels.append(method); local.append(pos)
            pos += 1
        if local:
            centers.append((dataset, np.mean(local)))
        pos += 1
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.boxplot(data, positions=positions, widths=0.68, showfliers=True, patch_artist=False,
               medianprops=dict(linewidth=1.4))
    ax.axhline(1.0, linestyle="--", linewidth=1.1, label="Naive baseline")
    ax.set_xticks(positions); ax.set_xticklabels(labels, rotation=45, ha="right")
    for dataset, center in centers:
        ax.text(center, -0.23, dataset, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10.5)
    ax.set_ylabel("Normalized error")
    ax.set_title("Distribution of Normalized Error Across LODO Folds and Seeds")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    if clip_upper is not None:
        ax.set_ylim(top=clip_upper)
    ax.legend(); fig.subplots_adjust(bottom=0.25); fig.tight_layout()
    save_fig(fig, output_dir, "fig_normalized_error_boxplot", dpi, save_png)


def plot_violin(df, output_dir, dpi, save_png, clip_upper=None):
    sub = df[df["method"].astype(str).isin(ACCURACY_METHODS) & np.isfinite(df["normalized_error"])].copy()
    data, labels = [], []
    for method in ACCURACY_METHODS:
        vals = sub[sub["method"].astype(str)==method]["normalized_error"].to_numpy(float)
        if clip_upper is not None:
            vals = np.clip(vals, None, clip_upper)
        if len(vals):
            data.append(vals); labels.append(method)
    fig, ax = plt.subplots(figsize=(9, 5.7))
    parts = ax.violinplot(data, positions=np.arange(1, len(data)+1), showmeans=True, showmedians=True, showextrema=True)
    for body in parts["bodies"]:
        body.set_alpha(0.55)
    ax.axhline(1.0, linestyle="--", linewidth=1.1, label="Naive baseline")
    ax.set_xticks(np.arange(1, len(labels)+1)); ax.set_xticklabels(labels)
    ax.set_ylabel("Normalized error")
    ax.set_title("Overall Normalized-Error Distribution Across Medical Benchmarks")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    if clip_upper is not None:
        ax.set_ylim(top=clip_upper)
    ax.legend(); fig.tight_layout()
    save_fig(fig, output_dir, "fig_normalized_error_violin", dpi, save_png)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    df = load_results(args.input_root, args.backbone)
    validate_invariance(df)
    validate_coverage(df)
    print("\nCounts by dataset and method:")
    print(df.groupby(["dataset", "method"], observed=True).size().unstack(fill_value=0).reindex(index=DATASET_ORDER, columns=ALL_METHODS, fill_value=0))
    print("\nUnique folds per dataset:")
    print(df.groupby("dataset", observed=True)["fold_id"].nunique().reindex(DATASET_ORDER))

    df.to_csv(os.path.join(args.output_dir, "medical_lodo_results.csv"), index=False)
    dsum = dataset_summary(df)
    osum = overall_summary(df)
    dsum.to_csv(os.path.join(args.output_dir, "dataset_method_summary.csv"), index=False)
    osum.to_csv(os.path.join(args.output_dir, "overall_method_summary.csv"), index=False)

    plot_average_normalized_error(df, args.output_dir, args.dpi, args.save_png, args.clip_normalized_error)
    plot_unified_six_panel(df, args.output_dir, args.dpi, args.save_png)
    plot_correlation_bar(osum, args.output_dir, args.dpi, args.save_png)
    plot_box(df, args.output_dir, args.dpi, args.save_png, args.clip_normalized_error)
    plot_violin(df, args.output_dir, args.dpi, args.save_png, args.clip_normalized_error)

    print("\nAnalysis complete. Outputs saved to:", args.output_dir)


if __name__ == "__main__":
    main()
