"""Drawing comparison graphs of SimpleCNN runs across sibling datasets and folds.

Reading the tables that evaluate_cnn.py writes to the results folder and drawing:

    test_metrics_by_dataset.png    accuracy, precision, recall, F1, AUC: mean +- std over folds, one dot per fold
    calibration_by_dataset.png     ECE and Brier score (lower is better), same layout
    roc_by_dataset.png             mean ROC curve of each dataset (folds interpolated on a common FPR grid)
    training_curves.png            validation accuracy and loss per epoch, mean over folds
    fold_heatmaps.png              test accuracy and AUC for every dataset x fold
    val_vs_test_accuracy.png       best validation accuracy against test accuracy, one dot per run

Running on its own redraws the graphs without evaluating again:
    python compare_cnn.py --results_dir C:\\abalaji_hiv\\SSL_HIV\\MODELS\\CNN-scratch\\F-CNN-01_results
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Giving each dataset one hue in a fixed order, so it keeps its colour in every figure; then text and grid greys.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

TEST_METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                "f1_score": "F1 score", "auc_roc": "AUC ROC"}
CALIBRATION_METRICS = {"ece": "ECE (lower is better)", "brier_score": "Brier score (lower is better)"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def version_key(tag: str) -> int:
    """Sorting V7 before V10, which a string sort would not do."""
    return int(tag[1:]) if tag[1:].isdigit() else 0


def dataset_colors(datasets) -> dict:
    """Assigning colours in version order, so V7 always gets the first hue whichever datasets are plotted."""
    ordered = sorted(set(datasets), key=version_key)
    if len(ordered) > len(SERIES):
        raise ValueError(f"{len(ordered)} datasets but only {len(SERIES)} distinguishable colours")
    return {d: SERIES[i] for i, d in enumerate(ordered)}


def _dot_bar_panels(runs: pd.DataFrame, metrics: dict, colors: dict, title: str, out: Path,
                    ylim=None) -> None:
    """Drawing one panel per metric: bar = mean over folds, whisker = std, dot = one fold."""
    datasets = sorted(runs["dataset"].unique(), key=version_key)
    metrics = {k: v for k, v in metrics.items() if k in runs and runs[k].notna().any()}
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.6), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (key, label) in zip(axes[0], metrics.items()):
        x = np.arange(len(datasets))
        for i, d in enumerate(datasets):
            values = runs.loc[runs["dataset"] == d, key].dropna().to_numpy()
            if len(values) == 0:
                continue
            mean, std = values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0
            ax.bar(i, mean, width=0.62, color=colors[d], alpha=0.35, edgecolor="none")
            ax.errorbar(i, mean, yerr=std, color=INK, capsize=3, linewidth=1.2)
            jitter = rng.uniform(-0.15, 0.15, size=len(values))
            ax.scatter(i + jitter, values, s=22, color=colors[d], edgecolor="white", linewidth=1, zorder=3)
        ax.set_xticks(x, datasets)
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
        if ylim:
            lo = min(ylim[0], np.nanmin(runs[key]) - 0.05)
            ax.set_ylim(max(0, lo), ylim[1])
        # Writing the mean at the foot of each bar, where the whiskers and dots never reach.
        bottom, top = ax.get_ylim()
        for i, d in enumerate(datasets):
            values = runs.loc[runs["dataset"] == d, key].dropna()
            if len(values):
                ax.text(i, bottom + 0.02 * (top - bottom), f"{values.mean():.3f}", ha="center", va="bottom",
                        fontsize=8, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_test_metrics(runs, colors, out_dir: Path) -> None:
    _dot_bar_panels(runs, TEST_METRICS, colors,
                    "Test-set performance by dataset (bar = mean over folds, whisker = std, dot = fold)",
                    out_dir / "test_metrics_by_dataset.png", ylim=(0.5, 1.02))


def plot_calibration(runs, colors, out_dir: Path) -> None:
    _dot_bar_panels(runs, CALIBRATION_METRICS, colors,
                    "Calibration on the test set by dataset (lower is better)",
                    out_dir / "calibration_by_dataset.png")


def plot_roc(runs, roc: pd.DataFrame, colors, out_dir: Path) -> None:
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
    for d in sorted(roc["dataset"].unique(), key=version_key):
        curves = []
        for _, run in roc[roc["dataset"] == d].groupby("fold"):
            # Interpolating each fold onto a common FPR grid before averaging ("vertical averaging",
            # Fawcett 2006, section 8: https://doi.org/10.1016/j.patrec.2005.10.010).
            run = run.sort_values(["fpr", "tpr"])
            tpr = np.interp(grid, run["fpr"], run["tpr"])
            # Pinning the curve to (0, 0): np.interp starts at the first measured TPR, which can be above 0.
            tpr[0] = 0.0
            curves.append(tpr)
        mean = np.mean(curves, axis=0)
        aucs = runs.loc[runs["dataset"] == d, "auc_roc"].dropna()
        label = f"{d}  AUC {aucs.mean():.3f}" + (f" ± {aucs.std(ddof=1):.3f}" if len(aucs) > 1 else "")
        ax.plot(grid, mean, color=colors[d], linewidth=2, label=label)
        if len(curves) > 1:
            std = np.std(curves, axis=0)
            ax.fill_between(grid, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                            color=colors[d], alpha=0.10, linewidth=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Mean ROC curve over folds (band = ± 1 std)", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "roc_by_dataset.png")
    plt.close(fig)


def plot_training_curves(curves: pd.DataFrame, colors, out_dir: Path) -> None:
    panels = [m for m in ("Val Accuracy", "Val CE loss", "Train Acc", "Cross Entropy loss")
              if m in set(curves["metric"])]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for ax, metric in zip(axes[0], panels):
        df = curves[curves["metric"] == metric]
        for d in sorted(df["dataset"].unique(), key=version_key):
            # Averaging only over the folds still running at each epoch: early stopping ends folds at different epochs.
            per_epoch = df[df["dataset"] == d].groupby("epoch")["value"].mean()
            ax.plot(per_epoch.index + 1, per_epoch.values, color=colors[d], linewidth=2, label=d)
        ax.set_title(metric)
        ax.set_xlabel("Epoch")
    axes[0][0].legend(loc="best")
    fig.suptitle("Training curves, mean over folds", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png")
    plt.close(fig)


def plot_fold_heatmaps(runs, out_dir: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
    keys = [k for k in ("accuracy", "auc_roc") if k in runs and runs[k].notna().any()]
    if not keys or runs["fold"].nunique() < 2:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 0.5 * runs["dataset"].nunique() + 1.6),
                             squeeze=False)
    for ax, key in zip(axes[0], keys):
        table = runs.pivot_table(index="dataset", columns="fold", values=key)
        table = table.loc[sorted(table.index, key=version_key)]
        image = ax.imshow(table.to_numpy(), cmap=cmap, aspect="auto")
        ax.set_xticks(range(table.shape[1]), [f"fold {c}" for c in table.columns])
        ax.set_yticks(range(table.shape[0]), table.index)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        lo, hi = np.nanmin(table.to_numpy()), np.nanmax(table.to_numpy())
        for (r, c), v in np.ndenumerate(table.to_numpy()):
            if np.isnan(v):
                continue
            # Switching to white text on the darker part of the colour scale.
            dark = hi > lo and (v - lo) / (hi - lo) > 0.55
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
        ax.set_title(f"Test {TEST_METRICS[key]} per fold", loc="left")
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "fold_heatmaps.png")
    plt.close(fig)


def plot_val_vs_test(runs, colors, out_dir: Path) -> None:
    val_col = next((c for c in ("Best Val Accuracy", "Val Accuracy") if c in runs), None)
    if val_col is None or "accuracy" not in runs:
        return
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    values = pd.concat([runs[val_col], runs["accuracy"]]).dropna()
    lo, hi = values.min() - 0.02, min(1.0, values.max() + 0.02)
    ax.plot([lo, hi], [lo, hi], color=AXIS, linestyle="--", linewidth=1)
    for d in sorted(runs["dataset"].unique(), key=version_key):
        sub = runs[runs["dataset"] == d]
        ax.scatter(sub[val_col], sub["accuracy"], s=40, color=colors[d], edgecolor="white", linewidth=1.2,
                   label=d, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{val_col} (validation fold)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Validation vs test accuracy (below the line = drop on test)", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "val_vs_test_accuracy.png")
    plt.close(fig)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Computing the mean and std over folds of every numeric column, one row per dataset."""
    numeric = runs.drop(columns=["fold"]).select_dtypes("number").columns
    table = runs.groupby("dataset")[list(numeric)].agg(["mean", "std"])
    table.columns = [f"{metric} {stat}" for metric, stat in table.columns]
    table.insert(0, "n_folds", runs.groupby("dataset").size())
    return table.loc[sorted(table.index, key=version_key)]


def make_all(results_dir: Path) -> None:
    results_dir = Path(results_dir)
    runs = pd.read_csv(results_dir / "results_per_run.csv")
    runs["dataset"] = runs["dataset"].astype(str)
    colors = dataset_colors(runs["dataset"])
    graphs = results_dir / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)

    summarise(runs).to_csv(results_dir / "results_by_dataset.csv", float_format="%.4f")
    plot_test_metrics(runs, colors, graphs)
    plot_calibration(runs, colors, graphs)
    plot_fold_heatmaps(runs, graphs)
    plot_val_vs_test(runs, colors, graphs)
    if (results_dir / "roc_curves.csv").exists():
        plot_roc(runs, pd.read_csv(results_dir / "roc_curves.csv", dtype={"dataset": str}), colors, graphs)
    if (results_dir / "training_curves.csv").exists():
        plot_training_curves(pd.read_csv(results_dir / "training_curves.csv", dtype={"dataset": str}),
                             colors, graphs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw comparison graphs from evaluate_cnn.py results.")
    parser.add_argument("--results_dir", type=Path, required=True)
    make_all(parser.parse_args().results_dir)
