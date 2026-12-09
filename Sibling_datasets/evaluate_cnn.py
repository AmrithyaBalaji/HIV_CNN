"""Evaluating SimpleCNN runs with the metrics and plots of performance.py, then comparing them.

Like train_cnn.py, going through every Merged_datasets_V* folder except V9, on all 5 folds.
Each run gets <run_dir>/performance_output/ as before (training curves, confusion matrix,
ROC/AUC, reliability diagram, confidence histogram, text summary). When both a plain run
and its k-fold runs exist, the plain run also gets the model-vs-CV comparison.

Everything is then gathered in one results folder (--results_dir, default
<model_root>/<pretext_id>/<finetuning_id>_results):

    results_per_run.csv       one row per dataset x fold: test metrics + final validation metrics
    results_by_dataset.csv    mean and std over folds, one row per dataset
    roc_curves.csv            ROC points of every run
    training_curves.csv       per-epoch training/validation metrics of every run
    graphs/                   comparison graphs, see compare_cnn.py
    runs/<V>/fold_<k>/        copy of each run's performance_output/ and summary.txt

Examples:
    python evaluate_cnn.py --finetuning_id F-CNN-01                              # all but V9, 5 folds each
    python evaluate_cnn.py --datasets Merged_datasets_V7 Merged_datasets_V13    # only these two
    python evaluate_cnn.py --kcv_single_fold 0                                  # fold 0 of each dataset
    python evaluate_cnn.py --datasets Merged_datasets_V10 --no_kcv              # plain train/val run
"""
import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd
import torch

import compare_cnn
import performance
from cnn_model import CNNClassifier
from data_cnn import BinDataset, Transforms
from performance import ModelPerformance, events_to_csv
from train_cnn import (add_common_args, dataset_tag, datasets_to_run, final_ckpt_name, fold_index,
                       folds_to_run, per_dataset_args, run_dir)

logger = logging.getLogger("evaluate_cnn")

MONITORS = ["Train Acc", "Val Accuracy", "Cross Entropy loss", "Val CE loss"]


class CNNPerformance(ModelPerformance):
    """ModelPerformance with SimpleCNN in place of the SimCLR ResNet-50; every metric and plot is inherited unchanged."""

    def __init__(self, args: argparse.Namespace, fold: str = ""):
        # Skipping ModelPerformance.__init__, which builds the ResNet-50 backbone, and setting the
        # attributes it would set. Keep this in sync if performance.py gains new attributes.
        self.args = args
        self.fold = fold
        self.metrics = {}
        self.training = {"HIV": 1, "NI": 0}
        self.testing = {"HIV": 1, "NI": 0}
        self.augment = Transforms(args)
        self.transform = self.augment.val_transform
        self.load_model()

    def load_model(self, fold: str = ""):
        # `fold` is unused (self.fold is): kept to match ModelPerformance.load_model.
        path = run_dir(self.args, self.fold) / final_ckpt_name(self.args)
        logger.info(f"Loading model from {path}")
        self.model = CNNClassifier()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate simple CNN runs on the test split and compare them.")
    add_common_args(parser)
    parser.add_argument("--event", type=Path, default=None,
                        help="TensorBoard run to plot, relative to the run directory, e.g. F-logs/version_0. "
                             "Defaults to the newest F-logs/version_N, i.e. the run that wrote _Final.ckpt.")
    parser.add_argument("--output", type=Path, default=Path("performance_output"))
    parser.add_argument("--results_dir", type=Path, default=None,
                        help="Folder for the combined results and comparison graphs. "
                             "Defaults to <model_root>/<pretext_id>/<finetuning_id>_results.")
    # Not calling resolve_args here: it depends on dataset_dir, so main() calls it once per dataset.
    args = parser.parse_args()
    if args.results_dir is None:
        args.results_dir = Path(args.model_root, args.pretext_id, f"{args.finetuning_id}_results")
    return args


def all_fold_summaries_exist(args: argparse.Namespace) -> bool:
    return all((run_dir(args, f"/{k}") / "summary.txt").exists() for k in range(args.kcv_folds))


def latest_event_dir(args: argparse.Namespace, fold: str) -> Path:
    """Finding the newest F-logs/version_N of a run, relative to the run directory."""
    # Filtering to folders: performance.py writes a version_N.csv next to each one, which the glob also matches.
    versions = [p for p in (run_dir(args, fold) / "F-logs").glob("version_*") if p.is_dir()]
    versions.sort(key=lambda p: int(p.name.split("_")[-1]))
    if not versions:
        raise FileNotFoundError(f"No F-logs/version_* folder in {run_dir(args, fold)}")
    return versions[-1].relative_to(run_dir(args, fold))


def evaluate_run(args: argparse.Namespace, fold: str, event: Path | None) -> CNNPerformance:
    # Passing the TensorBoard run through args.event, the only place performance.py reads it from.
    args.event = event or latest_event_dir(args, fold)
    logger.info(f"Plotting training curves from {run_dir(args, fold) / args.event}")
    events_to_csv(args, fold=fold)
    perf = CNNPerformance(args, fold)

    perf.training_evolution(args, monitors=MONITORS)
    perf.plot_training_evolution(show=False)
    perf.confusion_matrix_from_bin()
    perf.plot_confusion(show=False)
    perf.scores()
    perf.auc_roc_curve_binary()
    perf.plot_auc_roc(show=False)
    perf.calibration_metrics()
    perf.plot_reliability_diagram(show=False)
    perf.plot_confidence_distribution(show=False)

    if fold == "" and all_fold_summaries_exist(args):
        perf.get_kfold_metrics()
        perf.plot_kfold_metrics(show=False)
    else:
        perf.metrics["model"] = perf.extract_final_metrics_from_summary(str(run_dir(args, fold) / "summary.txt"))
    perf.summary()
    return perf


def run_record(tag: str, fold: str, perf: CNNPerformance) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Collecting a run's results row, ROC points and per-epoch curves."""
    m = perf.metrics
    fold_label = fold_index(fold) if fold else "full"
    row = {"dataset": tag, "fold": fold_label,
           "accuracy": m.get("accuracy"), "precision": m.get("precision"), "recall": m.get("recall"),
           "f1_score": m.get("f1_score"), "auc_roc": m["auc_roc"][0] if "auc_roc" in m else None,
           "brier_score": m.get("brier_score"), "ece": m.get("ece")}
    # Adding the final validation metrics parsed from summary.txt (Val Accuracy, Best Val Accuracy, ...).
    row.update(m.get("model") or {})

    roc = pd.DataFrame({"dataset": tag, "fold": fold_label, "fpr": [], "tpr": []})
    if "auc_roc" in m:
        _, fpr, tpr = m["auc_roc"]
        roc = pd.DataFrame({"dataset": tag, "fold": fold_label, "fpr": fpr, "tpr": tpr})

    curves = [pd.DataFrame({"dataset": tag, "fold": fold_label, "metric": name,
                            "epoch": range(len(values)), "value": values})
              for name, values in m.get("training_evolution", {}).items()]
    curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return row, roc, curves


def copy_run_outputs(args: argparse.Namespace, fold: str, tag: str, results_dir: Path) -> None:
    """Copying the run's performance_output/ and summary.txt to <results_dir>/runs/<V>/fold_<k>/."""
    src = run_dir(args, fold)
    dst = results_dir / "runs" / tag / (f"fold_{fold_index(fold)}" if fold else "full")
    if (src / args.output).is_dir():
        shutil.copytree(src / args.output, dst, dirs_exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)
    if (src / "summary.txt").exists():
        shutil.copy2(src / "summary.txt", dst / "summary.txt")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    base_args = parse_args()
    # Monkey-patching: performance.py builds the test set with finetuning.IndexableDataset, and this
    # swaps in the data_cnn equivalent without editing performance.py.
    performance.IndexableDataset = BinDataset
    results_dir = Path(base_args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    datasets = datasets_to_run(base_args)
    logger.info(f"Datasets: {[str(d) for d in datasets]}, k-fold: {base_args.kcv}")
    rows, rocs, curves, skipped = [], [], [], []
    for dataset_dir in datasets:
        args = per_dataset_args(base_args, dataset_dir)
        # Setting performance.py's module-level `args`: confusion_matrix_from_bin and
        # plot_training_evolution read that global instead of self.args.
        # TODO: remove once performance.py uses self.args in both methods.
        performance.args = args
        tag = dataset_tag(dataset_dir)
        for fold in folds_to_run(args):
            if not (run_dir(args, fold) / final_ckpt_name(args)).exists():
                logger.warning(f"Skipping {run_dir(args, fold)}: no {final_ckpt_name(args)} (not trained yet?)")
                skipped.append(f"{tag}{fold}")
                continue
            perf = evaluate_run(args, fold, base_args.event)
            row, roc, curve = run_record(tag, fold, perf)
            rows.append(row)
            rocs.append(roc)
            curves.append(curve)
            copy_run_outputs(args, fold, tag, results_dir)

    if not rows:
        logger.error("No trained runs found, nothing to compare.")
        return
    pd.DataFrame(rows).to_csv(results_dir / "results_per_run.csv", index=False, float_format="%.4f")
    pd.concat(rocs, ignore_index=True).to_csv(results_dir / "roc_curves.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(results_dir / "training_curves.csv", index=False)
    compare_cnn.make_all(results_dir)
    logger.info(f"Results and comparison graphs saved to {results_dir}")
    if skipped:
        logger.warning(f"Not evaluated (no final checkpoint): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
