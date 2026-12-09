"""Screening drugs with the trained SimpleCNN runs: which drugs make infected images look non-infected?

Classifying every image of the drug-screening bin with every trained run (each sibling dataset
x fold), then scoring each drug per run as performance.test_screening_drugs and
plot_test_screening_drugs do:

    score    % of the drug's images predicted as --condition_index (default 0 = NI)
    p        mean calibrated probability of that class over the drug's images
    product  score x p, from 0 to 100: high when most images look NI and the model is confident

Ranking the drugs by the mean product over all runs, like the "Average Score" column of the
sibling-dataset table in the lab-meeting slides. Each run uses the RGB statistics of the dataset
it was trained on, and the temperature-calibrated EMA weights in its _Final.ckpt.

Outputs (--results_dir, default <model_root>/<pretext_id>/<finetuning_id>_drug_screening):

    drug_scores_per_run.csv      one row per drug x dataset x fold: n_images, score, p, product
    drug_ranking.csv             one row per drug: mean and std over runs, mean product per dataset, rank
    graphs/drug_ranking.png      top drugs by mean product, std whisker, one dot per run, controls shown
    graphs/score_vs_probability.png   mean p against mean score for every drug, with the thresholds
    graphs/sibling_agreement.png      mean product of the top drugs on each sibling dataset

Each run also gets <run_dir>/performance_output/drug_screening_class_<c>.csv.

Examples:
    python screen_drugs_cnn.py --finetuning_id F-CNN-01                                # all runs, 5 folds each
    python screen_drugs_cnn.py --datasets Merged_datasets_V10 --no_kcv                 # one plain run
    python screen_drugs_cnn.py --drug_bin_path D:\\screens\\second_x.bin --drug_hot_encoding D:\\screens\\enc.bin
"""
import argparse
import logging
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import compare_cnn  # imported for its side effect: applying the shared matplotlib style (plt.rcParams)
from compare_cnn import INK, INK_2, SEQUENTIAL, SERIES, version_key
from cnn_model import CNNClassifier
from data_cnn import Transforms
from train_cnn import (add_common_args, dataset_tag, datasets_to_run, final_ckpt_name, fold_index,
                       folds_to_run, per_dataset_args, run_dir)

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

logger = logging.getLogger("screen_drugs_cnn")

CLASS_NAMES = {0: "NI", 1: "HIV"}
# Condition names drawn and flagged as controls rather than drugs.
CONTROL_PATTERN = re.compile(r"^(HIV|NI|mock)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank drugs with every trained SimpleCNN run.")
    add_common_args(parser)
    group = parser.add_argument_group("drug screening")
    group.add_argument("--drug_bin_path", type=Path, default=None,
                       help="Images of the screen (*_x.bin, an .npz). The labels are read from the matching "
                            "*_y.bin. Defaults to <dataset_root>/Merged_labeled_second_screen/"
                            "merged_screenings_second_labeled_x.bin.")
    group.add_argument("--drug_hot_encoding", type=Path, default=None,
                       help="Pickled dict {drug name: label} for the screen. Defaults to "
                            "Drug_hot_encoding_merged_second_screen_labeled.bin next to --drug_bin_path.")
    group.add_argument("--condition_index", type=int, default=0,
                       help="Class whose score is reported: 0 = NI (drug restores a healthy look), 1 = HIV.")
    group.add_argument("--classification_threshold", type=float, default=80,
                       help="Score (%%) a drug must exceed to be highlighted.")
    group.add_argument("--probability_threshold", type=float, default=0.8,
                       help="Mean probability a drug must exceed to be highlighted.")
    group.add_argument("--top_n", type=int, default=30, help="Drugs shown in the ranking graphs.")
    group.add_argument("--batch_size", type=int, default=64)
    group.add_argument("--num_workers", type=int, default=0)
    group.add_argument("--output", type=Path, default=Path("performance_output"),
                       help="Per-run output folder, inside each run directory.")
    group.add_argument("--results_dir", type=Path, default=None,
                       help="Defaults to <model_root>/<pretext_id>/<finetuning_id>_drug_screening.")
    args = parser.parse_args()

    if args.drug_bin_path is None:
        args.drug_bin_path = Path(args.dataset_root, "Merged_labeled_second_screen",
                                  "merged_screenings_second_labeled_x.bin")
    if args.drug_hot_encoding is None:
        args.drug_hot_encoding = args.drug_bin_path.parent / "Drug_hot_encoding_merged_second_screen_labeled.bin"
    if args.results_dir is None:
        args.results_dir = Path(args.model_root, args.pretext_id, f"{args.finetuning_id}_drug_screening")
    return args


def load_screen(x_path: Path, encoding_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loading the screen: images (N, 224, 224, 3) uint8, labels (N,) and a {label: drug name} map."""
    # Deriving the labels path the same way performance.test_screening_drugs does.
    y_path = Path(str(x_path).replace("x.bin", "y.bin"))
    for path in (x_path, y_path, encoding_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: pass --drug_bin_path / --drug_hot_encoding")
    images = np.load(x_path)["arr_0"]
    labels = np.fromfile(y_path, dtype=np.uint32)
    if len(images) != len(labels):
        raise ValueError(f"{len(images)} images but {len(labels)} labels in {x_path}")

    with open(encoding_path, "rb") as f:
        encoding = pickle.load(f)
    # Inverting the pickled {drug name: label} dict, to look names up by label.
    names = {int(label): str(name) for name, label in encoding.items()}
    missing = sorted(set(labels.tolist()) - set(names))
    if missing:
        logger.warning(f"No drug name for labels {missing}: they are reported as label_<n>")
        names.update({m: f"label_{m}" for m in missing})
    logger.info(f"Screen {x_path.name}: {len(images)} images, {len(set(labels.tolist()))} conditions")
    return images, labels, names


class ScreenDataset(Dataset):
    """Serving the screen's images with one dataset's normalisation: each sibling has its own RGB statistics."""

    def __init__(self, images: np.ndarray, transform):
        self.images = images
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.transform(Image.fromarray(self.images[index]))


@torch.no_grad()
def class_probabilities(model: CNNClassifier, loader: DataLoader, device: torch.device, desc: str) -> np.ndarray:
    """Computing calibrated probabilities (N, 2): in eval mode model.forward uses the EMA weights and the temperature."""
    probs = [torch.softmax(model(x.to(device)), dim=1).cpu() for x in tqdm(loader, desc=desc, leave=False)]
    return torch.cat(probs).numpy()


def score_drugs(probs: np.ndarray, labels: np.ndarray, names: dict, condition: int) -> pd.DataFrame:
    """Computing score, p and product per drug, as performance.plot_test_screening_drugs does.

    With two classes, p here equals the original's `proba if pred == condition else 1 - proba`.
    """
    df = pd.DataFrame({"label": labels, "pred": probs.argmax(1), "p": probs[:, condition]})
    per_drug = df.groupby("label").agg(n_images=("p", "size"),
                                      score=("pred", lambda s: 100 * float((s == condition).mean())),
                                      p=("p", "mean")).reset_index()
    per_drug["product"] = per_drug["score"] * per_drug["p"]
    per_drug.insert(0, "drug", per_drug["label"].map(names))
    return per_drug.sort_values("product", ascending=False, ignore_index=True)


def load_run_model(args: argparse.Namespace, fold: str, device: torch.device) -> CNNClassifier:
    path = run_dir(args, fold) / final_ckpt_name(args)
    model = CNNClassifier()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    return model.eval().requires_grad_(False).to(device)


def rank_drugs(per_run: pd.DataFrame) -> pd.DataFrame:
    """Averaging each drug over runs, adding its mean product on each sibling dataset, and ranking by mean product."""
    grouped = per_run.groupby("drug")
    ranking = grouped.agg(n_images=("n_images", "first"), n_runs=("product", "size"),
                          mean_product=("product", "mean"), std_product=("product", "std"),
                          mean_score=("score", "mean"), std_score=("score", "std"),
                          mean_p=("p", "mean"), std_p=("p", "std"))
    per_dataset = per_run.pivot_table(index="drug", columns="dataset", values="product", aggfunc="mean")
    per_dataset = per_dataset[sorted(per_dataset.columns, key=version_key)].add_prefix("product_")
    # Filling the std with 0 for drugs scored by one run only (pandas gives NaN with ddof=1).
    ranking = ranking.join(per_dataset).fillna({"std_product": 0, "std_score": 0, "std_p": 0})
    ranking = ranking.sort_values("mean_product", ascending=False).reset_index()
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.insert(2, "is_control", ranking["drug"].str.match(CONTROL_PATTERN))
    return ranking


def plot_ranking(ranking: pd.DataFrame, per_run: pd.DataFrame, args, out: Path) -> None:
    """Plotting the top drugs by mean product (dot = mean, whisker = std, faint dots = runs), controls in grey."""
    shown = pd.concat([ranking[~ranking["is_control"]].head(args.top_n), ranking[ranking["is_control"]]])
    shown = shown.iloc[::-1].reset_index(drop=True)  # reversing because y grows upwards: best drug on top
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(shown) + 1.4))
    for y, row in shown.iterrows():
        color = INK_2 if row["is_control"] else SERIES[0]
        runs = per_run.loc[per_run["drug"] == row["drug"], "product"].to_numpy()
        ax.scatter(runs, np.full(len(runs), y), s=10, color=color, alpha=0.25, linewidth=0, zorder=2)
        ax.errorbar(row["mean_product"], y, xerr=row["std_product"], fmt="none", ecolor=color,
                    elinewidth=1.2, capsize=2, zorder=3)
        ax.scatter(row["mean_product"], y, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=4)
        ax.text(101.5, y, f"{row['mean_product']:.1f}", va="center", fontsize=8, color=INK)
    labels = [f"{d}  (control)" if c else d for d, c in zip(shown["drug"], shown["is_control"])]
    ax.set_yticks(range(len(shown)), labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(shown) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"score × p (0–100): % of images predicted {CLASS_NAMES.get(args.condition_index)} "
                  f"× mean probability")
    n_runs = per_run.groupby(["dataset", "fold"]).ngroups
    ax.set_title(f"Top {min(args.top_n, int((~ranking['is_control']).sum()))} drugs, mean over {n_runs} runs "
                 f"(whisker = std, faint dots = runs)", loc="left")
    fig.savefig(out)
    plt.close(fig)


def plot_score_vs_probability(ranking: pd.DataFrame, args, out: Path) -> None:
    """Plotting mean p against mean score for every drug, highlighting the drugs above both thresholds."""
    hit = ((ranking["mean_score"] > args.classification_threshold)
           & (ranking["mean_p"] > args.probability_threshold) & ~ranking["is_control"])
    other = ~hit & ~ranking["is_control"]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.axhline(args.classification_threshold, color=INK_2, linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(args.probability_threshold, color=INK_2, linestyle="--", linewidth=0.8, zorder=1)
    ax.scatter(ranking.loc[other, "mean_p"], ranking.loc[other, "mean_score"], s=18, color="#c2c2c2",
               edgecolor="white", linewidth=0.8, label="Other drugs", zorder=2)
    ax.scatter(ranking.loc[hit, "mean_p"], ranking.loc[hit, "mean_score"], s=28, color=SERIES[0],
               edgecolor="white", linewidth=1, label=f"Above both thresholds ({int(hit.sum())})", zorder=3)
    controls = ranking[ranking["is_control"]]
    ax.scatter(controls["mean_p"], controls["mean_score"], s=40, marker="D", color=INK, edgecolor="white",
               linewidth=1, label="Controls", zorder=4)
    # Labelling only the controls and the five best drugs: labels on every point would be unreadable.
    for _, row in pd.concat([controls, ranking[hit].head(5)]).iterrows():
        ax.annotate(row["drug"], (row["mean_p"], row["mean_score"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-2, 102)
    cls = CLASS_NAMES.get(args.condition_index, args.condition_index)
    ax.set_xlabel(f"Mean probability of {cls} (p)")
    ax.set_ylabel(f"% of images predicted {cls} (score)")
    ax.set_title("Every drug, mean over runs (dashed = thresholds)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def plot_sibling_agreement(ranking: pd.DataFrame, args, out: Path) -> None:
    """Drawing a heatmap of the mean product of the top drugs and the controls on each sibling dataset."""
    cols = [c for c in ranking.columns if c.startswith("product_")]
    if len(cols) < 2:
        logger.info("Only one dataset: no sibling agreement graph")
        return
    shown = pd.concat([ranking[~ranking["is_control"]].head(args.top_n), ranking[ranking["is_control"]]])
    values = shown[cols].to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f7f7"] + SEQUENTIAL)
    fig, ax = plt.subplots(figsize=(0.75 * len(cols) + 3, 0.26 * len(shown) + 1.4))
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 60 else INK)
    ax.set_xticks(range(len(cols)), [c.removeprefix("product_") for c in cols])
    ax.set_yticks(range(len(shown)), shown["drug"], fontsize=8)
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="score × p, mean over folds")
    ax.set_title("Do the sibling datasets agree? Top drugs and controls", loc="left")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    base_args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels, names = load_screen(base_args.drug_bin_path, base_args.drug_hot_encoding)

    results, skipped = [], []
    for dataset_dir in datasets_to_run(base_args):
        args = per_dataset_args(base_args, dataset_dir)
        tag = dataset_tag(dataset_dir)
        # Building one loader per dataset, not per fold: the normalisation depends on the dataset only.
        loader = DataLoader(ScreenDataset(images, Transforms(args).val_transform),
                            batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
        for fold in folds_to_run(args):
            if not (run_dir(args, fold) / final_ckpt_name(args)).exists():
                logger.warning(f"Skipping {run_dir(args, fold)}: no {final_ckpt_name(args)} (not trained yet?)")
                skipped.append(f"{tag}{fold}")
                continue
            model = load_run_model(args, fold, device)
            probs = class_probabilities(model, loader, device, desc=f"{tag}{fold}")
            per_drug = score_drugs(probs, labels, names, args.condition_index)

            out_dir = run_dir(args, fold) / args.output
            out_dir.mkdir(parents=True, exist_ok=True)
            per_drug.to_csv(out_dir / f"drug_screening_class_{args.condition_index}.csv",
                            index=False, float_format="%.4f")
            per_drug.insert(1, "dataset", tag)
            per_drug.insert(2, "fold", fold_index(fold) if fold else "full")
            results.append(per_drug)

    if not results:
        logger.error("No trained runs found, nothing to screen.")
        return
    per_run = pd.concat(results, ignore_index=True)
    ranking = rank_drugs(per_run)

    results_dir = Path(base_args.results_dir)
    graphs = results_dir / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(results_dir / "drug_scores_per_run.csv", index=False, float_format="%.4f")
    ranking.to_csv(results_dir / "drug_ranking.csv", index=False, float_format="%.4f")
    plot_ranking(ranking, per_run, base_args, graphs / "drug_ranking.png")
    plot_score_vs_probability(ranking, base_args, graphs / "score_vs_probability.png")
    plot_sibling_agreement(ranking, base_args, graphs / "sibling_agreement.png")

    pd.set_option("display.width", 160)
    logger.info("Top drugs:\n" + ranking.head(15)[["rank", "drug", "mean_product", "std_product",
                                                   "mean_score", "mean_p", "n_images"]].to_string(index=False))
    logger.info(f"Drug screening results saved to {results_dir}")
    if skipped:
        logger.warning(f"Not screened (no final checkpoint): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
