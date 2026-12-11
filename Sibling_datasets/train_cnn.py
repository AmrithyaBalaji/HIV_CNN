"""Training SimpleCNN from scratch on the sibling datasets.

Loading, augmenting and normalising the data with data_cnn.py, which follows finetuning.py,
so the results compare directly with the SimCLR ResNet-50 runs. The outputs use the layout
of finetuning.py, so evaluate_cnn.py can reuse performance.py:

    <model_root>/<pretext_id>/<finetuning_id>_<V>[/<fold>]/
        F-checkpoints/                                  best epoch + last epoch
        F-logs/version_N/                               TensorBoard events
        summary.txt                                     model, args and final metrics
        <pretext_id>_<finetuning_id>_<V>_Final.ckpt     best epoch, temperature-calibrated

<V> is the dataset version taken from --dataset_dir (Merged_datasets_V13 -> V13).

By default every Merged_datasets_V* folder except V9 is trained, one after the other, on
all 5 folds (Folds/5): V7, V8, V10, V11, V12, V13 -> F-CNN-01_V7/0 ... F-CNN-01_V13/4.

Examples:
    python train_cnn.py --finetuning_id F-CNN-01                                 # all but V9, 5 folds each
    python train_cnn.py --datasets Merged_datasets_V7 Merged_datasets_V13       # only these two
    python train_cnn.py --exclude_datasets V9 V12                                # skip V9 and V12
    python train_cnn.py --kcv_single_fold 2                                      # fold 2 of each dataset
    python train_cnn.py --datasets Merged_datasets_V10 --no_kcv                  # plain train/val run
"""
import argparse
import logging
import re
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.utilities.model_summary import ModelSummary
from torch.utils.data import DataLoader

from cnn_model import CNNClassifier
from data_cnn import BinDataset, Transforms

logger = logging.getLogger("train_cnn")


# Arguments and paths. evaluate_cnn.py and screen_drugs_cnn.py import these, so keep their signatures stable.

def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("paths and data")
    group.add_argument("--model_root", type=Path, default=Path(r"D:\abalaji\HIV_CNN\MODELS"))
    group.add_argument("--pretext_id", type=str, default="CNN-scratch",
                       help="Top-level output folder. No pretext training is involved for the CNN.")
    group.add_argument("--finetuning_id", type=str, default="F-CNN-02")
    group.add_argument("--dataset_root", type=Path, default=Path(r"D:\abalaji\HIV_CNN\Sibling_datasets"))
    group.add_argument("--dataset_dir", type=Path, default=Path("Merged_datasets_V10"))
    group.add_argument("--datafile_base_name", type=str, default="merged_screenings_(0_1)_")
    group.add_argument("--rgb_mean", type=Path, default=Path("merged_screenings_(0_1)_train_rgb_mean.txt"))
    group.add_argument("--rgb_std", type=Path, default=Path("merged_screenings_(0_1)_train_rgb_std.txt"))

    group = parser.add_argument_group("datasets")
    group.add_argument("--datasets", type=Path, nargs="+", default=None,
                       help="Dataset folders under --dataset_root, run one after the other. "
                            "Defaults to every Merged_datasets_V* folder except --exclude_datasets.")
    group.add_argument("--exclude_datasets", type=str, nargs="*", default=["V9"],
                       help="Dataset versions to skip when --datasets is not given.")

    group = parser.add_argument_group("k-fold cross-validation")
    # Keeping --kcv only so older command lines still run: the Folds/ splits are already the
    # default, and --no_kcv turns them off.
    group.add_argument("--kcv", action="store_true", default=True, help="Use the Folds/ splits (default).")
    group.add_argument("--no_kcv", dest="kcv", action="store_false",
                       help="Use the plain train/val splits instead of Folds/.")
    group.add_argument("--kcv_folds", type=int, default=5)
    group.add_argument("--kcv_single_fold", type=int, default=-1, help="-1 runs every fold.")
    group.add_argument("--kcv_bins", type=Path, default=None,
                       help="Defaults to <dataset_root>/<dataset_dir>/Folds.")
    return parser


def dataset_tag(dataset_dir: Path) -> str:
    """Shortening a dataset folder to its version: 'Merged_datasets_V13' -> 'V13'. Other names are returned unchanged."""
    match = re.search(r"_(V\d+)$", Path(dataset_dir).name)
    return match.group(1) if match else Path(dataset_dir).name


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """Filling in the defaults that depend on other arguments.

    Appending the dataset version to finetuning_id (F-CNN-01 -> F-CNN-01_V13), so runs on
    different versions get their own folder and file names and never overwrite each other.
    """
    if args.kcv_bins is None:
        args.kcv_bins = args.dataset_root / args.dataset_dir / "Folds"
    tag = dataset_tag(args.dataset_dir)
    if not args.finetuning_id.endswith(f"_{tag}"):
        args.finetuning_id = f"{args.finetuning_id}_{tag}"
    return args


def datasets_to_run(args: argparse.Namespace) -> list[Path]:
    """Returning --datasets if given, else every Merged_datasets_V* folder except the excluded versions.

    Sorting by version number, so V7 comes before V10 (a string sort would put V10 first).
    """
    if args.datasets:
        return list(args.datasets)
    found = [p for p in Path(args.dataset_root).glob("Merged_datasets_V*")
             if p.is_dir() and dataset_tag(p) not in args.exclude_datasets]
    found.sort(key=lambda p: int(dataset_tag(p)[1:]) if dataset_tag(p)[1:].isdigit() else 0)
    return [Path(p.name) for p in found]


def per_dataset_args(base_args: argparse.Namespace, dataset_dir: Path) -> argparse.Namespace:
    """Copying the arguments for one dataset.

    A fresh copy is needed because resolve_args appends the version to finetuning_id and sets
    kcv_bins: on a reused namespace it would append a second version.
    """
    return resolve_args(argparse.Namespace(**{**vars(base_args), "dataset_dir": dataset_dir}))


def folds_to_run(args: argparse.Namespace) -> list[str]:
    """Listing the fold suffixes in performance.py's format: '' for a plain run, '/k' for fold k."""
    if not args.kcv:
        return [""]
    folds = range(args.kcv_folds) if args.kcv_single_fold == -1 else [args.kcv_single_fold]
    return [f"/{k}" for k in folds]


def fold_index(fold: str) -> int:
    return int(fold.lstrip("/")) if fold else 0


def run_dir(args: argparse.Namespace, fold: str = "") -> Path:
    return Path(args.model_root, args.pretext_id, args.finetuning_id + fold)


def final_ckpt_name(args: argparse.Namespace) -> str:
    return f"{args.pretext_id}_{args.finetuning_id}_Final.ckpt"



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple CNN baseline from scratch.")
    add_common_args(parser)

    group = parser.add_argument_group("training")
    group.add_argument("--epochs", type=int, default=150)
    group.add_argument("--batch_size", type=int, default=32)
    group.add_argument("--lr", type=float, default=3e-3, help="Peak learning rate, reached after warmup.")
    group.add_argument("--warmup_epochs", type=int, default=5,
                       help="Linear learning-rate warmup before the cosine decay.")
    group.add_argument("--weight_decay", type=float, default=1e-4)
    group.add_argument("--label_smoothing", type=float, default=0.05)
    group.add_argument("--dropout", type=float, default=0.1)
    group.add_argument("--ema_decay", type=float, default=0.995,
                       help="Decay of the weight EMA used for validation and the saved model. 0 turns it off.")
    group.add_argument("--monitor", type=str, default="Val CE loss",
                       help="Metric that picks the best epoch and drives early stopping.")
    group.add_argument("--mode", type=str, default="min", choices=["min", "max"])
    group.add_argument("--patience", type=int, default=25)
    group.add_argument("--num_workers", type=int, default=8)
    group.add_argument("--seed", type=int, default=42)
    group.add_argument("--resume", action="store_true",
                       help="Continue an interrupted run from F-checkpoints/last.ckpt, and skip runs "
                            "(datasets or folds) whose Final.ckpt already exists.")
    # Not calling resolve_args here: it depends on dataset_dir, so main() calls it once per dataset.
    return parser.parse_args()


def make_loaders(args: argparse.Namespace, fold: str):
    """Building the train and val loaders on the same data as finetuning.py.

    Unlike finetuning.py, which does not shuffle the k-fold training splits, always shuffling
    the training set.
    """
    transforms = Transforms(args)
    train_split, val_split = ("train+kfold", "val+kfold") if args.kcv else ("train+finetune", "val+finetune")
    k = fold_index(fold)
    train_set = BinDataset(args, split=train_split, transform=transforms.train_transform, fold=k)
    val_set = BinDataset(args, split=val_split, transform=transforms.val_transform, fold=k)

    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, train_set.class_weights


@torch.no_grad()
def validation_metrics(model: CNNClassifier, val_loader) -> dict:
    """Computing Val CE loss and Val Accuracy of the model as it is now, the same way validation_step does.

    Needed because trainer.callback_metrics holds the last epoch, not the restored best one.
    """
    logits, labels = model._collect_logits(val_loader)
    logits = logits / model.temperature
    loss = F.cross_entropy(logits, labels, weight=model.class_weights, label_smoothing=model.label_smoothing)
    acc = (logits.argmax(dim=1) == labels).float().mean()
    return {"Val CE loss": loss.item(), "Val Accuracy": acc.item()}


def write_summary(path, model, args, temperature: float, final_metrics: dict) -> None:
    """Writing summary.txt in finetuning.py's format: performance.py parses the lines after 'FINAL METRICS'."""
    rule = "=" * 80
    with open(path, "w") as f:
        f.write(f"MODEL SUMMARY\n{rule}\n{ModelSummary(model, max_depth=-1)}\n")
        f.write(f"\n\nARGS\n{rule}\n")
        f.writelines(f"{k}: {v}\n" for k, v in vars(args).items())
        f.write(f"\n\nCALIBRATION\n{rule}\ntemperature: {temperature}\n")
        f.write(f"\n\nFINAL METRICS\n{rule}\n")
        f.writelines(f"{k}: {float(v)}\n" for k, v in final_metrics.items())


def train_one(args: argparse.Namespace, fold: str) -> None:
    pl.seed_everything(args.seed, workers=True)
    out_dir = run_dir(args, fold)
    if args.resume and (out_dir / final_ckpt_name(args)).exists():
        logger.info(f"Skipping {out_dir}: {final_ckpt_name(args)} already exists")
        return
    ckpt_dir = out_dir / "F-checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training run {out_dir}")

    train_loader, val_loader, class_weights = make_loaders(args, fold)
    model = CNNClassifier(lr=args.lr, weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
                          dropout=args.dropout, class_weights=class_weights,
                          warmup_epochs=args.warmup_epochs, ema_decay=args.ema_decay)

    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, filename=f"{args.pretext_id}_{args.finetuning_id}",
                                 monitor=args.monitor, mode=args.mode, save_top_k=1, save_last=True)
    trainer = Trainer(
        accelerator="auto",
        max_epochs=args.epochs,
        log_every_n_steps=1,
        logger=pl_loggers.TensorBoardLogger(save_dir=out_dir, name="F-logs"),
        callbacks=[checkpoint,
                   EarlyStopping(monitor=args.monitor, mode=args.mode, patience=args.patience),
                   TQDMProgressBar(refresh_rate=2)],
    )
    # Resuming restores weights (net and ema_net), optimizer, scheduler, epoch counter and the
    # ModelCheckpoint / EarlyStopping state. Progress inside the interrupted epoch is lost.
    last_ckpt = ckpt_dir / "last.ckpt"
    ckpt_path = str(last_ckpt) if args.resume and last_ckpt.exists() else None
    if ckpt_path:
        logger.info(f"Resuming from {ckpt_path}")
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
    final_metrics = dict(trainer.callback_metrics)  # last epoch's metrics, as finetuning.py reports them

    # Reloading the best epoch. After fit(), Lightning keeps the last epoch's weights in memory,
    # and calibrating and saving those instead of the best epoch was a bug.
    best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])
    logger.info(f"Restored best epoch from {checkpoint.best_model_path} "
                f"({args.monitor} = {checkpoint.best_model_score.item():.4f})")

    # Calibrating and saving on one process only, in case training ran on several GPUs.
    if not trainer.is_global_zero:
        return
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    # Recording both validation metrics of the best epoch before calibration, whichever one was monitored.
    final_metrics.update({f"Best {k}": v for k, v in validation_metrics(model, val_loader).items()})
    temperature = model.calibrate_temperature(val_loader)
    logger.info(f"Calibrated temperature: {temperature:.4f}")

    write_summary(out_dir / "summary.txt", model, args, temperature, final_metrics)
    final_path = out_dir / final_ckpt_name(args)
    trainer.save_checkpoint(final_path)
    logger.info(f"Saved best, calibrated model to {final_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    base_args = parse_args()
    datasets = datasets_to_run(base_args)
    logger.info(f"Datasets: {[str(d) for d in datasets]}, k-fold: {base_args.kcv}")
    for dataset_dir in datasets:
        args = per_dataset_args(base_args, dataset_dir)
        for fold in folds_to_run(args):
            train_one(args, fold)


if __name__ == "__main__":
    main()
