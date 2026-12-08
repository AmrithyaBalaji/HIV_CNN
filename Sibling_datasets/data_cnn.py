"""Data loading for the CNN baseline.

Same logic as IndexableDataset and Augment in finetuning.py, so the CNN sees exactly the
data the SimCLR ResNet-50 sees: the same .bin files, splits, augmentations, normalisation
and class weights. Only the splits the CNN uses are kept, and the pretext-only parts
(unlabelled data, the SimCLR positive pair) are left out.

File formats:
    *_x.bin   NumPy .npz archive, images under "arr_0", uint8 of shape (N, 224, 224, 3)
    *_y.bin   raw uint32 labels: 1 = HIV, 0 = NI
    *_rgb_mean.txt / *_rgb_std.txt   one line "[r g b]" on the 0-255 scale
"""
import logging
import os

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

SPLITS = ("train+finetune", "val+finetune", "train+kfold", "val+kfold", "test")


# ---------- Augmentations ---------- #

class FluorescenceIntensityJitter:
    """Per-channel intensity scaling + gamma jitter, simulating staining/exposure variability."""

    def __init__(self, intensity_range=(0.7, 1.3), gamma_range=(0.8, 1.2), p=0.5):
        self.intensity_range = intensity_range
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        n_channels = arr.shape[-1] if arr.ndim == 3 else 1
        scale = np.random.uniform(*self.intensity_range, size=n_channels)
        gamma = np.random.uniform(*self.gamma_range, size=n_channels)
        arr = np.clip(arr * scale, 0, 1) ** gamma
        return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))


class FluorescenceBackgroundShift:
    """Random constant offset simulating autofluorescence/background differences."""

    def __init__(self, offset_range=(-0.03, 0.03), p=0.3):
        self.offset_range = offset_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        arr = np.clip(arr + np.random.uniform(*self.offset_range), 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))


def read_rgb_stats(path) -> list[float]:
    """Read '[r g b]' or '[r, g, b]' on the 0-255 scale and return it on the 0-1 scale."""
    with open(path) as f:
        line = f.readline().strip().strip("[]")
    return [float(x) / 255 for x in line.replace(",", " ").split()]


class Transforms:
    """Train and val transforms, normalised with the training split's RGB mean/std.

    `train_rgb_mean` / `train_rgb_std` keep the names performance.py expects.
    `s` scales the strength of the fluorescence augmentations, as in finetuning.Augment.
    """

    def __init__(self, args, s: float = 1):
        self.train_rgb_mean = read_rgb_stats(os.path.join(args.dataset_root, args.dataset_dir, args.rgb_mean))
        self.train_rgb_std = read_rgb_stats(os.path.join(args.dataset_root, args.dataset_dir, args.rgb_std))
        normalize = T.Normalize(mean=self.train_rgb_mean, std=self.train_rgb_std)

        self.train_transform = T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.GaussianBlur((3, 3), (0.1, 2.0))], p=0.2),
            FluorescenceIntensityJitter(intensity_range=(0.9 - 0.1 * s, 1.1 + 0.1 * s),
                                        gamma_range=(0.95 - 0.05 * s, 1.05 + 0.05 * s), p=0.3),
            FluorescenceBackgroundShift(offset_range=(-0.02 * s, 0.02 * s), p=0.3),
            T.ToTensor(),
            normalize,
        ])
        self.val_transform = T.Compose([T.ToTensor(), normalize])


# ---------- Dataset ---------- #

def split_paths(args, split: str, fold: int = 0) -> tuple[str, str]:
    """Return (images, labels) file paths for a split.

    train+finetune / val+finetune / test -> <dataset_root>/<dataset_dir>/<base><train|val|test>_{x,y}.bin
    train+kfold / val+kfold             -> <kcv_bins>/<kcv_folds>/<base>fold_<k>_<train|val>_{x,y}.bin
    """
    stage = split.split("+")[0]
    if split.endswith("+kfold"):
        directory = os.path.join(args.kcv_bins, str(args.kcv_folds))
        stem = f"{args.datafile_base_name}fold_{fold}_{stage}"
    else:
        directory = os.path.join(args.dataset_root, args.dataset_dir)
        stem = f"{args.datafile_base_name}{stage}"
    return os.path.join(directory, f"{stem}_x.bin"), os.path.join(directory, f"{stem}_y.bin")


def balanced_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights n / (n_classes * count), ordered by class index."""
    classes, counts = np.unique(labels, return_counts=True)
    weights = len(labels) / (len(classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)


class BinDataset(Dataset):
    """Labelled images from the sibling-dataset .bin files.

    Args:
        args: needs dataset_root, dataset_dir, datafile_base_name, and for k-fold
            splits kcv_bins and kcv_folds.
        split: one of SPLITS.
        transform: applied to each PIL image.
        fold: fold index, only used by the k-fold splits.

    Attributes:
        data: uint8 images, shape (N, 224, 224, 3).
        labels: uint32 labels, shape (N,).
        class_weights: balanced weights computed from this split's labels.
    """

    def __init__(self, args, split: str, transform=None, fold: int = 0):
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")
        self.split = split
        self.transform = transform

        images_path, labels_path = split_paths(args, split, fold)
        self.data = np.load(images_path)["arr_0"]
        self.labels = np.fromfile(labels_path, dtype=np.uint32)
        if len(self.data) != len(self.labels):
            raise ValueError(f"{len(self.data)} images but {len(self.labels)} labels in {images_path}")

        self.class_weights = balanced_class_weights(self.labels)
        logger.info(f"Loaded {split} from {images_path}: X = {self.data.shape}, "
                    f"class weights = {self.class_weights.tolist()}")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        img = Image.fromarray(self.data[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])
