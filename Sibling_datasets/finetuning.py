import argparse
import ast
import datetime
import logging.config
import os
from distutils.util import strtobool
from pathlib import Path
from typing import Optional, Callable, Dict, Tuple, Any
from pprint import pformat
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from tqdm import tqdm

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import torch
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import torchvision.models as models
import torchvision.transforms as T
from torchvision.datasets import VisionDataset
from torchvision.datasets.utils import verify_str_arg

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.utilities.model_summary import ModelSummary
from pytorch_lightning.callbacks import GradientAccumulationScheduler, EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar

logger = logging.getLogger(__name__)


class FluorescenceIntensityJitter:
    """Per-channel intensity scaling + gamma jitter, simulating staining/exposure variability."""
    def __init__(self, intensity_range=(0.7, 1.3), gamma_range=(0.8, 1.2), p=0.5):
        self.intensity_range = intensity_range
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, img):
        if torch.rand(1).item() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        n_channels = arr.shape[-1] if arr.ndim == 3 else 1

        scale = np.random.uniform(*self.intensity_range, size=n_channels)
        gamma = np.random.uniform(*self.gamma_range, size=n_channels)

        arr = arr * scale
        arr = np.clip(arr, 0, 1) ** gamma
        arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


class FluorescenceNoise:
    """Additive Gaussian noise simulating SNR variation across acquisitions."""
    def __init__(self, sigma_range=(0.0, 0.03), p=0.3):
        self.sigma_range = sigma_range
        self.p = p

    def __call__(self, img):
        if torch.rand(1).item() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        sigma = np.random.uniform(*self.sigma_range)
        noise = np.random.normal(0, sigma, arr.shape)
        arr = np.clip(arr + noise, 0, 1)
        arr = (arr * 255).astype(np.uint8)
        return Image.fromarray(arr)


class FluorescenceBackgroundShift:
    """Random constant offset simulating autofluorescence/background differences."""
    def __init__(self, offset_range=(-0.03, 0.03), p=0.3):
        self.offset_range = offset_range
        self.p = p

    def __call__(self, img):
        if torch.rand(1).item() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        offset = np.random.uniform(*self.offset_range)
        arr = np.clip(arr + offset, 0, 1)
        arr = (arr * 255).astype(np.uint8)
        return Image.fromarray(arr)

class Augment:
    """
    Stochastic data augmentation pipeline for contrastive self-supervised learning.

    Produces two randomly transformed views of the same input image, forming a
    positive pair (x̃_i, x̃_j) as described in the SimCLR framework. Mean and
    standard deviation for normalization are read from dataset-specific text files.

    Args:
        args: Argument namespace containing dataset paths (``dataset_root``,
            ``dataset_dir``, ``rgb_mean``, ``rgb_std``) and ``img_size``.
        s (float): Colour-jitter strength scaling factor. Defaults to 1.
    """
    
    def __init__(self, args, s=1, ):
        color_jitter = T.ColorJitter(
            0.3 * s, 0.3 * s, 0.3 * s, 0.05 * s
        )
        rgb_mean_path = os.path.join(args.dataset_root, args.dataset_dir, args.rgb_mean)
        rgb_std_path = os.path.join(args.dataset_root, args.dataset_dir, args.rgb_std)
        
        with open(rgb_mean_path) as f:
            line = f.readline()
            line = line.replace("\n", "")
            line = line.strip('[]')
            if "," not in line:
                # self.train_rgb_mean = [float(x)/255 for x in line.split(" ")]

                mean = []
                for x in line.split(" "):
                    if x != '':
                        mean.append(float(x)/255)
                self.train_rgb_mean = mean
            else:
                # self.train_rgb_mean = [float(x)/255 for x in line.split(",")]
                mean = []
                for x in line.split(","):
                    if x != '':
                        mean.append(float(x) / 255)
                self.train_rgb_mean = mean
        
        with open(rgb_std_path) as f:
            line = f.readline()
            line = line.replace("\n", "")
            line = line.strip('[]')
            if "," not in line:
                # self.train_rgb_std = [float(x)/255  for x in line.split(" ")]
                std = []
                for x in line.split(" "):
                    if x != '':
                        std.append(float(x) / 255)
                self.train_rgb_std = std
            else:
                # self.train_rgb_std = [float(x)/255  for x in line.split(",")]
                std = []
                for x in line.split(","):
                    if x != '':
                        std.append(float(x) / 255)
                self.train_rgb_std = std
        
        # 10% of the image
        blur = T.GaussianBlur((3, 3), (0.1, 2.0))
        
        # self.train_transform = T.Compose(
        #     [
        #         T.RandomResizedCrop(size=img_size),
        #         # T.RandomHorizontalFlip(p=0.5),  # with 0.5 probability # no use : already in pre-augmentation
        #         T.RandomApply([color_jitter], p=0.3),
        #         T.RandomApply([blur], p=0.3),
        #         T.RandomGrayscale(p=0.1),
        #         # imagenet stats
        #         T.ToTensor(),
        #         T.Normalize(mean=self.train_rgb_mean, std=self.train_rgb_std)
        #     ]
        # )
        # self.train_transform = T.Compose([
        #     T.RandomResizedCrop(size=args.img_size, scale=(0.8, 1.0)),  # ✅ Critical
        #     T.RandomHorizontalFlip(p=0.5),
        #     T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1),  # Match pretext strength
        #     T.RandomApply([T.GaussianBlur(3, (0.1, 2.0))], p=0.3),
        #     T.ToTensor(),
        #     T.Normalize(mean=self.train_rgb_mean, std=self.train_rgb_std)
        # ])
        self.train_transform = T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            # T.RandomApply([color_jitter], p=0.2),
            T.RandomApply([blur], p=0.2),
            # T.TrivialAugmentWide(interpolation=T.InterpolationMode.BILINEAR),
            # T.RandomRotation(degrees=(-90, 90)),
            FluorescenceIntensityJitter(intensity_range=(0.9 - 0.1 * s, 1.1 + 0.1 * s),
                                        gamma_range=(0.95 - 0.05 * s, 1.05 + 0.05 * s), p=0.3),
            # FluorescenceNoise(sigma_range=(0.0, 0.02 * s), p=0.3),
            FluorescenceBackgroundShift(offset_range=(-0.02 * s, 0.02 * s), p=0.3),
            T.ToTensor(),
            T.Normalize(mean=self.train_rgb_mean, std=self.train_rgb_std),
            # T.RandomErasing(p=0.15, scale=(0.02, 0.15), value='random'),
        ])
        
        self.val_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=self.train_rgb_mean, std=self.train_rgb_std)
        ])
    
    def __call__(self, x):
        """
        Apply the training transform twice to produce a positive pair. (FOR PRETEXT TRAINING)

        Args:
            x: A PIL Image or tensor to augment.

        Returns:
            Tuple[Tensor, Tensor]: Two independently augmented views of ``x``.
        """
        
        return self.train_transform(x), self.train_transform(x)


class Hparams_eval:
    """
    Container for hyper-parameters used during the downstream evaluation phase.

    Wraps the parsed argument namespace and exposes only the subset of fields
    relevant to fine-tuning / linear evaluation, making it easy to log or
    inspect training configuration.

    Args:
        args: Argument namespace produced by :func:`parse_args`.
    """
    
    def __init__(self, args):
        self.args = args
        self.log_every_n_steps = args.log_every_n_steps
        self.epochs = args.epochs
        self.img_size = args.img_size
        self.gradient_accumulation_steps = args.gradient_accumulation_steps
        self.batch_size = args.batch_size
        self.lr = args.lr
        self.pretext_embedding_size = args.pretext_embedding_size
    

class SimCLR_eval(pl.LightningModule):
    """
    Downstream binary classification head built on top of a SimCLR backbone.

    Attaches a multi-layer MLP classifier to a pretrained ResNet-50 encoder and
    fine-tunes the combined network (or only the MLP head in linear-evaluation
    mode) on a labelled binary classification task.

    Args:
        lr (float): Initial learning rate for the SGD optimiser.
        model (nn.Module, optional): Pretrained backbone (e.g. ResNet-50 with
            ``fc`` replaced by ``nn.Identity``). Defaults to ``None``.
        linear_eval (bool): When ``True``, freeze the backbone and train only
            the MLP head (linear evaluation protocol). Defaults to ``False``.

    Attributes:
        class_weights (Tensor or None): Per-class weights passed to cross-entropy
            loss to handle class imbalance. Set externally before training.
        out_features (int): Number of output classes (fixed at 2).
        mlp (nn.Sequential): Classification head appended to the backbone.
        model (nn.Sequential): Full model (backbone + MLP head).
    """
    
    def __init__(self, lr, model=None, linear_eval=False):
        super().__init__()
        self.lr = lr
        self.linear_eval = linear_eval
        self.class_weights = None
        self.out_features = 2
        self.log_temperature = torch.nn.Parameter(torch.zeros(1))  # Initialize to 1.0
        
        self.mlp = torch.nn.Sequential(
            # ---------- 8 LAYERS ARCHITECTURE
            # nn.Linear(2048, 512),
            # nn.BatchNorm1d(512),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(256, 2)
            
            # --------- CARLOS INSPIRED ARCHITECTURE
            # nn.LayerNorm(2048),
            # nn.Linear(2048, 512),
            # nn.ReLU(),
            # nn.Dropout(0.2),
            # nn.LayerNorm(512),
            # nn.Linear(512, 512),
            # nn.ReLU(),
            # nn.Dropout(0.2),
            # nn.Linear(512, 256),
            # nn.ReLU(),
            # nn.Dropout(0.2),
            # nn.Linear(256, 2)
            
            # ---------- 5 LAYERS ARCHITECTURE
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
            
            # ---------- 13 LAYERS ARCHITECTURE
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(256, 2)
            
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            # nn.LeakyReLU(),
            # nn.Dropout(0.2),
            #
            # nn.Linear(256, 128),
            # nn.BatchNorm1d(128),
            # nn.LeakyReLU(),
            # nn.Dropout(0.2),
            #
            # nn.Linear(128, 64),
            # nn.BatchNorm1d(64),
            # nn.LeakyReLU(),
            # nn.Dropout(0.2),
            #
            # nn.Linear(64, self.out_features)
            
            # ---------- 9 LAYERS ARCHITECTURE
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(256, 128),
            # nn.BatchNorm1d(128),
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(128, 2)
            
            # --------- 5 LAYERS ARCHITECTURE
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),  # Batch normalization
            # nn.ReLU(),
            # nn.Dropout(0.3),
            # nn.Linear(256, 2)
            
            # --------- 3 LAYERS ARCHITECTURE
            # torch.nn.ReLU(),  # todo upgrade MLP
            # torch.nn.Dropout(0.1),
            # torch.nn.Linear(512, 2)
        )
        
        self.model = torch.nn.Sequential(
            model, self.mlp
        )
        # if self.linear_eval:
        #     for param in self.model.parameters():
        #         param.requires_grad = False
        if self.linear_eval:
            for param in self.model[0].parameters():  # self.model[0] is the backbone
                param.requires_grad = False
    
        self.head_epochs = 10  # nombre d'époques tête seule
    
    
    def on_train_epoch_start(self):
        if not self.linear_eval:  # gradual unfreeze only in full fine-tuning mode
            if self.current_epoch < self.head_epochs:
                for param in self.model[0].parameters():
                    param.requires_grad = False
                self.model[0].eval()
            else:
                for param in self.model[0].parameters():
                    param.requires_grad = True
                self.model[0].train()
    
    @property
    def temperature(self):
        return torch.exp(self.log_temperature)
    
    def forward(self, X):
        """
        Run the full forward pass through backbone and MLP head.
        Apply temperature scaling to the logits.
        """
        logits = self.model(X)
        return logits / self.temperature  # toujours > 0, plus besoin de +1e-8
    
    # def on_train_epoch_start(self):
    #     """
    #     Re-apply eval mode to the frozen backbone at the start of every epoch.
    #
    #     PyTorch Lightning calls ``self.train()`` on the whole module before each
    #     training epoch, which silently reactivates Dropout and switches BatchNorm
    #     to use batch statistics instead of stored running statistics. This override
    #     counteracts that reset when running in linear-evaluation mode, ensuring the
    #     backbone behaves deterministically throughout training.
    #     """
    #     if self.linear_eval:
    #         self.model[0].eval()
    
    
    def training_step(self, batch, batch_idx):
        """
        Compute training loss and accuracy for a single batch.

        Logs cross-entropy loss (step & epoch) and per-class accuracy (epoch)
        to the configured logger.

        Args:
            batch (Tuple[Tensor, Tensor]): ``(images, labels)`` pair from the
                training DataLoader.
            batch_idx (int): Index of the current batch within the epoch.

        Returns:
            Tensor: Scalar cross-entropy loss for the batch.
        """
        
        x, y = batch
        z = self.forward(x)
        # loss = torch.nn.functional.cross_entropy(z, y, weight=self.class_weights)
        loss = F.cross_entropy(z, y, weight=self.class_weights.to(self.device), label_smoothing=0.2)
        
        self.log('Cross Entropy loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        predicted = z.argmax(1)
        # acc = (predicted == y).sum().item() / y.size(0)
        acc = (predicted == y).float().mean()
        self.log('Train Acc', acc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        # self.log_dict({f'Acc_class_{c}': (predicted == c).float().mean() for c in range(self.out_features)},
        #               sync_dist=True, on_step=False, on_epoch=True, prog_bar=True,)
        return loss
    
    def validation_step(self, batch, batch_idx):
        """
        Compute validation loss and accuracy for a single batch.

        Logs cross-entropy loss and accuracy (step & epoch) to the configured
        logger. The logged ``'Val CE loss'`` metric is used by both
        :class:`~pytorch_lightning.callbacks.EarlyStopping` and the LR scheduler.

        Args:
            batch (Tuple[Tensor, Tensor]): ``(images, labels)`` pair from the
                validation DataLoader.
            batch_idx (int): Index of the current batch within the epoch.

        Returns:
            Tensor: Scalar cross-entropy loss for the batch.
        """
        
        x, y = batch
        z = self.forward(x)
        loss = torch.nn.functional.cross_entropy(z, y, weight=self.class_weights.to(self.device), label_smoothing=0.2)
        
        self.log('Val CE loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        
        predicted = z.argmax(1)
        # acc = (predicted == y).sum().item() / y.size(0)
        acc = (predicted == y).float().mean()
        self.log('Val Accuracy', acc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        # self.log_dict({f'Acc_class_{c}': (predicted == c).float().mean() for c in range(self.out_features)},
        #               sync_dist=True, on_step=False, on_epoch=True, prog_bar=True,)
        
        return loss
    
    def calibrate_temperature(self, val_loader):
        """
        Optimize temperature T to minimize NLL on the validation set.

        Logits are precomputed once (no_grad) since only log_temperature
        is being optimized — avoids keeping the full backbone's autograd
        graph in memory across every LBFGS closure evaluation.
        """
        self.eval()
        max_iter = 50
        
        # ---------- PRECOMPUTE LOGITS ONCE (no grad, no backbone graph kept) ----------
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for x, y in tqdm(val_loader, total=len(val_loader), desc="Precomputing logits for calibration: "):
                x, y = x.to(self.device), y.to(self.device)
                raw_logits = self.model(x)  # backbone + mlp, WITHOUT temperature scaling
                all_logits.append(raw_logits)
                all_labels.append(y)
        
        all_logits = torch.cat(all_logits, dim=0)  # (N, num_classes), no grad needed
        all_labels = torch.cat(all_labels, dim=0)  # (N,)
        
        nll_criterion = torch.nn.CrossEntropyLoss().to(self.device)
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.01, max_iter=max_iter)
        
        logger.info(f"Temperature before calibration: {self.log_temperature.item():.4f}")
        
        with tqdm(total=max_iter, desc="Calibrating temperature: ") as pbar:
            def closure():
                optimizer.zero_grad()
                scaled_logits = all_logits / self.temperature  # cheap: just a scalar division
                loss = nll_criterion(scaled_logits, all_labels)
                loss.backward()
                pbar.update(1)
                return loss
            
            optimizer.step(closure)
        
    def configure_optimizers(self):
        if self.linear_eval:
            optimizer = AdamW([
                {'params': self.mlp.parameters(), 'lr': self.lr, 'weight_decay': 5e-4},
            ])
        else:
            optimizer = AdamW([
                {'params': self.model[0].parameters(), 'lr': self.lr * 0.1, 'weight_decay': 1e-5},
                {'params': self.mlp.parameters(), 'lr': self.lr, 'weight_decay': 5e-4},
            ])
        scheduler = CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs, eta_min=self.lr * 0.05)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}
        }


def load_empty_backbone(num_classes):
    """
    Create a model ResNet-50 with random weights.
    """
    backbone_model = models.resnet50(weights=None, num_classes=num_classes)  # Pas de poids pré-entraînés
    backbone_model.fc = nn.Identity()  # Sortie 512

    logger.info(f'Empty ResNet50 backbone LOADED')
    return backbone_model


def load_pretrained_backbone(checkpoint_path_file, num_classes):
    """
    Reconstruct a ResNet-50 encoder and load pretrained SimCLR backbone weights.

    Replaces the default fully-connected layer with ``nn.Identity`` so the
    model outputs 512-dimensional feature vectors. Only weights whose keys
    start with ``'_forward_module.model.backbone.'`` in the checkpoint are transferred; all
    other keys (e.g. projection head) are silently ignored.

    Args:
        checkpoint_path_file (str or Path): Path to the SimCLR checkpoint file
            (either a raw ``state_dict`` or a dict with a ``'state_dict'`` key).
        num_classes (int): Value forwarded to ``resnet50`` as ``num_classes``;
            has no practical effect once ``fc`` is replaced by ``nn.Identity``.

    Returns:
        nn.Module: ResNet-50 with pretrained backbone weights and an identity
        output layer producing 512-d embeddings.
    """
    
    backbone_model = models.resnet50(weights=None, num_classes=num_classes)
    backbone_model.fc = nn.Identity()  # Sortie 512

    checkpoint = torch.load(checkpoint_path_file, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    # Extract backbone weights only
    backbone_state_dict = {}
    # DEBUG: print first 10 keys
    
    for i, k in enumerate(state_dict.keys()):
        logger.debug(f"model key example : {k}")
        if i > 3:
            break
    for k, v in state_dict.items():
        if k.startswith("_forward_module.model.backbone."):
            new_key = k.replace("_forward_module.model.backbone.", "")
            backbone_state_dict[new_key] = v
        
    # Load weights
    load_result = backbone_model.load_state_dict(
        backbone_state_dict,
        strict=False
    )
    has_weights = any("conv" in k or ("weight" in k and "running" not in k)
                      for k in state_dict.keys())
    logger.info(f"Checkpoint contains conv/weight params: {has_weights}")
    
    missing_keys = '\n'.join( ["Missing key: " + k for k in load_result.missing_keys] )
    unexpected_keys = '\n'.join( ["Unexpected key: " + k for k in load_result.unexpected_keys] )
    
    logger.info(
        f"Loading pretrained backbone:"
        f"\nMissing keys: {len(load_result.missing_keys)}"
        f"\n{missing_keys}"
        f"\nUnexpected keys: {len(load_result.unexpected_keys)}"
        f"\n{unexpected_keys}"
    )
    
    logger.info(f'✅ {len(backbone_state_dict)} params backbone LOADED')
    return backbone_model


class IndexableDataset(VisionDataset):
    """
    Custom dataset for loading binary image classification data from raw binary files.

    Supports multiple data-split modes — including unlabelled pretext data,
    labelled fine-tuning splits, and k-fold cross-validation splits — all
    stored as flat ``.bin`` or ``.npz`` files containing uint8 pixel arrays.

    When a k-fold split is requested, all folds *except* the val fold are
    concatenated to form the training set.

    Args:
        args: Argument namespace. Required fields:

            * ``dataset_root`` – root directory that contains ``dataset_dir``.
            * ``dataset_dir`` – subdirectory for the standard (non-KFold) bins.
            * ``kcv`` (bool) – whether k-fold cross-validation is active.
            * ``kcv_bins`` – directory that contains the per-fold binary files.
            * ``n_folds`` (int) – total number of folds.

        split (str): One of ``'unlabeled'``, ``'train'``, ``'train+finetune'``,
            ``'val+finetune'``, ``'train+kfold'``, ``'val+kfold'``.
        transform (callable, optional): Transform applied to each PIL image
            before returning it. Defaults to ``None``.
        class_weights (Dict[int, float], optional): Per-class sampling weights.
            Overridden automatically for ``'train+finetune'`` and
            ``'val+finetune'`` splits. Defaults to ``None``.
        fold (int): Index of the held-out fold used for k-fold evaluation.
            Ignored for non-kfold splits. Defaults to 0.
        base_folder (str): Unused; reserved for future use.
        kfold_bins_dir (str): Unused; reserved for future use.

    Attributes:
        data (np.ndarray): Images with shape ``(N, 3, 224, 224)``, dtype uint8.
        labels (np.ndarray): Integer class labels, or ``-1`` for unlabelled data.
        class_weights (Tensor or None): Balanced class weights computed from
            label frequencies, available after ``'train+finetune'`` or
            ``'val+finetune'`` splits are loaded.
    """
    
    # class_names_file = config["dataloader"]["class_names_file"]
    
    def __init__(
            self,
            args,
            split: str = 'unlabeled',
            transform: Optional[Callable] = None,
            class_weights: Optional[Dict[int, float]] = None,  # Add this parameter
            fold: int = 0,
    ) -> None:
        super().__init__(root=args.dataset_root, transform=transform)
        self.args=args
        self.train_list = ["unlabeled_train_x.bin", f"{self.args.datafile_base_name}train_x.bin", f"{self.args.datafile_base_name}train_y.bin", ]
        self.val_list = ["unlabeled_val_x.bin", f"{self.args.datafile_base_name}val_x.bin", f"{self.args.datafile_base_name}val_y.bin",]
        self.test_list = [ f"{self.args.datafile_base_name}test_x.bin", f"{self.args.datafile_base_name}test_y.bin"]
        self.splits = ["unlabeled", "train", "train+finetune", "val+finetune", "train+kfold", "val+kfold", "test"]
        
        
        self.split = verify_str_arg(split, "split", self.splits)
        self.class_weights = class_weights
        self.fold = fold
        
        
        
        if split == 'unlabeled':
            self.data, _ = self.__loadfile(self.train_list[0])
            self.labels = np.asarray([-1] * self.data.shape[0])
        
        
        elif split == 'train+finetune':
            self.data, self.labels = self.__loadfile(self.train_list[1], self.train_list[2])
            self.class_weights = self.get_weights_from_bin \
                (os.path.join(self.root, self.args.dataset_dir, self.train_list[2]))
        
        elif split == 'val+finetune':
            self.data, self.labels = self.__loadfile(self.val_list[1], self.val_list[2])
            self.class_weights = self.get_weights_from_bin(os.path.join(self.root, self.args.dataset_dir, self.val_list[2]))
        
        elif split == "train+kfold":
            path_to_data = os.path.join(str(self.args.kcv_bins), str(self.args.kcv_folds), self.train_list[1].replace("train_x.bin", f"fold_{self.fold}_train_x.bin"))
            path_to_labels = os.path.join(str(self.args.kcv_bins), str(self.args.kcv_folds), self.train_list[2].replace("train_y.bin", f"fold_{self.fold}_train_y.bin"))
            logger.info(f"Loaded fold from file {path_to_data}")
            self.class_weights = self.get_weights_from_bin(path_to_labels)
            self.data, self.labels = self.__loadfile(path_to_data, path_to_labels)
            
        elif split == "val+kfold":
            path_to_data = os.path.join(str(self.args.kcv_bins), str(self.args.kcv_folds), self.val_list[1].replace("val_x.bin", f"fold_{self.fold}_val_x.bin"))
            path_to_labels = os.path.join(str(self.args.kcv_bins), str(self.args.kcv_folds), self.val_list[2].replace("val_y.bin", f"fold_{self.fold}_val_y.bin"))
            logger.info(f"Loaded fold from file {path_to_data}")
            self.class_weights = self.get_weights_from_bin(path_to_labels)
            self.data, self.labels = self.__loadfile(path_to_data, path_to_labels)
        
        elif split == 'test':
            self.data, self.labels = self.__loadfile(self.test_list[0], self.test_list[1])
            self.class_weights = self.get_weights_from_bin(os.path.join(self.root, self.args.dataset_dir, self.test_list[1]))
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return self.data.shape[0]
    
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Return the image and its label at ``index``.

        The raw uint8 array is converted to a PIL Image (transposing from
        CHW to HWC layout) before any transform is applied.

        Args:
            index (int): Index of the sample to retrieve.

        Returns:
            Tuple[Any, Any]: ``(image, target)`` where ``image`` is a
            (possibly transformed) PIL Image or Tensor, and ``target`` is the
            integer class label (``-1`` for unlabelled samples).
        """
        
        target: Optional[int]
        if self.labels is not None:
            img, target = self.data[index], int(self.labels[index])
        else:
            img, target = self.data[index], None
        
        # img = Image.fromarray(np.transpose(img, (1, 2, 0)))
        img = Image.fromarray(img)
        # img_to_show = Image.fromarray(img)
        # plt.imshow(img_to_show)
        # plt.show()  # block
        
        if self.transform is not None:
            img = self.transform(img)
        
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        # print(f"split = {self.split} ; target for index {index} : {target}")
        return img, target
    
    @staticmethod
    def open_images_from_file(file):
        """
        Load a flat binary image array from a ``.bin`` or ``.npz`` file.

        Attempts to read the file as a NumPy ``.npz`` archive first; falls back
        to a raw uint8 binary read if that fails. The flat array is reshaped to
        ``(N, 3, 224, 224)`` and the last two axes are transposed.

        Args:
            file (str or Path): Path to the binary image file.

        Returns:
            np.ndarray: Images with shape ``(N, 3, 224, 224)``, dtype uint8,
            with width and height transposed relative to the on-disk layout.
        """
        
        try:
            everything = np.load(file, )["arr_0"]
        except ValueError:
            raise ValueError("Could not load image file from {}".format(file))
        # images = np.transpose(everything, (0, 3, 1, 2))
        return everything
    
    def __loadfile(self, data_file: str, labels_file: Optional[str] = None,
                  ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Load image data and optional labels from disk.

        Args:
            data_file (str): Filename of the binary image file for the
                current fold / split (used as a template in k-fold mode).
            labels_file (str, optional): Filename of the binary label file.
                When ``None``, no labels are loaded and an empty list is
                returned. Defaults to ``None``.
            val_fold (int, optional): Index of the held-out fold. When
                provided along with ``args.kcv=True``, activates k-fold
                loading logic. Defaults to ``None``.

        Returns:
            Tuple[np.ndarray, Optional[np.ndarray]]:
                * ``images`` – array with shape ``(N, 3, 224, 224)``.
                * ``labels`` – uint8 label array of length ``N``, or None
        """
        labels = None
        
        if labels_file:
            path_to_labels = os.path.join(self.root, self.args.dataset_dir, labels_file)
            with open(path_to_labels, "rb") as f:
                labels = np.fromfile(f, dtype=np.uint32)
        
        path_to_data = os.path.join(self.root, self.args.dataset_dir, data_file)
        images = self.open_images_from_file(path_to_data)
        logger.info(f"Dataloader : image shape {images.shape}")
        logger.info(f"DataLoader : split = {self.split}, loading from {path_to_data}")
        logger.info(f"DataLoader : X = {images.shape}, y = {labels.shape}")
        
        assert len(images) == len(labels)
        return images, labels
    
    def get_weights_from_bin(self, path):
        """
        Compute balanced class weights from a binary label file.
    
        Reads the entire file as a flat uint8 array of class indices (0 or 1),
        counts samples per class, and computes inverse-frequency weights
        normalised so that the expected weight of a randomly drawn sample equals 1.
    
        Args:
            path (str or Path): Path to the binary label file (flat uint8 array).
    
        Returns:
            Tensor: 1-D float32 tensor of length ``num_classes`` containing
            the balanced weight for each class.
        """
        with open(path, "rb") as f:
            targets = np.frombuffer(f.read(), dtype=np.uint32)
    
        unique, counts = np.unique(targets, return_counts=True)
        target_count = dict(zip(unique, counts))
        n_samples = sum(target_count.values())
    
        weights = {
            key: n_samples / (len(target_count) * count)
            for key, count in target_count.items()
        }
    
        class_weights_tensor = torch.tensor(list(weights.values()), dtype=torch.float32)
        logger.info(f"class weights: {class_weights_tensor}")
        return class_weights_tensor
  
    
def parse_args():
    """
    Parse command-line arguments for the downstream fine-tuning script.

    Argument groups:

    * **Paths** – project root, model root, checkpoint locations, log files.
    * **Hyper-parameters** – learning rate, batch size, image size, epochs, etc.
    * **Trainer** – monitor metric, early-stopping mode, TensorBoard save dir.
    * **DataLoaders** – RGB normalisation stats files, dataset directories.
    * **Miscellaneous** – k-fold cross-validation flags and paths.

    Returns:
        argparse.Namespace: Parsed arguments with defaults set for a standard
        Mock-HIV fine-tuning run.
    """
    
    # ------ PATHS
    parser = argparse.ArgumentParser(description="Train/validate a strong binary image classifier using the pretext task.")
    
    # parser.add_argument("--root", type=Path, default=Path("/home/wlutz/PycharmProjects/SSL_hiv/"))
    parser.add_argument("--root", type=Path, default=Path("/lus/home/CT1/cad14837/wlutz/SCRIPTS/hiv_image_analysis/"))

    # parser.add_argument("--model_root", type=Path, default=Path("/media/wlutz/SSD NVMe 1/SSL_HIV/MODELS"))
    parser.add_argument("--model_root", type=Path, default=Path("/lus/work/CT1/cad14837/wlutz/MODELS"))

    parser.add_argument("--pretext_id", type=str, default="P-8M5L-06")
    parser.add_argument("--finetuning_id", type=str, default="F-MH-4339-5L-60-G")
    parser.add_argument("--kcv_bins", type=Path, default="/lus/work/CT1/cad14837/wlutz/DATASETS/Merged_datasets_V13/Folds/")
    parser.add_argument("--dataset_dir", type=Path, default="Merged_datasets_V13/")

    
    parser.add_argument("--pretext_weights", type=Path, default="P-8M5L-06/idr_checkpoints/PRETEXT_idr_.ckpt-v15.ckpt/pytorch_model.bin")
    parser.add_argument("--checkpoint", type=Path, default="8M_pretext_finetuning_checkpoints/")
    parser.add_argument("--filename", type=str, default="8M_finetuning_Mock_Hiv_")
    
    # parser.add_argument("--log_config", type=Path, default="/home/wlutz/PycharmProjects/SSL_hiv/scripts/logs/logging.config")
    parser.add_argument("--log_config", type=Path, default="/lus/home/CT1/cad14837/wlutz/SCRIPTS/hiv_image_analysis/scripts/logs/logging.config")
    #
    # parser.add_argument("--log", type=Path, default="/home/wlutz/PycharmProjects/SSL_hiv/scripts/logs/ssl_hiv.log")
    parser.add_argument("--log", type=Path, default="/lus/home/CT1/cad14837/wlutz/SCRIPTS/hiv_image_analysis/scripts/logs/ssl_hiv.log")

    
    # ------ HYPER PARAMETERS
    parser.add_argument("--log_every_n_steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pretext_embedding_size", type=int, default=128)
    # parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    
    # ------- TRAINER
    parser.add_argument("--monitor", type=str, default="Val Accuracy")
    parser.add_argument("--mode", type=str, default="max")
    parser.add_argument("--save_dir", type=str, default="logs")
    parser.add_argument("--name", type=str, default="finetuning")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument( "--pretrained",   type=lambda x: bool(strtobool(x)), default=True )
    
    # ------- DATALOADERS
    parser.add_argument("--rgb_mean", type=Path, default="merged_screenings_(0_1)_train_rgb_mean.txt")
    parser.add_argument("--rgb_std", type=Path, default="merged_screenings_(0_1)_train_rgb_std.txt")
    
    # parser.add_argument("--dataset_root", type=Path, default="/media/wlutz/SSD NVMe 1/SSL_HIV/DATASETS")
    parser.add_argument("--dataset_root", type=Path, default="/lus/work/CT1/cad14837/wlutz/DATASETS")
    
    parser.add_argument("--datafile_base_name", type=str, default="merged_screenings_(0_1)_")
    parser.add_argument("--num_workers", type=int, default=8)

    # ------- MISCELLANEOUS
    parser.add_argument("--kcv", action="store_true", default=False)
    parser.add_argument("--kcv_folds", type=int, default=5)
    parser.add_argument("--kcv_single_fold", type=int, default=3)
    # parser.add_argument("--kcv_bins", type=Path, default="/media/wlutz/SSD NVMe 1/SSL_HIV/DATASETS/Merged_datasets_V7/Folds/")

    
    return parser.parse_args()


if __name__ == '__main__':
    # ---------- LOGS and ARGS ---------- #
    args = parse_args()
    fine_start = datetime.datetime.now()
    with open(args.log, 'w') as f:  # clear logs file
        pass
    logging.config.fileConfig(args.log_config, disable_existing_loggers=False)
    logger = logging.getLogger("__finetuning__")
    
    if args.kcv:
        logger.info(f"{'-' * 45}\nStarting downstream task ( KFold Cross Validation ) \n{'-' * 45}")
    else:
        logger.info(f"{'-' * 45}\nStarting downstream task \n{'-' * 45}")
        
    train_config = Hparams_eval(args)
    
    # ---------- MANAGING SAVE and CHECKPOINT PATHS ---------- #
    if not args.kcv:
        args.kcv_folds = 1
        
    
        
    for fold_index in range(args.kcv_folds):
        
        if args.kcv_single_fold != -1:
            fold = args.kcv_single_fold
        else:
            fold = fold_index
            
        if args.kcv:
            finetuning_save_dir = str(os.path.join(args.model_root, args.pretext_id, args.finetuning_id, str(fold))) # base directory for the finetuning outputs
        else:
            finetuning_save_dir = str(os.path.join(args.model_root, args.pretext_id, args.finetuning_id,))# base directory for the finetuning outputs

        Path(str(finetuning_save_dir)).mkdir(parents=True, exist_ok=True)

        finetuning_checkpoint_dir = os.path.join(str(finetuning_save_dir), "F-checkpoints", ) # Where checkpoints wll be saved
        Path(str(finetuning_checkpoint_dir)).mkdir(parents=True, exist_ok=True)
    
        version = args.pretext_id + '_' + args.finetuning_id
        final_save_name = version + '_Final.ckpt'  # Name for the final fit model
    
        Path(str(os.path.join(finetuning_save_dir, 'F-logs'))).mkdir(parents=True, exist_ok=True)
        save_trainer = os.path.join(finetuning_save_dir, final_save_name)  # Where to save the Trainer
    
        # ---------- PRETEXT LOADING and AUGMENT  ---------- #
        # load resnet backbone if specified
        logger.info(f"Use of pretrained Resnet50 backbone: {args.pretrained==True}")
        backbone_model = load_pretrained_backbone(str(os.path.join(args.model_root, args.pretext_weights)), args.pretext_embedding_size)\
            if args.pretrained==True else load_empty_backbone(args.pretext_embedding_size)
        
        model = SimCLR_eval(train_config.lr, model=backbone_model, linear_eval=False)
    
        augment = Augment(args)
        val_transform = augment.val_transform
        train_transform = augment.train_transform
    
        # ---------- DATA LOADERS ---------- #
        train_split = "train+finetune" if not args.kcv else "train+kfold"
        val_split = "val+finetune" if not args.kcv else "val+kfold"
        idr_train = IndexableDataset(split=train_split,
                                     transform=train_transform,
                                     args=args,
                                     fold=fold)

        train_dataloader = DataLoader(dataset=idr_train,
                                      batch_size=train_config.batch_size,
                                      shuffle=(train_split == 'train' or train_split == 'train+finetune'),
                                      num_workers=args.num_workers,
                                      pin_memory=True,
                                      drop_last=False,
                                      )
    
        idr_val = IndexableDataset(split=val_split,
                                    transform=val_transform,
                                    args=args,
                                    fold=fold)
        val_dataloader = DataLoader(dataset=idr_val,
                                     batch_size=train_config.batch_size,
                                     shuffle=(val_split == 'train' or val_split == 'train+finetune'),
                                     num_workers=args.num_workers,
                                     pin_memory=True,
                                     drop_last=False,
                                     )
    
        # ---------- CHECKPOINTS, LOGGERS, and CALLBACKS ---------- #
        model.class_weights = train_dataloader.dataset.class_weights
        accumulator = GradientAccumulationScheduler(scheduling={0: train_config.gradient_accumulation_steps})
        checkpoint_callback = ModelCheckpoint(filename=version,
                                              dirpath=finetuning_checkpoint_dir,
                                              save_last=True,
                                              save_top_k=1,
                                              monitor=args.monitor,
                                              mode=args.mode)
        tb_logger = pl_loggers.TensorBoardLogger(
            save_dir=finetuning_save_dir,
            name="F-logs", )
        early_stopping_callback = EarlyStopping(
            monitor=args.monitor,
            patience=args.patience,
            mode=args.mode
        )
    
        # ---------- TRAINING and SAVING---------- #
        trainer_args = {
            'accelerator': 'auto',
            'strategy': 'auto',
            'callbacks': [checkpoint_callback, accumulator, early_stopping_callback, TQDMProgressBar(refresh_rate=2)],
            'max_epochs': train_config.epochs,
            'log_every_n_steps': train_config.log_every_n_steps,
            'logger': tb_logger,
            'val_check_interval': 1.0,
        }
        trainer = Trainer(**trainer_args)
    
        trainer.fit(model, train_dataloader, val_dataloader)
        if trainer.is_global_zero:
            model.calibrate_temperature(val_dataloader)
        
        # ---------- SAVE SUMMARY ----------
        summary_path = os.path.join(finetuning_save_dir, "summary.txt")
    
        # If your model is wrapped / has a backbone, choose the module you want summarized.
        # Here, we summarize the LightningModule itself.
        model_summary = ModelSummary(model, max_depth=-1)
    
        # --- WRITING SUMMARY
        with open(summary_path, "w") as f:
            f.write("MODEL SUMMARY\n")
            f.write("=" * 80 + "\n")
            f.write(str(model_summary))
    
            f.write("\n\nARGS\n")
            f.write("=" * 80 + "\n")
            for k, v in vars(args).items():
                f.write(f"{k}: {v}\n")
    
            f.write("\n\nFINAL METRICS\n")
            f.write("=" * 80 + "\n")
            for k, v in trainer.callback_metrics.items():
                try:
                    f.write(f"{k}: {v.item()}\n")
                except Exception:
                    f.write(f"{k}: {v}\n")
                    
        trainer.save_checkpoint(str(save_trainer))
        logger.info(f'Save fine tuned model to {save_trainer}')
        logger.info(f"Args: {args}")
    
        fine_end = datetime.datetime.now()
        logger.info(f"{'-' * 45}\nFine tuning task, elapsed time: {fine_end - fine_start}\n{'-' * 45}")
        
        if args.kcv_single_fold != -1: # -- run only one fold if argument is specified.
            break

