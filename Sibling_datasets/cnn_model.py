"""A small CNN trained from scratch, as a baseline for the SimCLR ResNet-50 in finetuning.py.

Similar to SimCLR_eval: class-weighted
cross-entropy with label smoothing, AdamW + cosine schedule, the same logged metric
names, and post-hoc temperature scaling.
"""
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers, then 2x2 max pooling (halves height and width)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """(N, 3, 224, 224) images -> (N, num_classes) logits.

    Four blocks take 224 -> 112 -> 56 -> 28 -> 14, then global average pooling
    and a linear classifier. About 1.2M parameters.
    """

    def __init__(self, channels=(32, 64, 128, 256), num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        blocks, in_channels = [], 3
        for out_channels in channels:
            blocks.append(conv_block(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CNNClassifier(pl.LightningModule):
    """Lightning wrapper around SimpleCNN for binary HIV (1) / NI (0) classification."""

    def __init__(self, lr: float = 1e-3, weight_decay: float = 1e-4, label_smoothing: float = 0.2,
                 dropout: float = 0.3, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.net = SimpleCNN(dropout=dropout)

        # Stored in the checkpoint so the loss can be reproduced after loading.
        weights = torch.ones(2) if class_weights is None else class_weights.detach().clone().float()
        self.register_buffer("class_weights", weights)

        # Fitted only by calibrate_temperature(), never by the training optimizer.
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) / self.temperature

    def _shared_step(self, batch, loss_name: str, acc_name: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y, weight=self.class_weights, label_smoothing=self.label_smoothing)
        acc = (logits.argmax(dim=1) == y).float().mean()
        # Same metric names as finetuning.py, so performance.py plots them unchanged.
        self.log(loss_name, loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(acc_name, acc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "Cross Entropy loss", "Train Acc")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "Val CE loss", "Val Accuracy")

    def configure_optimizers(self):
        optimizer = AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs, eta_min=self.lr * 0.05)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    @torch.no_grad()
    def _collect_logits(self, loader) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        logits, labels = [], []
        for x, y in loader:
            logits.append(self.net(x.to(self.device)))
            labels.append(y.to(self.device))
        return torch.cat(logits), torch.cat(labels)

    def calibrate_temperature(self, loader, max_iter: int = 50) -> float:
        """Fit the temperature that minimises NLL on `loader` (usually the val set). Returns it."""
        logits, labels = self._collect_logits(loader)
        self.log_temperature.requires_grad_(True)
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.01, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(logits / self.temperature, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.log_temperature.requires_grad_(False)
        return self.temperature.item()
