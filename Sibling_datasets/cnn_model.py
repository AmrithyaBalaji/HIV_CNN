"""A small CNN trained from scratch, as a baseline for the SimCLR ResNet-50 in finetuning.py.

Similar to SimCLR_eval: class-weighted
cross-entropy with label smoothing, AdamW, the same logged metric names, and post-hoc
temperature scaling. On top of that:
    - the learning rate warms up linearly for `warmup_epochs`, then follows a cosine curve
      down to 5% of its peak, updated every step;
    - an exponential moving average (EMA) of the weights is kept. Validation, checkpoint
      selection, calibration and evaluation all use the EMA weights, which are smoother
      than the raw weights of any single epoch.
"""
import copy
import math

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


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

    def __init__(self, lr: float = 3e-3, weight_decay: float = 1e-4, label_smoothing: float = 0.05,
                 dropout: float = 0.1, class_weights: torch.Tensor | None = None,
                 warmup_epochs: int = 5, ema_decay: float = 0.995):
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.warmup_epochs = warmup_epochs
        self.ema_decay = ema_decay
        self.net = SimpleCNN(dropout=dropout)

        # EMA copy of `net`: updated after every training step, never by the optimizer.
        self.ema_net = copy.deepcopy(self.net)
        self.ema_net.requires_grad_(False)

        # Stored in the checkpoint so the loss can be reproduced after loading.
        weights = torch.ones(2) if class_weights is None else class_weights.detach().clone().float()
        self.register_buffer("class_weights", weights)

        # Fitted only by calibrate_temperature(), never by the training optimizer.
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Training steps use the raw weights; everything in eval mode uses the EMA weights.
        net = self.net if self.training else self.ema_net
        return net(x) / self.temperature

    @torch.no_grad()
    def _update_ema(self) -> None:
        # Lower decay early on so the EMA is not dominated by the random initial weights.
        decay = min(self.ema_decay, (1 + self.global_step) / (10 + self.global_step))
        for ema, raw in zip(self.ema_net.parameters(), self.net.parameters()):
            ema.lerp_(raw, 1 - decay)
        for ema, raw in zip(self.ema_net.buffers(), self.net.buffers()):
            if ema.dtype.is_floating_point:
                ema.lerp_(raw, 1 - decay)  # BatchNorm running mean / var
            else:
                ema.copy_(raw)  # num_batches_tracked

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        self._update_ema()

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # Checkpoints saved before EMA was added have no ema_net weights: use the raw ones.
        if not any(k.startswith("ema_net.") for k in state_dict):
            state_dict = dict(state_dict)
            state_dict.update({"ema_net." + k[len("net."):]: v
                               for k, v in list(state_dict.items()) if k.startswith("net.")})
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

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
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = int(total_steps * self.warmup_epochs / max(1, self.trainer.max_epochs))
        floor = 0.05

        def lr_factor(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    @torch.no_grad()
    def _collect_logits(self, loader) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        logits, labels = [], []
        for x, y in loader:
            logits.append(self.ema_net(x.to(self.device)))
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
