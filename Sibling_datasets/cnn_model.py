"""SimpleCNN and its Lightning module: the from-scratch baseline for the SimCLR ResNet-50 in finetuning.py.

Following SimCLR_eval for the loss (class-weighted cross-entropy with label smoothing), the
optimiser (AdamW), the logged metric names and post-hoc temperature scaling, and adding:
    - a linear warmup over `warmup_epochs`, then a cosine decay to 5% of the peak learning
      rate, stepped every batch (cosine annealing without restarts, https://arxiv.org/abs/1608.03983);
    - an exponential moving average (EMA) of the weights, used for validation, checkpoint
      selection, calibration and evaluation because it is less noisy than any single epoch.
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
    """Two 3x3 conv-BN-ReLU layers, then a 2x2 max-pool halving height and width.

    The convolutions have no bias because the BatchNorm right after them adds its own shift.
    """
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
    """Mapping (N, 3, 224, 224) images to (N, num_classes) logits, with about 1.2M parameters.

    The four blocks take 224 -> 112 -> 56 -> 28 -> 14; global average pooling then makes the
    linear classifier independent of the input size.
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

        # Keeping the EMA copy out of the optimizer (configure_optimizers only passes self.net);
        # _update_ema moves it towards `net` after every training step.
        self.ema_net = copy.deepcopy(self.net)
        self.ema_net.requires_grad_(False)

        # Registering the weights as a buffer: saved in the checkpoint and moved by .to(device), never trained.
        weights = torch.ones(2) if class_weights is None else class_weights.detach().clone().float()
        self.register_buffer("class_weights", weights)

        # Storing log T rather than T keeps the temperature positive while LBFGS fits it. Only
        # calibrate_temperature() changes it (temperature scaling: https://arxiv.org/abs/1706.04599).
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Switching on self.training: training steps use the raw weights, and everything in eval
        # mode (validation, calibration, evaluation, drug screening) uses the EMA weights.
        net = self.net if self.training else self.ema_net
        return net(x) / self.temperature

    @torch.no_grad()
    def _update_ema(self) -> None:
        # Warming up the decay so the random initial weights fade out quickly. Same schedule as
        # tf.train.ExponentialMovingAverage with num_updates:
        # https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
        decay = min(self.ema_decay, (1 + self.global_step) / (10 + self.global_step))
        for ema, raw in zip(self.ema_net.parameters(), self.net.parameters()):
            ema.lerp_(raw, 1 - decay)
        for ema, raw in zip(self.ema_net.buffers(), self.net.buffers()):
            if ema.dtype.is_floating_point:
                ema.lerp_(raw, 1 - decay)  # BatchNorm running mean and var, averaged like the weights
            else:
                ema.copy_(raw)  # num_batches_tracked is an integer counter, and lerp_ needs floats

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        self._update_ema()

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # Supporting checkpoints saved before the EMA was added: they have no ema_net.* keys,
        # so copying the net.* weights into them.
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
        # Keeping finetuning.py's metric names: performance.py looks them up by name.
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
        """Returning the EMA logits before temperature scaling, which calibrate_temperature fits on."""
        self.eval()
        logits, labels = [], []
        for x, y in loader:
            logits.append(self.ema_net(x.to(self.device)))
            labels.append(y.to(self.device))
        return torch.cat(logits), torch.cat(labels)

    def calibrate_temperature(self, loader, max_iter: int = 50) -> float:
        """Fitting the temperature that minimises the NLL on `loader` (the val set) and returning it.

        Dividing the logits by one positive scalar never changes the argmax: only the confidences
        (ECE, Brier score) change, never the predictions.
        """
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
