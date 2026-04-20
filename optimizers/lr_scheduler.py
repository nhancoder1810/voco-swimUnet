# Copyright 2020-2021 MONAI Consortium (Apache-2.0)
# Adapted from https://github.com/Luffy03/VoCo/blob/main/optimizers/lr_scheduler.py

import math
import warnings
from typing import List

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler


class WarmupCosineSchedule(LambdaLR):
    """Linear warmup then cosine decay (step-based)."""

    def __init__(self, optimizer: Optimizer, warmup_steps: int,
                 t_total: int, cycles: float = 0.5,
                 last_epoch: int = -1) -> None:
        self.warmup_steps = warmup_steps
        self.t_total      = t_total
        self.cycles       = cycles
        super().__init__(optimizer, self.lr_lambda, last_epoch)

    def lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return float(step) / float(max(1.0, self.warmup_steps))
        progress = float(step - self.warmup_steps) / float(
            max(1, self.t_total - self.warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(
            math.pi * float(self.cycles) * 2.0 * progress
        )))


class LinearWarmupCosineAnnealingLR(_LRScheduler):
    """Linear warmup then cosine annealing (epoch-based)."""

    def __init__(self, optimizer: Optimizer, warmup_epochs: int,
                 max_epochs: int, warmup_start_lr: float = 0.0,
                 eta_min: float = 0.0, last_epoch: int = -1) -> None:
        self.warmup_epochs    = warmup_epochs
        self.max_epochs       = max_epochs
        self.warmup_start_lr  = warmup_start_lr
        self.eta_min          = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.", UserWarning
            )

        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)

        if self.last_epoch < self.warmup_epochs:
            return [
                g["lr"] + (base - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base, g in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        if self.last_epoch == self.warmup_epochs:
            return list(self.base_lrs)

        if (self.last_epoch - 1 - self.max_epochs) % (
                2 * (self.max_epochs - self.warmup_epochs)) == 0:
            return [
                g["lr"] + (base - self.eta_min)
                * (1 - math.cos(math.pi / (self.max_epochs - self.warmup_epochs))) / 2
                for base, g in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        return [
            (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs)
                          / (self.max_epochs - self.warmup_epochs)))
            / (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs - 1)
                            / (self.max_epochs - self.warmup_epochs)))
            * (g["lr"] - self.eta_min) + self.eta_min
            for g in self.optimizer.param_groups
        ]

    def _get_closed_form_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_epochs:
            return [
                self.warmup_start_lr
                + self.last_epoch * (base - self.warmup_start_lr)
                / (self.warmup_epochs - 1)
                for base in self.base_lrs
            ]
        return [
            self.eta_min
            + 0.5 * (base - self.eta_min)
            * (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs)
                            / (self.max_epochs - self.warmup_epochs)))
            for base in self.base_lrs
        ]
