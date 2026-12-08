import math
from dataclasses import dataclass
from typing import Any, Literal

import torch


@dataclass(kw_only=True, frozen=False)
class LRSchedulerConfig:
    gamma: float = 0.992
    """Multiplicative factor applied to the learning rate after every epoch."""

    lr_schedule: Literal["onecycle", "wsd"] = "onecycle"
    """Per-step LR schedule when one_cycle_steps > 0: 'onecycle' (default) or 'wsd' (warmup-stable-decay)."""

    wsd_decay_pct: float = 0.25
    """Fraction of total steps at the end spent decaying in the WSD schedule."""

    one_cycle_steps: int = 0
    """Number of steps for the One Cycle LR scheduler. If set to a positive value, One Cycle LR scheduler will be used. If set to 0 or a negative value, StepLR with step_size=1 will be used."""

    one_cycle_warmup_pct: float = 0.05
    """Fraction of the cycle to spend increasing the learning rate in the One Cycle LR scheduler."""

    one_cycle_start_div: float = 25
    """Initial lr div factor when using One Cycle LR scheduler."""

    one_cycle_final_div: float = 1e3
    """Final lr div factor when using One Cycle LR scheduler."""


class SafeOneCycleLR(torch.optim.lr_scheduler.OneCycleLR):
    def step(self, epoch=None):
        if self.last_epoch < self.total_steps - 1:
            super().step(epoch)


class WSDScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Warmup -> Stable plateau -> Cosine decay per-step scheduler."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_pct: float,
        decay_pct: float,
        start_div: float,
        final_div: float,
        last_epoch: int = -1,
    ):
        self.total_steps = total_steps
        self.warmup_steps = max(1, int(total_steps * warmup_pct))
        decay_steps = max(1, int(total_steps * decay_pct))
        self.decay_start = max(self.warmup_steps, total_steps - decay_steps)
        self.start_factor = 1.0 / start_div
        self.min_factor = 1.0 / (start_div * final_div)
        super().__init__(optimizer, last_epoch=last_epoch)

    def _factor(self, step: int) -> float:
        if step < self.warmup_steps:
            t = step / self.warmup_steps
            return self.start_factor + (1.0 - self.start_factor) * t
        if step < self.decay_start:
            return 1.0
        if step >= self.total_steps - 1:
            return self.min_factor
        t = (step - self.decay_start) / max(1, self.total_steps - 1 - self.decay_start)
        return self.min_factor + 0.5 * (1.0 - self.min_factor) * (
            1.0 + math.cos(math.pi * t)
        )

    def get_lr(self) -> list[float]:
        factor = self._factor(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if self.last_epoch < self.total_steps - 1:
            super().step(epoch)


def setup_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: LRSchedulerConfig,
) -> torch.optim.lr_scheduler.StepLR | dict[str, Any]:
    if config.one_cycle_steps <= 0:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=1, gamma=config.gamma
        )
    elif config.lr_schedule == "wsd":
        wsd_scheduler = WSDScheduler(
            optimizer,
            total_steps=config.one_cycle_steps,
            warmup_pct=config.one_cycle_warmup_pct,
            decay_pct=config.wsd_decay_pct,
            start_div=config.one_cycle_start_div,
            final_div=config.one_cycle_final_div,
        )
        scheduler = {"scheduler": wsd_scheduler, "interval": "step"}
    else:
        LRs = [group["lr"] for group in optimizer.param_groups]
        one_cycle_scheduler = SafeOneCycleLR(
            optimizer,
            max_lr=LRs,
            total_steps=config.one_cycle_steps,
            div_factor=config.one_cycle_start_div,
            final_div_factor=config.one_cycle_final_div,
            pct_start=config.one_cycle_warmup_pct,
            cycle_momentum=False,
        )
        scheduler = {"scheduler": one_cycle_scheduler, "interval": "step"}

    return scheduler
