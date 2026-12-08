import math
from abc import ABC, abstractmethod

import torch
from torch import nn


class InputFeature(nn.Module, ABC):
    NAME: str
    HASH: int
    NUM_INPUTS: int
    MAX_ACTIVE_FEATURES: int
    NUM_REAL_FEATURES: int
    EXPORT_WEIGHT_DTYPE: torch.dtype = torch.int16
    # The rows form NUM_BUCKETS consecutive blocks of NUM_INPUTS // NUM_BUCKETS rows (K32H3: one per
    # king bucket and state), and the active rows of one perspective all fall in a single block.
    NUM_BUCKETS: int = 1

    def virtual_layout(self) -> tuple[torch.Tensor, int] | None:
        """(virtual_weight, num_buckets) for a feature whose effective weight is
        ``weight + virtual_weight.repeat(num_buckets, 1)``, else None. merged_weight() and the
        fused merge kernel (fused_weight_quant) both build the weight from it."""
        return None

    def virtual_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Optional list of (virtual_table, row_map) additive factorizers.
        row_map is int32 of length NUM_INPUTS; entries < 0 skip adding."""
        return []

    def merged_weight(self) -> torch.Tensor:
        """Return effective weight matrix (with virtual weights merged if applicable)."""
        factors = self.virtual_factors()
        if factors:
            w = self.weight
            for v, rmap in factors:
                valid = rmap >= 0
                if valid.all():
                    w = w + v[rmap]
                else:
                    idx = rmap.clamp(min=0)
                    w = w + v[idx] * valid.unsqueeze(1).to(w.dtype)
            return w
        layout = self.virtual_layout()
        if layout is None:
            return self.weight
        virtual_weight, num_buckets = layout
        return self.weight + virtual_weight.repeat(num_buckets, 1)

    @abstractmethod
    def coalesce(self) -> None: ...

    @abstractmethod
    def zero_virtual_weights(self) -> None: ...

    @abstractmethod
    def init_weights(self) -> None: ...

    @abstractmethod
    def get_export_weights(self) -> torch.Tensor: ...

    @abstractmethod
    def load_export_weights(self, export_weight: torch.Tensor) -> None: ...

    def clip_weights(self, quantization) -> None:
        min_w, max_w = quantization.get_ft_weight_bounds(self.EXPORT_WEIGHT_DTYPE)
        self.weight.data.clamp_(min_w, max_w)

    def reset_parameters(self):
        sigma = math.sqrt(1 / self.NUM_INPUTS)
        with torch.no_grad():
            self.weight.uniform_(-sigma, sigma)
