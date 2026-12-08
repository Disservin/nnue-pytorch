import torch
from torch import nn

from .input_feature import InputFeature


def _build_pp3wide_maps():
    """File-invariant (c1, c2, df, r1, r2) map for active PP_3Wide rows."""
    n = PP3Wide.NUM_INPUTS
    map_fi = [-1] * n
    fi_ids: dict[tuple[int, int, int, int, int], int] = {}
    for hi in range(96):
        c1, sq1 = hi // 48, (hi % 48) + 8
        f1, r1 = sq1 & 7, sq1 >> 3
        for lo in range(hi):
            c2, sq2 = lo // 48, (lo % 48) + 8
            f2, r2 = sq2 & 7, sq2 >> 3
            if abs(f1 - f2) <= 1:
                idx = hi * (hi - 1) // 2 + lo
                key = (c1, c2, f1 - f2, r1, r2)
                map_fi[idx] = fi_ids.setdefault(key, len(fi_ids))
    return torch.tensor(map_fi, dtype=torch.int32), len(fi_ids)


class PP3Wide(InputFeature):
    HASH = 0x5C80FA69
    FEATURE_NAME = "PP_3Wide"
    INPUT_FEATURE_NAME = "PP_3Wide"
    MAX_ACTIVE_FEATURES = 100

    NUM_INPUTS = 4560
    NUM_REAL_FEATURES = 4560
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.hier_factors = hier_factors
        self.weight = nn.Parameter(
            torch.empty(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )
        if self.hier_factors:
            m_fi, n_fi = _build_pp3wide_maps()
            self.virtual_fileinv_weight = nn.Parameter(
                torch.zeros(n_fi, num_outputs, dtype=torch.float32)
            )
            self.register_buffer("map_fileinv", m_fi, persistent=False)

        self.reset_parameters()

    def virtual_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not self.hier_factors:
            return []
        return [(self.virtual_fileinv_weight, self.map_fileinv)]

    @torch.no_grad()
    def coalesce(self) -> None:
        if not self.hier_factors:
            return
        self.weight.data.copy_(self.merged_weight().data)
        self.zero_virtual_weights()

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        if not self.hier_factors:
            return
        self.virtual_fileinv_weight.zero_()

    @torch.no_grad()
    def init_weights(self) -> None:
        self.zero_virtual_weights()

    def clip_weights(self, quantization) -> None:
        min_w, max_w = quantization.get_ft_weight_bounds(self.EXPORT_WEIGHT_DTYPE)
        if not self.hier_factors:
            self.weight.data.clamp_(min_w, max_w)
            return
        with torch.no_grad():
            merged = self.merged_weight()
            delta = merged.clamp(min_w, max_w) - merged
            self.weight.data.add_(delta)

    @torch.no_grad()
    def get_export_weights(self) -> torch.Tensor:
        return self.merged_weight().data.clone()

    @torch.no_grad()
    def load_export_weights(self, export_weight: torch.Tensor) -> None:
        self.weight.data.copy_(export_weight)
        self.zero_virtual_weights()
