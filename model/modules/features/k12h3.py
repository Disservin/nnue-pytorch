import torch
from torch import nn

from .input_feature import InputFeature

# 12 king buckets (PlentyChess layout), indexed by the oriented own-king square (king on e..h):
# one bucket per square on ranks 1-2, edge/centre on rank 3, one for rank 4, one for ranks 5-8.
# Must match Stockfish's Features::K12H3::KingBuckets and the data loader's K12H3.
# fmt: off
KingBuckets = [
  -1, -1, -1, -1,  3,  2,  1,  0,
  -1, -1, -1, -1,  7,  6,  5,  4,
  -1, -1, -1, -1,  9,  9,  8,  8,
  -1, -1, -1, -1, 10, 10, 10, 10,
  -1, -1, -1, -1, 11, 11, 11, 11,
  -1, -1, -1, -1, 11, 11, 11, 11,
  -1, -1, -1, -1, 11, 11, 11, 11,
  -1, -1, -1, -1, 11, 11, 11, 11,
]
# fmt: on


class K12H3(InputFeature):
    """K32H3 with 12 king buckets instead of 32.

    A bucket now holds several own-king squares, so own and enemy king keep separate planes in
    the export too (12 piece planes, 768 rows per bucket); the engine's K12H3 does the same.
    """

    HASH = 0xAB0012C3
    FEATURE_NAME = "K12H3^"
    INPUT_FEATURE_NAME = "K12H3"
    MAX_ACTIVE_FEATURES = 32

    NUM_SQ = 64
    NUM_PT = 12
    NUM_PLANES = NUM_SQ * NUM_PT  # 768
    NUM_KING_BUCKETS = 12
    NUM_STATES = 3
    NUM_BUCKETS = NUM_KING_BUCKETS * NUM_STATES  # 36
    NUM_INPUTS = NUM_PLANES * NUM_BUCKETS  # 27,648
    NUM_INPUTS_VIRTUAL = NUM_PLANES  # 768

    NUM_REAL_FEATURES = NUM_INPUTS  # 27,648: no king-plane merge at export
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int):
        super().__init__()

        self.num_outputs = num_outputs
        self.weight = nn.Parameter(
            torch.empty(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )
        self.virtual_weight = nn.Parameter(
            torch.zeros(self.NUM_INPUTS_VIRTUAL, num_outputs, dtype=torch.float32)
        )

        self.reset_parameters()

    def virtual_layout(self) -> tuple[torch.Tensor, int]:
        return self.virtual_weight, self.NUM_BUCKETS

    @torch.no_grad()
    def coalesce(self) -> None:
        self.weight.add_(self.virtual_weight.repeat(self.NUM_BUCKETS, 1))
        self.zero_virtual_weights()

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.virtual_weight.zero_()

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize virtual weights to zero."""
        self.zero_virtual_weights()

    def clip_weights(self, quantization) -> None:
        min_weight, max_weight = quantization.get_ft_weight_bounds(
            self.EXPORT_WEIGHT_DTYPE
        )
        p_view = self.weight.data.view(self.NUM_BUCKETS, self.NUM_PLANES, -1)
        v_view = self.virtual_weight.data.view(1, self.NUM_PLANES, -1)

        p_view.add_(v_view)
        p_view.clamp_(min_weight, max_weight)
        p_view.sub_(v_view)

    @torch.no_grad()
    def get_export_weights(self) -> torch.Tensor:
        """Return the coalesced weight; the export layout equals the training layout."""
        return self.merged_weight().clone()

    @torch.no_grad()
    def load_export_weights(self, export_weight: torch.Tensor) -> None:
        self.weight.data.copy_(export_weight)
        self.zero_virtual_weights()
