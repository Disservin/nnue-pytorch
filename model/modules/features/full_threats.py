import torch
from torch import nn

from .input_feature import InputFeature


def _build_full_threats_maps():
    """Precompute exact factor group maps for all 59,808 FullThreats rows.
    Structurally impossible/deduplicated rows map to -1."""
    numvalidtargets = [4, 10, 8, 8, 10, 0]
    map_tbl = [
        [-1, 0, -1, 1, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [-1, -1, -1, -1, -1, -1],
    ]

    def pseudo_attacks(pt: int, sq: int) -> list[int]:
        f, r = sq & 7, sq >> 3
        res: list[int] = []
        if pt == 1:
            for df, dr in [
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ]:
                nf, nr = f + df, r + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    res.append(nr * 8 + nf)
        elif pt == 2:
            for df, dr in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                for k in range(1, 8):
                    nf, nr = f + df * k, r + dr * k
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        res.append(nr * 8 + nf)
        elif pt == 3:
            for df, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                for k in range(1, 8):
                    nf, nr = f + df * k, r + dr * k
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        res.append(nr * 8 + nf)
        elif pt == 4:
            res = pseudo_attacks(2, sq) + pseudo_attacks(3, sq)
        return sorted(res)

    def pawn_attacks(color: int, sq: int) -> list[int]:
        f, r = sq & 7, sq >> 3
        dr = 1 if color == 0 else -1
        res: list[int] = []
        for df in (-1, 1):
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                res.append(nr * 8 + nf)
        return sorted(res)

    n = FullThreats.NUM_INPUTS
    pair_ids: dict[tuple[int, int], int] = {}
    from_ids: dict[tuple[int, int, int], int] = {}
    to_ids: dict[tuple[int, int, int], int] = {}
    rel_ids: dict[tuple[int, int, int, int], int] = {}

    map_pair = [-1] * n
    map_from = [-1] * n
    map_to = [-1] * n
    map_rel = [-1] * n

    pieceoffset = 0
    for piece in range(10):
        c = piece // 5
        pt = piece % 5
        sq_offs = []
        so = 0
        for sq in range(64):
            sq_offs.append(so)
            if pt == 0:
                if 8 <= sq <= 55:
                    so += len(pawn_attacks(c, sq))
            else:
                so += len(pseudo_attacks(pt, sq))
        per_target = so
        for ac in (0, 1):
            for apt in range(5):
                slot = map_tbl[pt][apt]
                if slot < 0:
                    continue
                base = pieceoffset + (ac * (numvalidtargets[pt] // 2) + slot) * per_target
                attkd_piece = ac * 5 + apt
                enemy = c != ac
                for sq in range(64):
                    if pt == 0 and not (8 <= sq <= 55):
                        continue
                    atks = pawn_attacks(c, sq) if pt == 0 else pseudo_attacks(pt, sq)
                    for k, to in enumerate(atks):
                        idx = base + sq_offs[sq] + k
                        dead = pt == apt and (enemy or pt != 0) and sq < to
                        if dead:
                            continue
                        kp = (piece, attkd_piece)
                        kf = (piece, attkd_piece, sq)
                        kt = (piece, attkd_piece, to)
                        kr = (piece, attkd_piece, (to & 7) - (sq & 7), (to >> 3) - (sq >> 3))
                        map_pair[idx] = pair_ids.setdefault(kp, len(pair_ids))
                        map_from[idx] = from_ids.setdefault(kf, len(from_ids))
                        map_to[idx] = to_ids.setdefault(kt, len(to_ids))
                        map_rel[idx] = rel_ids.setdefault(kr, len(rel_ids))
        pieceoffset += numvalidtargets[pt] * per_target

    assert pieceoffset == n
    return (
        (torch.tensor(map_pair, dtype=torch.int32), len(pair_ids)),
        (torch.tensor(map_from, dtype=torch.int32), len(from_ids)),
        (torch.tensor(map_to, dtype=torch.int32), len(to_ids)),
        (torch.tensor(map_rel, dtype=torch.int32), len(rel_ids)),
    )


class FullThreats(InputFeature):
    HASH = 0x2C41EAEA
    FEATURE_NAME = "Full_Threats"
    INPUT_FEATURE_NAME = "Full_Threats"
    MAX_ACTIVE_FEATURES = 128

    NUM_INPUTS = 59808
    NUM_REAL_FEATURES = 59808
    EXPORT_WEIGHT_DTYPE = torch.int8

    def __init__(self, num_outputs: int, hier_factors: bool = False):
        super().__init__()

        self.num_outputs = num_outputs
        self.hier_factors = hier_factors
        self.weight = nn.Parameter(
            torch.empty(self.NUM_INPUTS, num_outputs, dtype=torch.float32)
        )
        if self.hier_factors:
            _, (mf, nf_), (mt, nt_), (mr, nr_) = _build_full_threats_maps()
            self.virtual_from_weight = nn.Parameter(
                torch.zeros(nf_, num_outputs, dtype=torch.float32)
            )
            self.virtual_to_weight = nn.Parameter(
                torch.zeros(nt_, num_outputs, dtype=torch.float32)
            )
            self.virtual_rel_weight = nn.Parameter(
                torch.zeros(nr_, num_outputs, dtype=torch.float32)
            )
            self.register_buffer("map_from", mf, persistent=False)
            self.register_buffer("map_to", mt, persistent=False)
            self.register_buffer("map_rel", mr, persistent=False)

        self.reset_parameters()

    def virtual_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not self.hier_factors:
            return []
        return [
            (self.virtual_from_weight, self.map_from),
            (self.virtual_to_weight, self.map_to),
            (self.virtual_rel_weight, self.map_rel),
        ]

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
        self.virtual_from_weight.zero_()
        self.virtual_to_weight.zero_()
        self.virtual_rel_weight.zero_()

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
