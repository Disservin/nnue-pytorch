"""King_Safety feature indices: a python-chess reference against the C++ data loader."""

import chess
import pytest

from data_loader import stream
from model.modules.features import KingSafety, get_feature_cls

_FENS = [
    chess.STARTING_FEN,
    # Rook defends the zone of a king on e1, and of a king on c1 (mirrored)
    "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/2K4R w - - 0 1",
    # Attack on a castled king: knight, bishop, queen and rook
    "r4rk1/pp3ppp/2n5/6N1/8/3B4/PPP2PPP/3QR1K1 w - - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R b KQ - 0 9",
    # Kings on edges and corners, queens next to the kings
    "k7/1Q6/8/8/8/8/6q1/7K w - - 0 1",
    "7k/8/8/8/8/8/8/K7 b - - 0 1",
    "3k4/8/3K4/8/8/8/8/8 w - - 0 1",
    # Pawn storm, both colors
    "6k1/5p1p/5PpP/8/8/1pP5/P1p5/1K6 b - - 0 1",
]

# Feature indices worked out by hand, per perspective, for the second and third FEN.
_HAND = {
    1: {True: [224, 288], False: [992, 1056]},
    2: {True: [224, 288], False: [992, 1056]},
}

_PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]


def _attacked_by(board: chess.Board, color: bool, piece_type: int, sq: int) -> bool:
    return any(sq in board.attacks(s) for s in board.pieces(piece_type, color))


def reference_indices(board: chess.Board, perspective: bool) -> list[int]:
    out = []
    for king in (chess.WHITE, chess.BLACK):
        ksq = board.king(king)
        kf, kr = chess.square_file(ksq), chess.square_rank(ksq)
        fwd = 1 if king == chess.WHITE else -1
        mirror = kf < 4
        king_id = int(king != perspective)
        for dy in range(-1, 3):
            for dx in range(-1, 2):
                f, r = kf + dx, kr + dy * fwd
                if not (0 <= f < 8 and 0 <= r < 8):
                    continue
                sq = chess.square(f, r)
                state = 0
                for i, pt in enumerate(_PIECES):
                    if _attacked_by(board, not king, pt, sq):
                        state |= 1 << i
                if any(_attacked_by(board, king, pt, sq) for pt in _PIECES):
                    state |= 1 << 5
                if state:
                    slot = (dy + 1) * 3 + ((1 - dx) if mirror else (dx + 1))
                    out.append(
                        (king_id * KingSafety.NUM_SLOTS + slot) * KingSafety.NUM_STATES
                        + state
                    )
    return sorted(out)


def _loader_indices(features: str, fens: list[str]):
    n = len(fens)
    batch = stream.get_sparse_batch_from_fens(
        features, fens, [0] * n, [1] * n, [0] * n
    )
    try:
        native = batch.contents
        _, _, white, black, *_ = native.get_tensors("cpu")
        rows = []
        for i in range(n):
            w = sorted(int(x) for x in white[i] if x >= 0)
            b = sorted(int(x) for x in black[i] if x >= 0)
            rows.append((w, b))
        return rows, native.num_inputs
    finally:
        stream.destroy_sparse_batch(batch)


def test_sizes():
    assert KingSafety.NUM_INPUTS == 1536
    assert KingSafety.MAX_ACTIVE_FEATURES == 24
    assert KingSafety.HASH == 0x6B5A4E17
    assert get_feature_cls("Full_Threats+PP_3Wide+King_Safety+K32H3^")[2] is KingSafety


@pytest.mark.parametrize("idx", range(len(_FENS)))
def test_reference_matches_loader(idx):
    fen = _FENS[idx]
    board = chess.Board(fen)
    rows, _ = _loader_indices("King_Safety", [fen])
    white, black = rows[0]
    assert white == reference_indices(board, chess.WHITE)
    assert black == reference_indices(board, chess.BLACK)
    if idx in _HAND:
        assert white == _HAND[idx][True]
        assert black == _HAND[idx][False]


def test_perspective_symmetry():
    # The block depends on the perspective only through own/enemy king, so a color-flipped
    # position gives the same features with perspectives swapped.
    for fen in _FENS:
        board = chess.Board(fen)
        flipped = board.mirror()
        assert reference_indices(board, chess.WHITE) == reference_indices(
            flipped, chess.BLACK
        )


def test_composed_offsets():
    base = "Full_Threats+PP_3Wide+K32H3"
    full = "Full_Threats+PP_3Wide+King_Safety+K32H3"
    rows_base, n_base = _loader_indices(base, _FENS)
    rows_full, n_full = _loader_indices(full, _FENS)
    rows_ks, n_ks = _loader_indices("King_Safety", _FENS)
    assert n_full == n_base + n_ks == n_base + 1536
    offset = 59808 + 4560
    for (bw, bb), (fw, fb), (kw, kb) in zip(rows_base, rows_full, rows_ks):
        for b, f, k in ((bw, fw, kw), (bb, fb, kb)):
            lo = [x for x in b if x < offset]
            hi = [x + 1536 for x in b if x >= offset]
            ks = [x - offset for x in f if offset <= x < offset + 1536]
            assert sorted(f) == sorted(lo + [x + offset for x in k] + hi)
            assert sorted(ks) == k


def test_serialization_roundtrip_with_king_safety():
    import io

    import torch

    from cross_check_eval import init_random_weights
    from model.config import ModelConfig
    from model.model import NNUEModel
    from model.utils.serialize import NNUEReader, NNUEWriter

    features = "Full_Threats+PP_3Wide+King_Safety+K32H3^"
    torch.manual_seed(0)
    config = ModelConfig(L1=512, L2=32, L3=32)
    model = NNUEModel(feature_name=features, config=config)
    init_random_weights(model)
    bytes1 = bytes(NNUEWriter(model, description="ks", verbose=False).buf)
    reader = NNUEReader(io.BytesIO(bytes1), features, config)
    bytes2 = bytes(NNUEWriter(reader.model, description=reader.description, verbose=False).buf)
    assert bytes1 == bytes2
    ks = reader.model.input.features[2]
    assert isinstance(ks, KingSafety)
    assert ks.weight.shape == (1536, 512)
