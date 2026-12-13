"""Feature-transformer output sparsity: the engine's view of the FT output and a training-only
penalty that pushes it toward zero (--ft-sparsity-ratio).

The engine (Stockfish nnue_feature_transformer.h, transform_perspective) writes one uint8 per
FT output neuron j of each perspective:

    byte = (clamp(A[j], 0, 255) * clamp(A[j + L1/2], 0, 255)) >> 9

where A is the int16 accumulator (FT weights and bias scaled by 256). The first dense layer
(AffineTransformSparseInput) then skips every 4-byte chunk of those L1 bytes that is all zero.

The trainer's l0_ (NNUEModel.forward_ft, the input of the first dense layer) is, with fake
quantization on, exactly ``byte / 128 * l0_correction_factor``: the clamps match (A / 256 in
[0, 255/256]), the product of the two clamped halves is A*A' / 65536, and the activation fake
quantizer computes ``floor(p * 128 + eps) / 128`` = ``floor(A*A' / 512) / 128``. With exact
quantized weights the accumulator sum is exact in fp32, so the bytes below are the engine's.
Without fake quantization (warmup, or disabled) the same formula is applied to the float
product, which is the engine's rounding applied to unquantized weights (an approximation).
"""

import torch
from torch import Tensor

from .quantize import FAKE_QUANTIZE_EPS, QuantizationManager

# AffineTransformSparseInput's find_nnz granularity (one int32 per chunk).
ENGINE_NNZ_CHUNK = 4

# Lower bound of the penalty in the scale-free normalisation (see combine_ft_sparsity):
# a mean engine byte of 1. The current master net (nn-6abd563d6cfa) has a mean byte of ~2.9
# (pen ~0.0225), so trained nets sit above it and the ratio semantics hold there.
FT_PENALTY_FLOOR = 1.0 / 128

FT_SPARSITY_METRICS = (
    "ft_nnz_byte_frac",
    "ft_nnz_chunk_frac",
    "ft_mean_act",
    "total_loss",
)


def engine_ft_bytes(l0_: Tensor, quantization: QuantizationManager) -> Tensor:
    """The uint8 values (as float, 0..127) the engine would feed the first dense layer for
    this FT output: undo the l0 correction factor and floor on the 1/128 grid like the
    activation fake quantizer (exact for fake-quantized l0_)."""
    scale = quantization.config.hidden_quantized_one / quantization.l0_correction_factor
    return torch.floor(l0_.detach().float() * scale + FAKE_QUANTIZE_EPS)


def ft_density(l0_: Tensor, quantization: QuantizationManager) -> tuple[Tensor, Tensor]:
    """(fraction of nonzero output bytes, fraction of nonzero 4-byte chunks) of an FT output
    batch of shape (N, L1), in the trainer's neuron order. Both perspectives' halves are
    contiguous L1/2-byte blocks in the engine buffer with L1/2 % 4 == 0, so chunking the L1
    row in groups of 4 is the engine's chunking. Caveat: serialize --ft_optimize (ftperm)
    permutes the neurons afterwards to gather zeros into chunks, so the engine's chunk density
    of the exported net is lower than this pre-permutation figure; the byte density is
    permutation-invariant."""
    nz = engine_ft_bytes(l0_, quantization) > 0
    n, width = nz.shape
    if width % ENGINE_NNZ_CHUNK != 0:
        raise ValueError(f"FT output width {width} is not a multiple of 4.")
    byte_frac = nz.float().mean()
    chunk_frac = nz.view(n, width // ENGINE_NNZ_CHUNK, ENGINE_NNZ_CHUNK).any(-1)
    return byte_frac, chunk_frac.float().mean()


def ft_sparsity_penalty(l0_: Tensor) -> Tensor:
    """Mean of the FT output (non-negative; = mean engine byte / 128 when fake-quantized):
    an L1 penalty on the exact quantity that decides the engine's zero bytes. Its gradient
    reaches the two clamped halves a, a' of each product as a' and a, so it vanishes when
    either half is clamped at 0 (the byte is then structurally zero) and needs no second FT
    pass (the fused CUDA kernel returns only the product)."""
    return l0_.float().mean()


# Added inside the square root of each chunk's norm so the gradient of an all-zero chunk is 0
# (x / sqrt(0 + eps) * 0) instead of NaN. Adds at most sqrt(eps) / 2 = 5e-7 to the penalty,
# negligible against FT_PENALTY_FLOOR (7.8e-3).
FT_CHUNK_NORM_EPS = 1e-12

FT_SPARSITY_MODES = ("byte", "chunk")


def ft_chunk_sparsity_penalty(l0_: Tensor) -> Tensor:
    """Group-lasso form of ft_sparsity_penalty over the engine's 4-byte chunks (--ft-sparsity-mode
    chunk): the mean over chunks of each chunk's L2 norm, divided by 2 (= sqrt(4)), so that a
    chunk of four equal values v scores v, the same as the byte penalty (their mean).

    In general m <= pen <= 2m, where m is the byte penalty (the L2 norm of 4 non-negative
    values lies between their sum / 2 and their sum, and m is the mean over chunks of sum / 4),
    so the 1/128 floor and the ratio keep their meaning.
    The engine only gains when a whole chunk is zero. Under the byte penalty every nonzero byte
    is pushed equally; here a byte is pushed by x_i / ||chunk||, so a lone nonzero byte in an
    otherwise zero chunk is pushed twice as hard as a byte in a chunk of four equal values, and
    small bytes in a busy chunk are pushed less. The pressure goes where it can empty chunks.

    Chunks are 4 consecutive l0_ columns. Each perspective's L1/2 products are contiguous with
    L1/2 % 4 == 0, so these are the engine's chunks in the trainer's neuron order. ftperm
    (serialize --ft_optimize) starts from that order and only applies swaps that increase
    the number of zero chunks, so the export keeps at least the trained chunk sparsity."""
    x = l0_.float()
    n, width = x.shape
    if width % ENGINE_NNZ_CHUNK != 0:
        raise ValueError(f"FT output width {width} is not a multiple of 4.")
    sq = x.reshape(n, width // ENGINE_NNZ_CHUNK, ENGINE_NNZ_CHUNK).square().sum(-1)
    # The L2 norm of 4 equal values v is 2v, so / 2 makes such a chunk score v.
    return torch.sqrt(sq + FT_CHUNK_NORM_EPS).mean() / 2


def combine_ft_sparsity(main_loss: Tensor, penalty: Tensor, ratio: float) -> Tensor:
    """main + ratio * pen * (main / max(pen, FT_PENALTY_FLOOR)), scale terms detached.

    Above the floor the term's value is ratio * main and its gradient the penalty gradient
    times ratio * main / pen (scale-free, like --policy-aux-ratio). The floor matters: the
    gradient of a scale-free term is ratio * main * d(log pen), which explodes for a nearly
    silent FT output. At the default init the quantized FT output is ~all zero (pen ~ 1e-6),
    and without the floor a CPU test run at ratio 0.1 drove every byte to zero for good.
    Below the floor the term is a plain L1 penalty with the coefficient capped at
    ratio * main / floor (its value then is < ratio * main); an all-zero output adds 0."""
    scale = main_loss.detach() / penalty.detach().clamp(min=FT_PENALTY_FLOOR)
    return main_loss + ratio * penalty * scale
