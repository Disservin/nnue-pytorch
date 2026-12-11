"""Report how sparse a net's feature-transformer output is, as the engine sees it.

For each position the engine feeds L1 uint8 values (two perspectives of L1/2) to its first
dense layer, which skips every all-zero 4-byte chunk. This script reports, over positions of a
binpack (loaded with ftperm.py's skipping/filtering):

  nnz_byte_frac   fraction of nonzero output bytes (independent of the neuron order)
  nnz_chunk_frac  fraction of nonzero 4-byte chunks in the neuron order stored in the .nnue

A net exported with serialize.py --ft_optimize is already permuted (ftperm), so its chunk
fraction is the post-permutation figure; a raw export (or a checkpoint) gives the
pre-permutation one. The bytes are the engine's: floor(clamp(a) * clamp(a') / 512).

python ft_density.py --net nn.nnue --data data.binpack --features=Full_Threats+PP_3Wide+K32H3^ \
    --l1 1024 --count 100000 --device cpu
"""

from dataclasses import dataclass, field
from typing import Literal

import torch
import tyro
from tyro.conf import OmitArgPrefixes

import data_loader
import model as M
from ftperm import eval_ft, make_sparse_batch_provider, read_model, resolve_device
from model.ft_sparsity import ENGINE_NNZ_CHUNK, engine_ft_bytes


@dataclass
class FtDensityConfig:
    net: str
    """path to a .nnue net"""
    data: str
    """path to a .binpack dataset"""
    count: int = 100_000
    """number of positions (rounded up to a multiple of 1024)"""
    device: int | Literal["cpu", "mps"] = "cpu"
    """device: an integer CUDA index, "cpu" or "mps\""""
    loader_num_workers: int = 4
    loader_config: OmitArgPrefixes[data_loader.DataloaderSkipConfig] = field(
        default_factory=data_loader.DataloaderSkipConfig
    )
    feature_config: OmitArgPrefixes[M.FeatureConfig] = field(
        default_factory=M.FeatureConfig
    )
    model_config: OmitArgPrefixes[M.ModelConfig] = field(default_factory=M.ModelConfig)


@torch.no_grad()
def measure(model: M.NNUEModel, batches, count: int, device: str) -> dict[str, float]:
    """Exact counts over at least `count` positions drawn from `batches`."""
    positions = nz_bytes = nz_chunks = 0
    hist = torch.zeros(128, dtype=torch.int64)
    width = 0
    for batch in batches:
        l0_ = eval_ft(model, batch, device)
        k = engine_ft_bytes(l0_, model.quantization)
        n, width = k.shape
        nz = k > 0
        positions += n
        nz_bytes += int(nz.sum())
        nz_chunks += int(nz.view(n, -1, ENGINE_NNZ_CHUNK).any(-1).sum())
        hist += torch.bincount(k.long().clamp(0, 127).flatten().cpu(), minlength=128)
        if positions >= count:
            break
    return {
        "positions": positions,
        "l1": width,
        "nnz_byte_frac": nz_bytes / (positions * width),
        "nnz_chunk_frac": nz_chunks / (positions * width // ENGINE_NNZ_CHUNK),
        "mean_byte": float((hist * torch.arange(128)).sum()) / (positions * width),
        "frac_byte_1": float(hist[1]) / (positions * width),
    }


def main() -> None:
    cfg = tyro.cli(FtDensityConfig)
    features = cfg.feature_config.features
    model = read_model(cfg.net, features, cfg.model_config)
    model.eval()
    device = resolve_device(True, cfg.device)
    model.to(device)
    provider = make_sparse_batch_provider(
        cfg.data,
        1024,
        model.input_feature_name,
        loader_num_workers=cfg.loader_num_workers,
        loader_config=cfg.loader_config,
    )

    def batches():
        while True:
            yield next(provider)

    stats = measure(model, batches(), cfg.count, device)
    print(f"net {cfg.net}")
    for key, value in stats.items():
        print(f"{key} {value:.6f}" if isinstance(value, float) else f"{key} {value}")


if __name__ == "__main__":
    main()
