"""The training-only FT output sparsity penalty (--ft-sparsity-ratio): upstream-identical at
ratio 0, the scale-free weighting, and the engine-rounded density metrics."""

import pytest
import torch

from data_loader import stream
from model.config import NNUEConfig
from model.ft_sparsity import (
    FT_PENALTY_FLOOR,
    combine_ft_sparsity,
    engine_ft_bytes,
    ft_chunk_sparsity_penalty,
    ft_density,
    ft_sparsity_penalty,
)
from model.nnue import NNUE
from model.quantize import QuantizationConfig, QuantizationManager
from model.utils.serialize import NNUEWriter

_FEATURES = "Full_Threats+PP_3Wide+K32H3"
_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "8/5k2/8/3K4/8/8/5P2/8 b - - 0 1",
    "r3k2r/pp3ppp/2n1b3/3q4/3P4/2N2N2/PP3PPP/R2QR1K1 b kq - 0 12",
] * 4


def _batch():
    n = len(_FENS)
    batch = stream.get_sparse_batch_from_fens(
        _FEATURES, _FENS, [30, -50, 200, 0] * 4, [10] * n, [1, 0, -1, 0] * 4
    )
    assert batch
    try:
        return batch.contents.get_tensors("cpu")
    finally:
        stream.destroy_sparse_batch(batch)


def _config(ratio: float, mode: str = "byte") -> NNUEConfig:
    config = NNUEConfig()
    config.model_config.L1 = 64
    config.loss_params.ft_sparsity_ratio = ratio
    config.loss_params.ft_sparsity_mode = mode
    return config


def _spread_ft(nnue: NNUE) -> None:
    """Weights whose quantized FT output mixes zero and nonzero bytes (the default init is
    almost all zero after quantization)."""
    torch.manual_seed(7)
    with torch.no_grad():
        for f in nnue.model.input.features:
            f.weight.normal_(0.0, 0.08)
        nnue.model.input.bias.uniform_(0.0, 0.6)


def _pair(ratio: float) -> tuple[NNUE, NNUE]:
    torch.manual_seed(0)
    plain = NNUE(_config(0.0), max_epoch=1, num_batches_per_epoch=1)
    _spread_ft(plain)
    other = NNUE(_config(ratio), max_epoch=1, num_batches_per_epoch=1)
    other.load_state_dict(plain.state_dict())
    for n in (plain, other):
        n.configure_optimizers()
        n.train()
    return plain, other


def _upstream_loss(nnue: NNUE, batch, step: int):
    """compute_loss as at upstream 4582ecc."""
    us, them, wi, bi, _o, _s, ls = batch
    scorenet = nnue.model(us, them, wi, bi, ls, True, True)
    return nnue.compute_loss_with_scorenet(scorenet, batch, step)


def test_ratio_zero_is_upstream():
    batch = _batch()
    plain, ref = _pair(0.0)
    assert plain.forward_kwargs() == {}
    # No parameter, buffer or checkpoint key is added.
    assert not any("ft_sparsity" in k for k in plain.state_dict())

    # (seeded: the lambda jitter draws random numbers)
    torch.manual_seed(1)
    out = plain.train_step(batch, 0, 0)
    out["loss"].backward()
    torch.manual_seed(1)
    expected = _upstream_loss(ref, batch, 0)
    expected.backward()
    assert torch.equal(out["loss"], expected)
    for (name, p), q in zip(plain.named_parameters(), ref.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.equal(p.grad, q.grad), name
    # Train metrics are not computed at ratio 0; validation ones are (separate no-grad pass).
    assert plain.compute_ft_sparsity_metrics("train") == {}
    plain.eval()
    ref.eval()
    torch.manual_seed(2)
    val = plain.val_step(batch, 0, 0)["val_loss"]
    torch.manual_seed(2)
    with torch.no_grad():
        assert torch.equal(val, _upstream_loss(ref, batch, 0))
    metrics = plain.compute_ft_sparsity_metrics("val")
    assert set(metrics) == {
        "val_ft_nnz_byte_frac_epoch",
        "val_ft_nnz_chunk_frac_epoch",
        "val_ft_mean_act_epoch",
    }
    assert 0.0 < metrics["val_ft_nnz_byte_frac_epoch"] < 1.0

    with pytest.raises(ValueError):
        NNUE(_config(-0.1))


def test_ratio_positive_reports_main_loss():
    batch = _batch()
    plain, nnue = _pair(0.1)
    assert nnue.forward_kwargs() == {"return_ft": True}
    torch.manual_seed(1)
    out_plain = plain.train_step(batch, 0, 0)
    torch.manual_seed(1)
    out = nnue.train_step(batch, 0, 0)
    assert torch.equal(out["train_loss"], out_plain["train_loss"])
    torch.testing.assert_close(out["loss"].detach(), out["train_loss"] * 1.1)
    out["loss"].backward()
    out_plain["loss"].backward()
    # The penalty reaches the feature transformer.
    g = nnue.model.input.bias.grad
    assert not torch.equal(g, plain.model.input.bias.grad)
    metrics = nnue.compute_ft_sparsity_metrics("train")
    assert set(metrics) == {
        "train_ft_nnz_byte_frac_epoch",
        "train_ft_nnz_chunk_frac_epoch",
        "train_ft_mean_act_epoch",
        "train_total_loss_epoch",
    }
    # Exports are byte-identical to a model trained without the option.
    a = bytes(NNUEWriter(plain.model, description="t", verbose=False).buf)
    b = bytes(NNUEWriter(nnue.model, description="t", verbose=False).buf)
    assert a == b


def test_penalty_lowers_ft_output():
    batch = _batch()
    _, nnue = _pair(0.1)
    us, them, wi, bi, *_ = batch
    with torch.no_grad():
        before = nnue.model.forward_ft(us, them, wi, bi, False, False).mean()
    pen = ft_sparsity_penalty(nnue.model.forward_ft(us, them, wi, bi, False, False))
    pen.backward()
    with torch.no_grad():
        for p in nnue.model.parameters():
            if p.grad is not None:
                p -= 0.5 * p.grad
        after = nnue.model.forward_ft(us, them, wi, bi, False, False).mean()
    assert after < before


def test_weighting_is_scale_free():
    main = torch.tensor(0.004, requires_grad=True)
    pen = torch.tensor(0.05, requires_grad=True)
    total = combine_ft_sparsity(main, pen, 0.1)
    torch.testing.assert_close(total, torch.tensor(0.004 * 1.1))
    total.backward()
    torch.testing.assert_close(main.grad, torch.tensor(1.0))
    torch.testing.assert_close(pen.grad, torch.tensor(0.1 * 0.004 / 0.05))

    # Below the floor (a near-silent FT output, as at init) the coefficient is capped.
    tiny = torch.tensor(1e-6, requires_grad=True)
    total = combine_ft_sparsity(torch.tensor(0.004), tiny, 0.1)
    total.backward()
    torch.testing.assert_close(tiny.grad, torch.tensor(0.1 * 0.004 / FT_PENALTY_FLOOR))
    assert total.item() < 0.004 * 1.1

    # An all-zero FT output adds nothing; its coefficient stays finite (capped).
    zero = torch.tensor(0.0, requires_grad=True)
    main = torch.tensor(0.004, requires_grad=True)
    total = combine_ft_sparsity(main, zero, 0.1)
    total.backward()
    assert total.item() == pytest.approx(0.004)
    assert main.grad.item() == 1.0
    assert zero.grad.item() == pytest.approx(0.1 * 0.004 / FT_PENALTY_FLOOR)


def test_engine_bytes_match_integer_transform():
    """The trainer's fake-quantized l0_ decodes to the engine's
    (clamp(A, 0, 255) * clamp(A', 0, 255)) >> 9 for integer accumulators A, A'."""
    q = QuantizationManager(QuantizationConfig())
    g = torch.Generator().manual_seed(3)
    acc = torch.randint(-400, 600, (512, 2, 64), generator=g)
    # Accumulators as the trainer holds them: A / 256, clamped like double_feature_transform.
    a = (acc[:, 0].float() / 256).clamp(0.0, q.max_ft_activation)
    b = (acc[:, 1].float() / 256).clamp(0.0, q.max_ft_activation)
    l0_ = q.fake_quantize_ft_act_and_correct(a * b)
    expected = (acc[:, 0].clamp(0, 255) * acc[:, 1].clamp(0, 255)) // 512
    assert torch.equal(engine_ft_bytes(l0_, q), expected.float())
    # Unquantized activations give the same bytes (same floor on the 1/128 grid).
    assert torch.equal(engine_ft_bytes(a * b, q), expected.float())
    # Edge: 511 -> 0, 512 -> 1 (e.g. 16 * 32 = 512).
    edge_a = torch.tensor([[16.0, 16.0, 255.0, 0.0]]) / 256
    edge_b = torch.tensor([[31.0, 32.0, 255.0, 255.0]]) / 256
    k = engine_ft_bytes(q.fake_quantize_ft_act_and_correct(edge_a * edge_b), q)
    assert k.tolist() == [[0.0, 1.0, 127.0, 0.0]]


def test_density_on_hand_made_tensor():
    q = QuantizationManager(QuantizationConfig())
    # Two positions, L1 = 16 (four 4-byte chunks), values given as engine bytes.
    k = torch.tensor(
        [
            [0, 0, 0, 0, 0, 3, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 127],
        ],
        dtype=torch.float32,
    )
    byte_frac, chunk_frac = ft_density(k / 128 * q.l0_correction_factor, q)
    assert byte_frac.item() == pytest.approx(6 / 32)
    assert chunk_frac.item() == pytest.approx(3 / 8)
    # The penalty value is the mean engine byte / 128.
    assert ft_sparsity_penalty(k / 128).item() == pytest.approx(k.mean().item() / 128)


def test_chunk_penalty_values():
    # One position, four chunks: empty, one lone byte, four equal bytes, mixed.
    x = torch.tensor([[0, 0, 0, 0, 8, 0, 0, 0, 2, 2, 2, 2, 3, 4, 0, 0]], dtype=torch.float32)
    norms = torch.tensor([0.0, 8.0, 4.0, 5.0])
    assert ft_chunk_sparsity_penalty(x).item() == pytest.approx(norms.mean().item() / 2, abs=1e-5)
    # Four equal values: chunk penalty == byte penalty.
    same = torch.full((3, 8), 0.25)
    assert ft_chunk_sparsity_penalty(same).item() == pytest.approx(
        ft_sparsity_penalty(same).item(), rel=1e-5
    )
    # m <= pen <= 2m on random non-negative input.
    r = torch.rand(64, 32) * (torch.rand(64, 32) < 0.3)
    m = ft_sparsity_penalty(r).item()
    assert m <= ft_chunk_sparsity_penalty(r).item() + 1e-6 <= 2 * m + 2e-6
    with pytest.raises(ValueError):
        ft_chunk_sparsity_penalty(torch.zeros(2, 6))


def test_chunk_penalty_gradient_targets_sparse_chunks():
    x = torch.tensor([[0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.float32)
    x.requires_grad_(True)
    ft_chunk_sparsity_penalty(x).backward()
    g = x.grad[0]
    # An all-zero chunk gets no gradient (finite, not NaN).
    assert torch.equal(g[:4], torch.zeros(4))
    # A lone byte is pushed twice as hard as a byte in a full chunk of equal values.
    assert g[4].item() == pytest.approx(2 * g[8].item(), rel=1e-5)
    assert g[5].item() == 0.0


def test_chunk_mode_trains_and_reports_main_loss():
    batch = _batch()
    torch.manual_seed(0)
    plain = NNUE(_config(0.0), max_epoch=1, num_batches_per_epoch=1)
    _spread_ft(plain)
    byte = NNUE(_config(0.1, "byte"), max_epoch=1, num_batches_per_epoch=1)
    chunk = NNUE(_config(0.1, "chunk"), max_epoch=1, num_batches_per_epoch=1)
    for n in (byte, chunk):
        n.load_state_dict(plain.state_dict())
        n.configure_optimizers()
        n.train()
    torch.manual_seed(1)
    out_b = byte.train_step(batch, 0, 0)
    torch.manual_seed(1)
    out_c = chunk.train_step(batch, 0, 0)
    # Same main loss; the scale-free total is 1.1 x main in both modes.
    assert torch.equal(out_b["train_loss"], out_c["train_loss"])
    torch.testing.assert_close(out_c["loss"].detach(), out_c["train_loss"] * 1.1)
    out_b["loss"].backward()
    out_c["loss"].backward()
    # The two penalties push the FT differently.
    assert not torch.equal(byte.model.input.bias.grad, chunk.model.input.bias.grad)
    # Metrics stay the byte-based ones in both modes.
    assert set(chunk.compute_ft_sparsity_metrics("train")) == {
        "train_ft_nnz_byte_frac_epoch",
        "train_ft_nnz_chunk_frac_epoch",
        "train_ft_mean_act_epoch",
        "train_total_loss_epoch",
    }
    with pytest.raises(ValueError):
        NNUE(_config(0.1, "word"))
