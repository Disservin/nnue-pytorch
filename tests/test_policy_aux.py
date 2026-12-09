"""The training-only policy auxiliary head (--policy-aux-ratio): move squares from the loader,
no head at ratio 0, the scale-free loss weighting, and an export that ignores the head."""

import copy

import pytest
import torch

from cross_check_eval import init_random_weights
from data_loader import stream
from model.config import NNUEConfig
from model.nnue import NNUE, calculate_policy_aux, combine_policy_aux
from model.utils.serialize import NNUEWriter

_FEATURES = "Full_Threats+PP_3Wide+K32H3"

# Positions with a single legal move, so get_sparse_batch_from_fens (which stores some legal
# move) stores a known one. Expected (from, to) in the side to move's feature frame: ranks
# mirrored for black to move, files mirrored when that side's king is on files a-d.
_ORIENTATION_CASES = [
    # white to move, king on h1 (no mirroring): Kh1xg2
    ("7k/8/8/8/8/8/6q1/7K w - - 0 1", (7, 14)),
    # black to move, king on h8 (ranks mirrored): Kh8xg7 -> h1, g2
    ("7k/6Q1/8/8/8/8/8/7K b - - 0 1", (7, 14)),
    # black to move, king on a8 (ranks and files mirrored): Ka8xb7 -> h1, g2
    ("k7/1Q6/8/8/8/8/8/K7 b - - 0 1", (7, 14)),
    # white to move, king on a8 (files mirrored): Ka8-a7 -> h8, h7
    ("K7/8/8/8/8/8/1q6/k7 w - - 0 1", (63, 55)),
    # white to move, king on e1 (no mirroring): Ke1xd2
    ("4k3/8/8/8/8/8/3q4/4K3 w - - 0 1", (4, 11)),
]


def _fen_tensors(fens):
    n = len(fens)
    batch = stream.get_sparse_batch_from_fens(
        _FEATURES, fens, [0] * n, [10] * n, [0] * n
    )
    assert batch
    try:
        return batch.contents.get_tensors("cpu")
    finally:
        stream.destroy_sparse_batch(batch)


def _config(ratio: float) -> NNUEConfig:
    config = NNUEConfig()
    config.model_config.L1 = 64
    config.loss_params.policy_aux_ratio = ratio
    return config


def test_move_squares_are_side_to_move_relative():
    fens = [fen for fen, _ in _ORIENTATION_CASES]
    tensors = _fen_tensors(fens)
    assert len(tensors) == 9
    move_from, move_to = tensors[7], tensors[8]
    assert move_from.dtype == torch.int64 and move_to.dtype == torch.int64
    got = list(zip(move_from.tolist(), move_to.tolist()))
    assert got == [expected for _, expected in _ORIENTATION_CASES]
    # Unchanged leading fields: us is 1 for white to move.
    assert tensors[0].view(-1).tolist() == [1.0, 0.0, 0.0, 1.0, 1.0]


def test_head_absent_at_ratio_zero():
    torch.manual_seed(0)
    plain = NNUE(_config(0.0))
    assert plain.model.policy_head is None
    assert not plain.has_policy_head
    assert plain.forward_kwargs() == {}
    assert not any("policy" in k for k in plain.state_dict())

    torch.manual_seed(0)
    with_head = NNUE(_config(0.2))
    assert with_head.has_policy_head
    # The head is built last: every other parameter has the same initialization.
    head_state = with_head.state_dict()
    for k, v in plain.state_dict().items():
        if torch.is_tensor(v):
            assert torch.equal(v, head_state[k]), k
    extra = set(head_state) - set(plain.state_dict())
    assert extra and all(k.startswith("model.policy_head.") for k in extra)

    with pytest.raises(ValueError):
        NNUE(_config(-0.1))


def test_loss_weighting_is_scale_free():
    main = torch.tensor(0.004, requires_grad=True)
    aux = torch.tensor(8.0, requires_grad=True)
    total = combine_policy_aux(main, aux, 0.2)
    torch.testing.assert_close(total, torch.tensor(0.004 * 1.2))
    total.backward()
    torch.testing.assert_close(main.grad, torch.tensor(1.0))
    torch.testing.assert_close(aux.grad, torch.tensor(0.2 * 0.004 / 8.0))

    # A zero aux must not produce inf/NaN.
    zero = torch.tensor(0.0, requires_grad=True)
    total = combine_policy_aux(torch.tensor(0.004), zero, 0.2)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(zero.grad)


def test_policy_ce_ignores_missing_moves():
    logits = torch.zeros(3, 64)
    logits[0, 5] = 10.0
    move_from = torch.tensor([5, -1, 7])
    move_to = torch.tensor([5, -1, 7])
    aux, acc_from, acc_to = calculate_policy_aux(logits, logits, move_from, move_to)
    ce = torch.nn.functional.cross_entropy(logits[[0, 2]], move_from[[0, 2]])
    torch.testing.assert_close(aux, 2 * ce)
    torch.testing.assert_close(acc_from, torch.tensor(0.5))
    torch.testing.assert_close(acc_to, torch.tensor(0.5))

    none = torch.full((3,), -1)
    aux, acc_from, _ = calculate_policy_aux(logits, logits, none, none)
    assert aux.item() == 0.0 and acc_from.item() == 0.0


def test_train_step_reports_main_loss_and_trains_head():
    fens = [fen for fen, _ in _ORIENTATION_CASES] * 4
    batch = _fen_tensors(fens)

    torch.manual_seed(0)
    plain = NNUE(_config(0.0), max_epoch=1, num_batches_per_epoch=1)
    # Spread weights: at the default init the quantized FT output is still all zero.
    init_random_weights(plain.model)
    nnue = NNUE(_config(0.2), max_epoch=1, num_batches_per_epoch=1)
    nnue.load_state_dict(plain.state_dict())
    plain.configure_optimizers()
    nnue.configure_optimizers()
    head_params = set(map(id, nnue.model.policy_head.parameters()))
    groups = nnue.optimizer_wrapper.optimizer.param_groups
    assert any(
        {id(p) for p in g["params"]} == head_params and g["weight_decay"] == 0.0
        for g in groups
    )
    plain.train()
    nnue.train()

    out_plain = plain.train_step(batch, 0, 0)
    out = nnue.train_step(batch, 0, 0)
    # The reported loss is the main loss, identical to a run without the head.
    assert torch.equal(out["train_loss"], out_plain["train_loss"])
    torch.testing.assert_close(
        out["loss"].detach(),
        out["train_loss"] * (1 + nnue.policy_aux_ratio),
    )
    out["loss"].backward()
    assert nnue.model.policy_head.from_linear.weight.grad.abs().sum() > 0
    assert nnue.model.policy_head.to_linear.weight.grad.abs().sum() > 0

    metrics = nnue.compute_policy_metrics("train")
    assert set(metrics) == {
        "train_policy_ce_epoch",
        "train_policy_from_acc_epoch",
        "train_policy_to_acc_epoch",
        "train_total_loss_epoch",
    }
    assert plain.compute_policy_metrics("train") == {}


def test_export_ignores_head():
    torch.manual_seed(1)
    plain = NNUE(_config(0.0))
    init_random_weights(plain.model)
    expected = bytes(NNUEWriter(plain.model, description="t", verbose=False).buf)

    # A model with the head, starting from weights without one (fresh head).
    with_head = NNUE(_config(0.2))
    with_head.load_state_dict(plain.state_dict())
    assert with_head.has_policy_head
    with torch.no_grad():
        for p in with_head.model.policy_head.parameters():
            p.uniform_(-1.0, 1.0)
    got = bytes(NNUEWriter(with_head.model, description="t", verbose=False).buf)
    assert got == expected

    # Weights trained with the head load into a model without it (serialize.py, ftperm).
    stripped = NNUE(_config(0.0))
    stripped.load_state_dict(copy.deepcopy(with_head.state_dict()))
    assert not stripped.has_policy_head
    got = bytes(NNUEWriter(stripped.model, description="t", verbose=False).buf)
    assert got == expected

    # Dropping the head in place gives the same bytes too.
    with_head.model.set_policy_head(False)
    got = bytes(NNUEWriter(with_head.model, description="t", verbose=False).buf)
    assert got == expected
