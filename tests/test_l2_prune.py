"""--l2-prune-on-resume: resuming a wide-L2 checkpoint into a narrower model."""

import pytest
import torch

from data_loader import stream
from model.config import NNUEConfig
from model.l2_prune import choose_kept, maybe_prune_l2
from model.nnue import NNUE

_FEATURES = "Full_Threats+PP_3Wide+K32H3"
_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "8/5k2/8/3K4/8/8/5P2/8 b - - 0 1",
    "r3k2r/pp3ppp/2n1b3/3q4/3P4/2N2N2/PP3PPP/R2QR1K1 b kq - 0 12",
] * 4

WIDE, NARROW = 16, 8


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


def _nnue(l2: int, prune: bool = False) -> NNUE:
    config = NNUEConfig()
    config.model_config.L1 = 64
    config.model_config.L2 = l2
    config.l2_prune_on_resume = prune
    config.optimizer_config.adamw_fused = False  # CPU test
    nnue = NNUE(config, max_epoch=1, num_batches_per_epoch=1)
    nnue.configure_optimizers()
    return nnue


def _dead(n: int) -> list[int]:
    """WIDE - NARROW neurons of the wide model to silence, none of them a skip neuron."""
    dead = [0] + list(range(1, n - 2, 2))
    assert len(dead) == n - NARROW and max(dead) < n - 2
    return dead


def _wide_with_dead_neurons() -> NNUE:
    torch.manual_seed(0)
    wide = _nnue(WIDE)
    ls = wide.model.layer_stacks
    dead = torch.tensor(_dead(WIDE))
    cols = torch.cat([dead, dead + WIDE])
    with torch.no_grad():
        for p in ls.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        w = ls.l1.linear.weight.view(ls.count, WIDE, -1)
        w[:, dead] = 0
        ls.l1.linear.bias.view(ls.count, WIDE)[:, dead] = 0
        ls.l1.factorized_linear.weight[dead] = 0
        ls.l1.factorized_linear.bias[dead] = 0
        for fw, fb in zip(ls.l1.group_factor_w, ls.l1.group_factor_b):
            fw.view(-1, WIDE, fw.shape[1])[:, dead] = 0
            fb.view(-1, WIDE)[:, dead] = 0
        for layer in (ls.l2, ls.output):
            layer.linear.weight[:, cols] = 0
            for fw in layer.group_factor_w:
                fw[:, cols] = 0
    return wide


def test_choose_kept_keeps_skip_neurons():
    scores = torch.tensor([5.0, 1.0, 4.0, 0.5, 3.0, 9.0, 0.0, 0.0])
    assert choose_kept(scores, 5).tolist() == [0, 2, 5, 6, 7]
    with pytest.raises(ValueError):
        choose_kept(scores, 9)


def test_pruning_dead_neurons_keeps_the_function():
    batch = _batch()
    us, them, wi, bi, _o, _s, ls_idx = batch
    wide = _wide_with_dead_neurons()
    # Populate AdamW state with one step (lr 0 keeps the weights as they are).
    for g in wide.optimizer_wrapper.optimizer.param_groups:
        g["lr"] = 0.0
    wide.train()
    torch.manual_seed(1)
    wide.train_step(batch, 0, 0)["loss"].backward()
    wide.optimizer_wrapper.optimizer.step()
    wide.eval()
    state = wide.state_dict()

    narrow = _nnue(NARROW, prune=True)
    narrow.load_state_dict(state)
    narrow.eval()
    with torch.no_grad():
        a = wide.model(us, them, wi, bi, ls_idx, False, False)
        b = narrow.model(us, them, wi, bi, ls_idx, False, False)
    torch.testing.assert_close(a, b)

    kept = [j for j in range(WIDE) if j not in _dead(WIDE)]
    assert len(kept) == NARROW
    # AdamW moments follow their rows.
    opt_w = wide.optimizer_wrapper.optimizer
    opt_n = narrow.optimizer_wrapper.optimizer
    pw = wide.model.layer_stacks.l1.linear.weight
    pn = narrow.model.layer_stacks.l1.linear.weight
    count = wide.model.layer_stacks.count
    ew = opt_w.state[pw]["exp_avg"].view(count, WIDE, -1)[:, kept]
    en = opt_n.state[pn]["exp_avg"].view(count, NARROW, -1)
    torch.testing.assert_close(ew, en)
    qw = wide.model.layer_stacks.l2.linear.weight
    qn = narrow.model.layer_stacks.l2.linear.weight
    k = torch.tensor(kept)
    torch.testing.assert_close(
        opt_w.state[qw]["exp_avg_sq"][:, torch.cat([k, k + WIDE])],
        opt_n.state[qn]["exp_avg_sq"],
    )


def test_same_width_is_a_no_op_and_narrower_checkpoint_fails():
    torch.manual_seed(0)
    a = _nnue(NARROW, prune=True)
    state = a.state_dict()
    out, _ = maybe_prune_l2(a, dict(state), None)
    assert all(out[k] is state[k] for k in state)
    with pytest.raises(ValueError):
        _nnue(WIDE, prune=True).load_state_dict(state)


def test_without_the_flag_a_wider_checkpoint_still_fails():
    torch.manual_seed(0)
    state = _nnue(WIDE).state_dict()
    with pytest.raises(RuntimeError):
        _nnue(NARROW).load_state_dict(state)
