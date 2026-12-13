"""Prune the layer stacks' first hidden layer (L2) of a checkpoint down to the model's smaller L2
when resuming from it (--l2-prune-on-resume).

Train at a wide L2 (e.g. 64), then resume the same run from its checkpoint with --l2 32 and
--l2-prune-on-resume: the neurons with the least weight through them are dropped, along with
their optimizer state, and training continues on the same LR and lambda schedule. The exported
net is a plain L2-32 net, so the engine is unchanged.

Neuron j of the layer stacks' first layer (self.l1, L1 -> L2) is row j of every stack's l1
weight, and is read downstream as two columns, j (its squared activation) and L2 + j (its
clipped activation), of every stack's l2 weight (2*L2 -> L3) and of the first 2*L2 columns of the
output weight (2*L2 + 2*L3 -> 1). The last two neurons form the skip connection
(l1c_[:, -2] - l1c_[:, -1]) and are always kept, at the end.

One set of neurons is chosen for all stacks, because the l1 factorizer and the group factors tie
row j across stacks. A neuron's score is the sum over stacks of
||effective input row|| * ||effective output columns||, with the factorizer and group factors
added in, as in the exported net.
"""

import torch
from torch import Tensor

PREFIX = "model.layer_stacks."
_COMPILED = "_orig_mod."


def _plain(key: str) -> str:
    return key.replace(_COMPILED, "")


def _suffix(key: str) -> str | None:
    key = _plain(key)
    return key[len(PREFIX) :] if key.startswith(PREFIX) else None


def _group_keys(state: dict, layer: str, kind: str) -> list[str]:
    """Keys of layer.group_factor_{kind}.{f}, in f order."""
    keys = []
    f = 0
    while f"{PREFIX}{layer}.group_factor_{kind}.{f}" in state:
        keys.append(f"{PREFIX}{layer}.group_factor_{kind}.{f}")
        f += 1
    return keys


def _expand(state: dict, layer: str, maps: list[Tensor], base: Tensor) -> Tensor:
    """base (count, out, in) plus the group-factor tables of `layer` expanded to every stack."""
    count, out, inp = base.shape
    w = base.clone()
    for key, m in zip(_group_keys(state, layer, "w"), maps, strict=True):
        w += state[key].float().view(-1, out, inp)[m.to(w.device)]
    return w


@torch.no_grad()
def l2_neuron_scores(state: dict, n: int, count: int, maps: list[Tensor]) -> Tensor:
    """Score of each of the n neurons of the checkpoint's first stack layer (see module doc)."""
    l1w = state[PREFIX + "l1.linear.weight"].float()
    l1_in = l1w.shape[1]
    w_in = l1w.view(count, n, l1_in) + state[PREFIX + "l1.factorized_linear.weight"].float()
    w_in = _expand(state, "l1", maps, w_in)

    l2w = state[PREFIX + "l2.linear.weight"].float()
    l3 = l2w.shape[0] // count
    w_l2 = _expand(state, "l2", maps, l2w.view(count, l3, 2 * n))
    ow = state[PREFIX + "output.linear.weight"].float()
    w_out = _expand(state, "output", maps, ow.view(count, 1, ow.shape[1]))

    in_norm = w_in.norm(dim=2)  # (count, n)
    out_sq = (
        w_l2[:, :, :n].square().sum(1)
        + w_l2[:, :, n : 2 * n].square().sum(1)
        + w_out[:, :, :n].square().sum(1)
        + w_out[:, :, n : 2 * n].square().sum(1)
    )  # (count, n)
    return (in_norm * out_sq.sqrt()).sum(0)


def choose_kept(scores: Tensor, keep: int) -> Tensor:
    """Indices of the kept neurons in their original order: the keep - 2 best scored among the
    first n - 2, then the two skip-connection neurons n - 2 and n - 1."""
    scores = scores.cpu()
    n = scores.shape[0]
    if keep < 3 or keep > n:
        raise ValueError(f"cannot prune L2 {n} to {keep}")
    best = torch.topk(scores[: n - 2], keep - 2).indices.sort().values
    return torch.cat([best, torch.tensor([n - 2, n - 1])]).to(torch.long)


def slice_tensor(suffix: str, t: Tensor, n: int, kept: Tensor) -> Tensor | None:
    """t (a parameter of the layer stacks with checkpoint L2 = n, or a tensor of the same shape
    such as an Adam moment) restricted to the kept neurons, or None if L2 doesn't index it."""
    k = kept.to(t.device)
    cols = torch.cat([k, k + n])
    if suffix == "l1.linear.weight" or suffix.startswith("l1.group_factor_w."):
        return t.view(-1, n, t.shape[1])[:, k].reshape(-1, t.shape[1]).clone()
    if suffix == "l1.linear.bias" or suffix.startswith("l1.group_factor_b."):
        return t.view(-1, n)[:, k].reshape(-1).clone()
    if suffix in ("l1.factorized_linear.weight", "l1.factorized_linear.bias"):
        return t[k].clone()
    if suffix == "l2.linear.weight" or suffix.startswith("l2.group_factor_w."):
        return t[:, cols].clone()
    if suffix == "output.linear.weight" or suffix.startswith("output.group_factor_w."):
        return torch.cat([t[:, cols], t[:, 2 * n :]], dim=1).clone()
    return None


def _optimizer_names(nnue, optimizer) -> list[list[str]]:
    """Plain parameter names of the optimizer's param groups, in order."""
    name_of = {id(p): _plain(name) for name, p in nnue.named_parameters()}
    return [[name_of[id(p)] for p in g["params"]] for g in optimizer.param_groups]


@torch.no_grad()
def prune_optimizer_state(
    optimizer_state: dict, names: list[list[str]], old_shapes: dict, n: int, kept: Tensor
) -> dict:
    """Slice every per-parameter state tensor (e.g. AdamW's exp_avg, exp_avg_sq) shaped like
    a pruned parameter. The saved groups list the parameters in the same order as the new
    optimizer's (same model structure and group construction), so saved id -> name is
    positional."""
    groups = optimizer_state["param_groups"]
    if [len(g["params"]) for g in groups] != [len(g) for g in names]:
        raise ValueError("optimizer param groups differ between checkpoint and model")
    state = dict(optimizer_state["state"])
    for g, g_names in zip(groups, names, strict=True):
        for pid, name in zip(g["params"], g_names, strict=True):
            suffix = _suffix(name)
            if suffix is None or pid not in state or name not in old_shapes:
                continue
            entry = dict(state[pid])
            for key, v in entry.items():
                if isinstance(v, Tensor) and v.shape == old_shapes[name]:
                    sliced = slice_tensor(suffix, v, n, kept)
                    if sliced is not None:
                        entry[key] = sliced
            state[pid] = entry
    return {**optimizer_state, "state": state}


@torch.no_grad()
def maybe_prune_l2(nnue, state_dict: dict, optimizer_state: dict | None):
    """(state_dict, optimizer_state) with L2 pruned to the model's, if the checkpoint's is wider.
    Returns them unchanged if the widths agree (e.g. a restart from a checkpoint that was
    already pruned)."""
    model = nnue.model
    while hasattr(model, "_orig_mod"):  # torch.compile (train.py compiles nnue.model)
        model = model._orig_mod
    stacks = model.layer_stacks
    key = PREFIX + "l1.factorized_linear.weight"
    plain_state = {_plain(k): v for k, v in state_dict.items()}
    if key not in plain_state:
        return state_dict, optimizer_state
    n = plain_state[key].shape[0]
    keep = stacks.L2
    if n == keep:
        return state_dict, optimizer_state
    if n < keep:
        raise ValueError(f"--l2-prune-on-resume: checkpoint L2 {n} < model L2 {keep}")

    scores = l2_neuron_scores(plain_state, n, stacks.count, stacks.l1.group_maps).cpu()
    kept = choose_kept(scores, keep)
    dropped = sorted(set(range(n)) - set(kept.tolist()))
    print(
        f"[l2-prune] L2 {n} -> {keep}: kept {kept.tolist()}\n"
        f"[l2-prune] dropped {dropped}; score of kept min {scores[kept[:-2]].min():.4g}, "
        f"dropped max {scores[dropped].max():.4g}, all median {scores[:-2].median():.4g}"
    )

    old_shapes = {}
    out = {}
    for k, v in state_dict.items():
        suffix = _suffix(k)
        sliced = slice_tensor(suffix, v, n, kept) if suffix is not None else None
        if sliced is not None:
            old_shapes[_plain(k)] = v.shape
            out[k] = sliced
        else:
            out[k] = v

    optimizer = getattr(getattr(nnue, "optimizer_wrapper", None), "optimizer", None)
    if optimizer_state is not None and optimizer is not None:
        names = _optimizer_names(nnue, optimizer)
        optimizer_state = prune_optimizer_state(
            optimizer_state, names, old_shapes, n, kept
        )
    return out, optimizer_state
