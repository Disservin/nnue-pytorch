import torch
from torch import Tensor, nn
from torchmetrics import MeanMetric, MetricCollection

from .config import NNUEConfig
from .ft_sparsity import (
    FT_SPARSITY_METRICS,
    combine_ft_sparsity,
    ft_density,
    ft_sparsity_penalty,
)
from .lambda_utils import LambdaController
from .model import NNUEModel


def _get_parameters(
    layers: list[nn.Module],
    get_biases: bool = False,
    get_virtual: bool | None = False,
):
    def match(name: str) -> bool:
        is_bias = "bias" in name
        if is_bias != get_biases:
            return False
        if not get_biases and get_virtual is not None:
            is_virtual = "virtual" in name
            if is_virtual != get_virtual:
                return False
        return True

    return [
        p
        for layer in layers
        for name, p in layer.named_parameters()
        if p.requires_grad and match(name)
    ]


def remap_tablebase_score(
    score: Tensor, base: float, scale: float, decay: float
) -> Tensor:
    mate_score = 32000
    max_mate_ply = 245
    tb_mate_threshold = mate_score - max_mate_ply

    abs_score = score.abs()
    is_mate = abs_score >= tb_mate_threshold

    plies = (mate_score - abs_score).clamp(min=0)
    remapped_abs = base + (decay**plies) * scale
    remapped_score = torch.where(score < 0, -remapped_abs, remapped_abs)

    return torch.where(is_mate, remapped_score, score)


def calculate_sf_loss(scorenet, score, outcome, loss_params, actual_lambda):
    score = remap_tablebase_score(
        score,
        base=loss_params.tb_remap_base,
        scale=loss_params.tb_remap_scale,
        decay=loss_params.tb_remap_decay,
    )

    # convert the network and search scores to an estimate match result
    # based on the win_rate_model, with scalings and offsets optimized
    q = (scorenet - loss_params.in_offset) / loss_params.in_scaling
    qm = (-scorenet - loss_params.in_offset) / loss_params.in_scaling
    qf = 0.5 * (1.0 + q.sigmoid() - qm.sigmoid())

    s = (score - loss_params.out_offset) / loss_params.out_scaling
    sm = (-score - loss_params.out_offset) / loss_params.out_scaling
    pf = 0.5 * (1.0 + s.sigmoid() - sm.sigmoid())

    # blend that eval based score with the actual game outcome
    # (search-tree samples, outcome > 1, have none and use the score alone)
    t = torch.where(outcome > 1.0, pf, outcome)

    pt = pf * actual_lambda + t * (1.0 - actual_lambda)

    # use a MSE-like loss function
    loss = torch.pow(torch.abs(pt - qf), loss_params.pow_exp)
    if loss_params.qp_asymmetry != 0.0:
        loss = loss * ((qf > pt) * loss_params.qp_asymmetry + 1)

    weights = 1 + (2.0**loss_params.w1 - 1) * torch.pow(
        (pf - 0.5) ** 2 * pf * (1 - pf), loss_params.w2
    )
    loss = (loss * weights).sum() / weights.sum()

    return loss


def _unwrap_compiled(module: nn.Module) -> nn.Module:
    return getattr(module, "_orig_mod", module)


class NNUE(nn.Module):
    def __init__(
        self,
        config: NNUEConfig,
        max_epoch=None,
        num_batches_per_epoch=None,
        param_index=0,
    ):
        super().__init__()

        self.model: NNUEModel = NNUEModel(
            config.features,
            config.model_config,
        )
        self.config = config
        self.max_epoch = max_epoch
        self.num_batches_per_epoch = num_batches_per_epoch
        self.param_index = param_index

        self.max_steps = 0
        if max_epoch is not None and num_batches_per_epoch is not None:
            self.max_steps = max_epoch * num_batches_per_epoch
        self.step_counter = 0

        # lazy init so `resume_from_model` with config changes works correctly
        self.optimizer_wrapper = None

        # Initialize the lambda controller
        self.lambda_scheduler = LambdaController()

        # The loss runs as ~20 eager pointwise kernels per step outside the
        # compiled model; replaced by a compiled version on request.
        self._sf_loss_fn = calculate_sf_loss

        self.loss_metrics = MetricCollection(
            {
                # Avoid a CUDA-to-CPU NaN check on every metric update.
                # TerminateOnNaN checks at logging boundaries; non-finite
                # losses still propagate into the epoch metric.
                "train_loss_epoch": MeanMetric(nan_strategy="disable"),
                "val_loss_epoch": MeanMetric(nan_strategy="disable"),
            }
        )

        self.configure_ft_sparsity()

    # --- FT output sparsity penalty (training only; see LossParams.ft_sparsity_ratio) ---
    # Train-side density metrics are sampled every this many steps (they cost a few passes
    # over the (batch, L1) FT output); validation measures every batch.
    FT_METRICS_TRAIN_EVERY = 8

    @property
    def ft_sparsity_ratio(self) -> float:
        return getattr(self.config.loss_params, "ft_sparsity_ratio", 0.0)

    def configure_ft_sparsity(self) -> None:
        """Check --ft-sparsity-ratio and make sure the (stateless, non-persistent) density
        metrics exist. Call again after replacing self.config (train.py does so for
        --resume-from-model, whose pickled NNUE may predate this option)."""
        ratio = self.ft_sparsity_ratio
        if ratio < 0.0:
            raise ValueError(f"--ft-sparsity-ratio must be >= 0, got {ratio}.")
        if getattr(self, "ft_sparsity_metrics", None) is None:
            self.ft_sparsity_metrics = MetricCollection(
                {
                    f"{stage}_{name}": MeanMetric(nan_strategy="disable")
                    for stage in ("train", "val")
                    for name in FT_SPARSITY_METRICS
                }
            )

    def _update_ft_metrics(self, l0_: Tensor, total: Tensor | None) -> None:
        stage = "train" if self.training else "val"
        metrics = self.ft_sparsity_metrics
        quantization = _unwrap_compiled(self.model).quantization
        with torch.no_grad():
            byte_frac, chunk_frac = ft_density(l0_, quantization)
            metrics[f"{stage}_ft_nnz_byte_frac"].update(byte_frac)
            metrics[f"{stage}_ft_nnz_chunk_frac"].update(chunk_frac)
            metrics[f"{stage}_ft_mean_act"].update(ft_sparsity_penalty(l0_.detach()))
            if total is not None:
                metrics[f"{stage}_total_loss"].update(total.detach())

    def compute_ft_sparsity_metrics(self, stage: str) -> dict[str, float]:
        """Epoch means of the FT density diagnostics for stage, then reset them."""
        metrics = getattr(self, "ft_sparsity_metrics", None)
        if metrics is None:
            return {}
        out = {}
        for name in FT_SPARSITY_METRICS:
            metric = metrics[f"{stage}_{name}"]
            if metric.update_count == 0:
                continue
            out[f"{stage}_{name}_epoch"] = metric.compute().item()
            metric.reset()
        return out

    def forward_kwargs(self) -> dict:
        """Extra model() keyword arguments for training and validation."""
        if self.ft_sparsity_ratio > 0.0:
            return {"return_ft": True}
        return {}

    def enable_compiled_loss(self) -> None:
        """Fuse the loss pointwise chain into compiled kernels."""
        self._sf_loss_fn = torch.compile(calculate_sf_loss)

    # --- setup optimizers and training hooks ---
    def configure_optimizers(self):
        optimizer_config = self.config.optimizer_config
        self.optimizer_wrapper = optimizer_config.get_optimizer_wrapper()

        LRs = [optimizer_config.lr] * 10

        ft_wd = optimizer_config.ft_weight_decay
        virtual_ft_wd = optimizer_config.virtual_ft_weight_decay
        dense_wd = optimizer_config.dense_weight_decay
        factorized_wd = optimizer_config.factorized_weight_decay

        train_params = [
            # Feature Transformer
            {
                "params": _get_parameters(
                    [self.model.input], get_biases=False, get_virtual=False
                ),
                "lr": LRs[0],
                "weight_decay": ft_wd,
            },
            {
                "params": _get_parameters(
                    [self.model.input], get_biases=False, get_virtual=True
                ),
                "lr": LRs[0],
                "weight_decay": virtual_ft_wd,
            },
            {
                "params": _get_parameters([self.model.input], get_biases=True),
                "lr": LRs[1],
                "weight_decay": 0.0,
            },
            # Dense Layer Stacks
            {
                "params": [self.model.layer_stacks.l1.factorized_linear.weight],
                "lr": LRs[2],
                "weight_decay": factorized_wd,
            },
            {
                "params": [self.model.layer_stacks.l1.factorized_linear.bias],
                "lr": LRs[3],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.l1.linear.weight],
                "lr": LRs[4],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.l1.linear.bias],
                "lr": LRs[5],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.l2.linear.weight],
                "lr": LRs[6],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.l2.linear.bias],
                "lr": LRs[7],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.output.linear.weight],
                "lr": LRs[8],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.output.linear.bias],
                "lr": LRs[9],
                "weight_decay": 0.0,
            },
        ]

        # Layer-stack group factors (--ls-factors): weights decayed like the l1 factorizer, biases without decay.
        gfw = self.model.layer_stacks.group_factor_params(biases=False)
        gfb = self.model.layer_stacks.group_factor_params(biases=True)
        if gfw:
            train_params.append(
                {"params": gfw, "lr": LRs[2], "weight_decay": factorized_wd}
            )
            train_params.append({"params": gfb, "lr": LRs[3], "weight_decay": 0.0})

        bucket_mult = optimizer_config.ft_bucket_lr_mult
        threat_mult = optimizer_config.threat_lr_mult
        if (bucket_mult, threat_mult) != (1.0, 1.0):
            features = self.model.input.features
            bucketed = {id(f.weight) for f in features if hasattr(f, "virtual_weight")}
            threats = {
                id(f.weight) for f in features if type(f).__name__ == "FullThreats"
            }
            rows = train_params[0]["params"]
            train_params[0]["params"] = [
                p for p in rows if id(p) not in bucketed | threats
            ]
            train_params.append(
                {
                    "params": [p for p in rows if id(p) in bucketed],
                    "lr": LRs[0] * bucket_mult,
                    "weight_decay": ft_wd,
                }
            )
            train_params.append(
                {
                    "params": [p for p in rows if id(p) in threats],
                    "lr": LRs[0] * threat_mult,
                    "weight_decay": ft_wd,
                }
            )

        # Scale hierarchical virtual factor LRs so total effective AdamW step matches baseline.
        hier_mult = optimizer_config.hier_virtual_lr_mult
        if any(getattr(f, "hier_factors", False) for f in self.model.input.features):
            k32_global_ids = set()
            k32_sub_ids = set()
            threat_sub_ids = set()
            pp_sub_ids = set()
            for f in self.model.input.features:
                if not getattr(f, "hier_factors", False):
                    continue
                fname = type(f).__name__
                if fname == "K32H3":
                    k32_global_ids.add(id(f.virtual_weight))
                    k32_sub_ids.add(id(f.virtual_king_weight))
                    k32_sub_ids.add(id(f.virtual_block_weight))
                elif fname == "FullThreats":
                    for w, _ in f.virtual_factors():
                        threat_sub_ids.add(id(w))
                elif fname == "PP3Wide":
                    for w, _ in f.virtual_factors():
                        pp_sub_ids.add(id(w))
            handled = k32_global_ids | k32_sub_ids | threat_sub_ids | pp_sub_ids
            if handled:
                vrows = train_params[1]["params"]
                train_params[1]["params"] = [p for p in vrows if id(p) not in handled]
                k32_global_mult = max(0.25, 1.0 - 2.0 * hier_mult)
                train_params.append(
                    {
                        "params": [p for p in vrows if id(p) in k32_global_ids],
                        "lr": LRs[0] * k32_global_mult,
                        "weight_decay": virtual_ft_wd,
                    }
                )
                train_params.append(
                    {
                        "params": [
                            p for p in vrows if id(p) in k32_sub_ids | pp_sub_ids
                        ],
                        "lr": LRs[0] * hier_mult,
                        "weight_decay": virtual_ft_wd,
                    }
                )
                train_params.append(
                    {
                        "params": [p for p in vrows if id(p) in threat_sub_ids],
                        "lr": LRs[0] * threat_mult * hier_mult,
                        "weight_decay": virtual_ft_wd,
                    }
                )

        # Merge the param groups with the identical (lr, weight_decay).
        from collections import defaultdict

        _merged = defaultdict(list)
        for g in train_params:
            _merged[(g["lr"], g["weight_decay"])].extend(g["params"])
        train_params = [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in _merged.items()
        ]

        train_params = [group for group in train_params if len(group["params"]) > 0]

        return self.optimizer_wrapper.configure_optimizers(train_params)

    # --- train / eval switch ---
    def train(self, mode: bool = True):
        retval = super().train(mode)

        if self.optimizer_wrapper is not None:
            if mode:
                self.optimizer_wrapper.switch_to_train(True)
            else:
                self.optimizer_wrapper.switch_to_eval()

        return retval

    def eval(self):
        return self.train(False)

    @staticmethod
    def load_from_checkpoint(path, config, map_location="cpu"):
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        nnue = NNUE(config=config)
        nnue.load_state_dict(checkpoint["state_dict"])
        return nnue

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    # --- hooks ---
    def on_train_epoch_start(self):
        self.optimizer_wrapper.on_train_epoch_start(self)
        if self.max_epoch is not None and self.num_batches_per_epoch is not None:
            self.max_steps = self.max_epoch * self.num_batches_per_epoch

    def on_train_epoch_end(self):
        self.optimizer_wrapper.on_train_epoch_end(self)
        self.loss_metrics["train_loss_epoch"].reset()

    def on_validation_epoch_start(self):
        self.optimizer_wrapper.on_validation_epoch_start(self)

    def on_validation_epoch_end(self):
        self.loss_metrics["val_loss_epoch"].reset()

    def on_save_checkpoint(self, checkpoint):
        self.optimizer_wrapper.on_save_checkpoint(self, checkpoint)
        self.lambda_scheduler.on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint, resuming: bool):
        self.lambda_scheduler.on_load_checkpoint(self, checkpoint, resuming=resuming)

    def on_train_batch_start(self, batch, batch_idx):
        self.optimizer_wrapper.on_train_batch_start(self, batch, batch_idx)

    # --- checkpoint state helpers ---
    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)

        # torch.compile() adds _orig_mod. prefixes to parameter/buffer keys.
        # Strip them so checkpoints remain loadable by an uncompiled NNUE.
        if any("_orig_mod." in k for k in state):
            state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

        # Lambda scheduler state (jitter_buffer is persistent=False)
        state["lambda_scheduler_state_dict"] = self.lambda_scheduler.state_dict()
        state["jitter_buffer_value"] = self.lambda_scheduler.jitter_buffer

        # Optimizer state
        if (
            self.optimizer_wrapper is not None
            and getattr(self.optimizer_wrapper, "optimizer", None) is not None
        ):
            state["optimizer_state_dict"] = (
                self.optimizer_wrapper.optimizer.state_dict()
            )

        return state

    def load_state_dict(self, state_dict, *args, **kwargs):
        state_dict = dict(state_dict)
        lambda_scheduler_state = state_dict.pop("lambda_scheduler_state_dict", None)
        jitter_buffer_value = state_dict.pop("jitter_buffer_value", None)
        optimizer_state = state_dict.pop("optimizer_state_dict", None)

        # If this NNUE (or a submodule) was torch.compile'd, the expected keys
        # contain _orig_mod. prefixes that plain checkpoint keys don't have.
        # Build a mapping from the plain key to the actual key and remap.
        expected = super().state_dict()
        if any("_orig_mod." in k for k in expected):
            remap = {k.replace("_orig_mod.", ""): k for k in expected}
            state_dict = {remap.get(k, k): v for k, v in state_dict.items()}

        super().load_state_dict(state_dict, *args, **kwargs)

        if lambda_scheduler_state is not None:
            self.lambda_scheduler.load_state_dict(lambda_scheduler_state)

        if jitter_buffer_value is not None:
            self.lambda_scheduler.jitter_buffer.copy_(
                jitter_buffer_value.to(
                    device=self.lambda_scheduler.jitter_buffer.device,
                    dtype=self.lambda_scheduler.jitter_buffer.dtype,
                )
            )

        if (
            optimizer_state is not None
            and self.optimizer_wrapper is not None
            and getattr(self.optimizer_wrapper, "optimizer", None) is not None
        ):
            self.optimizer_wrapper.optimizer.load_state_dict(optimizer_state)

    # --- Training step implementation ---

    def train_step(self, batch, current_epoch, global_step):
        _ = current_epoch
        if self.ft_sparsity_ratio <= 0.0:
            loss = self.compute_loss(batch, global_step)
            self.loss_metrics["train_loss_epoch"].update(loss)
            return {"loss": loss, "train_loss": loss.detach()}
        loss, total = self.compute_loss_and_total(batch, global_step)
        self.loss_metrics["train_loss_epoch"].update(loss.detach())
        # train_loss stays the main loss (comparable with runs without the penalty).
        return {"loss": total, "train_loss": loss.detach()}

    @torch.no_grad()
    def val_step(self, batch, current_epoch, global_step):
        _ = current_epoch
        if self.ft_sparsity_ratio <= 0.0:
            loss = self.compute_loss(batch, global_step)
            # Density diagnostics from a separate no-grad FT pass, so the loss path (and the
            # compiled graph) stays exactly upstream's.
            self._update_ft_metrics(self._eval_ft(batch, global_step), None)
        else:
            loss, _total = self.compute_loss_and_total(batch, global_step)
        self.loss_metrics["val_loss_epoch"].update(loss)
        return {"val_loss": loss}

    def _quantize_flags(self, current_step: int) -> tuple[bool, bool]:
        quantize = current_step >= self.config.fake_quant_warmup_steps
        return (
            self.config.use_fake_act_quantization and quantize,
            self.config.use_fake_weight_quantization and quantize,
        )

    @torch.no_grad()
    def _eval_ft(self, batch: tuple[Tensor, ...], current_step: int) -> Tensor:
        us, them, white_indices, black_indices, *_rest = batch
        return _unwrap_compiled(self.model).forward_ft(
            us, them, white_indices, black_indices, *self._quantize_flags(current_step)
        )

    def prefetch_hook(self):
        """``hook(batch)`` for the loader's prefetch thread (DevicePrefetcher), or None: the
        index-only work the model can do on a training batch once it is on the GPU, ahead of the
        step. It unpacks the batch as compute_loss does."""
        prepare = self.model.input.prefetch_preparer()
        if prepare is None:
            return None

        def hook(batch):
            _us, _them, white_indices, black_indices, *_rest = batch
            prepare(white_indices, black_indices)

        return hook

    def compute_loss_and_total(self, batch: tuple[Tensor, ...], current_step: int):
        """(main loss, loss to backpropagate); the same tensor at --ft-sparsity-ratio 0."""
        us, them, white_indices, black_indices, _outcome, _score, ls_indices = batch
        output = self.model(
            us,
            them,
            white_indices,
            black_indices,
            ls_indices,
            *self._quantize_flags(current_step),
            **self.forward_kwargs(),
        )
        return self.loss_and_total_from_output(output, batch, current_step)

    def loss_and_total_from_output(
        self, output, batch: tuple[Tensor, ...], current_step: int
    ):
        """Split model() output into the eval and the FT output; return (main, total)."""
        if not isinstance(output, tuple):
            loss = self.compute_loss_with_scorenet(output, batch, current_step)
            return loss, loss
        scorenet, l0_ = output
        loss = self.compute_loss_with_scorenet(scorenet, batch, current_step)
        total = combine_ft_sparsity(
            loss, ft_sparsity_penalty(l0_), self.ft_sparsity_ratio
        )
        if not self.training or current_step % self.FT_METRICS_TRAIN_EVERY == 0:
            self._update_ft_metrics(l0_, total)
        return loss, total

    def compute_loss(self, batch: tuple[Tensor, ...], current_step: int):
        quantize = current_step >= self.config.fake_quant_warmup_steps
        (
            us,
            them,
            white_indices,
            black_indices,
            _outcome,
            _score,
            layer_stack_indices,
        ) = batch
        scorenet = self.model(
            us,
            them,
            white_indices,
            black_indices,
            layer_stack_indices,
            self.config.use_fake_act_quantization and quantize,
            self.config.use_fake_weight_quantization and quantize,
        )
        return self.compute_loss_with_scorenet(scorenet, batch, current_step)

    def compute_loss_with_scorenet(
        self, scorenet: Tensor, batch: tuple[Tensor, ...], current_step: int
    ):
        (
            _us,
            _them,
            _white_indices,
            _black_indices,
            outcome,
            score,
            *_rest,
        ) = batch

        scorenet = scorenet * self.model.quantization.nnue2score

        actual_lambda = self.lambda_scheduler(
            loss_params=self.config.loss_params,
            current_step=current_step,
            max_steps=self.max_steps,
            is_training=self.training,
            scorenet=scorenet,
        )
        if not torch.is_tensor(actual_lambda):
            # A stable tensor input keeps the compiled loss from respecializing
            # on every schedule value when jitter is disabled.
            # torch.full fills on the device; new_tensor would copy from pageable host memory,
            # which synchronizes the host with the GPU every step.
            actual_lambda = torch.full(
                (), actual_lambda, dtype=scorenet.dtype, device=scorenet.device
            )

        self.current_lambda = actual_lambda.detach()

        sf_loss = self._sf_loss_fn(
            scorenet, score, outcome, self.config.loss_params, actual_lambda
        )

        return sf_loss
